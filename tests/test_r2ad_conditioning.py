"""Location conditioning, loss/score modes and per-area scoring for R2AD."""
import numpy as np
import pytest
import torch
import cv2

from r2ad.conditioning import Conditioner, build_conditioner, cond_vector, split_input, load_area_stack
from r2ad.core import (Encoder, Decoder, build_models, autoencode, extract, infer_map, area_scores,
                       residual_map, ssim_map, load_models, checkpoint_condition)
from r2ad.dataset import sample_training_patch, RectangleDataset


def two_areas(h=64, w=96):
    left = np.zeros((h, w), np.uint8); left[:, :48] = 1
    right = np.zeros((h, w), np.uint8); right[:, 48:] = 1
    return ('PLeft', 'PRight'), np.stack([left, right])


def test_coord_channels_encode_absolute_position():
    cond = Conditioner('coord', (64, 96))
    ch = cond.channels((0, 0, 32, 32), size=16)
    assert ch.shape == (2, 16, 16)
    assert ch[0, 0, 0] < -.9 and ch[1, 0, 0] < -.9           # top-left corner of the frame
    right = cond.channels((64, 32, 32, 32), size=16)
    assert right[0].mean() > ch[0].mean() and right[1].mean() > ch[1].mean()
    assert float(right[0, 0, -1]) == pytest.approx((96 - .5 * 2) / 96 * 2 - 1, abs=1e-5)  # last pixel centre


def test_area_channels_and_warp():
    names, stack = two_areas()
    cond = Conditioner('coord_area', (64, 96), stack, names)
    assert cond.n_channels == 4 and cond.cond_dims == 8
    ch = cond.channels((40, 0, 16, 16), size=16)
    assert torch.all(ch[2, :, :8] == 1) and torch.all(ch[2, :, 8:] == -1)   # PLeft ends at x=48
    shifted = cond.warped(np.float32([[1, 0, 8], [0, 1, 0]])).channels((40, 0, 16, 16), size=16)
    assert torch.all(shifted[2] == 1)                                       # boundary moved right by 8 px


def test_extract_and_autoencode_packed_input():
    frame = np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    cond = Conditioner('coord', (64, 96))
    x = extract(frame, (8, 8, 32, 32), size=128, conditioner=cond)
    assert x.shape == (5, 128, 128)
    assert torch.equal(x[:3], extract(frame, (8, 8, 32, 32)))
    enc, dec, _ = build_models(8, 'cpu', 5, cond.cond_dims)
    mu, logvar, recon, rgb = autoencode(enc, dec, x[None])
    assert recon.shape == rgb.shape == (1, 3, 128, 128)
    with pytest.raises(ValueError, match='cond'):
        dec(mu)                                                             # conditioned decoder refuses bare z
    rgb_only, maps = split_input(x[None]); assert maps.shape[1] == 2 and cond_vector(maps).shape == (1, 4)


def test_decoder_actually_uses_location():
    torch.manual_seed(0)
    enc, dec, _ = build_models(4, 'cpu', 5, 4)
    z = torch.zeros(1, 4)
    a = dec(z, torch.tensor([[-.9, -.9, .1, .1]])); b = dec(z, torch.tensor([[.9, .9, .1, .1]]))
    assert not torch.allclose(a, b)


def test_sampler_returns_conditioned_patch():
    frame = np.full((64, 96, 3), 100, np.uint8); mask = np.ones((64, 96), np.uint8)
    names, stack = two_areas()
    cond = Conditioner('coord_area', None, stack, names)
    t = sample_training_patch(frame, mask, 32, .85, np.random.default_rng(1), augment=True, conditioner=cond)
    assert t.shape == (7, 128, 128)
    t, info = sample_training_patch(frame, mask, 32, .85, np.random.default_rng(1), augment=False, details=True, conditioner=cond)
    x, y, w, h = info['box']
    # channels: RGB 0-2, x 3, y 4, PLeft 5, PRight 6
    assert float(t[5].mean() > 0) == float(stack[0, y:y + h, x:x + w].mean() > .5)
    assert float(t[6].mean() > 0) == float(stack[1, y:y + h, x:x + w].mean() > .5)


def test_dataset_with_conditioner(tmp_path):
    (tmp_path / 'train').mkdir()
    cv2.imwrite(str(tmp_path / 'train' / 'a.png'), np.full((64, 96, 3), 90, np.uint8))
    cv2.imwrite(str(tmp_path / 'mask.png'), np.full((64, 96), 255, np.uint8))
    ds = RectangleDataset(tmp_path / 'train', tmp_path / 'mask.png', patch=32, samples_per_frame=2,
                          conditioner=Conditioner('coord'))
    assert ds[0].shape == (5, 128, 128)


def test_ssim_and_residual_modes():
    a = torch.rand(2, 3, 32, 32) * 2 - 1
    assert torch.allclose(ssim_map(a, a), torch.ones(2, 32, 32), atol=1e-4)
    for mode in ('l1', 'ssim', 'mix'):
        r = residual_map(a, a, mode)
        assert r.shape == (2, 32, 32) and float(r.max()) < 1e-3
        b = a.clone(); b[:, :, 8:16, 8:16] = -a[:, :, 8:16, 8:16]
        r = residual_map(a, b, mode)
        assert r[:, 8:16, 8:16].mean() > r[:, 24:, 24:].mean() and float(r.max()) <= 1
    with pytest.raises(ValueError):
        residual_map(a, a, 'bad')


def test_infer_map_per_area_scores_and_channel_guard():
    frame = np.full((64, 96, 3), 120, np.uint8)
    frame[8:24, 60:76] = 255                                               # 'anomaly' inside PRight
    mask = np.ones((64, 96), np.uint8)
    names, stack = two_areas()

    class Enc(torch.nn.Module):
        in_channels = 5
        def forward(self, x): return x[:, :3].flatten(1)[:, :4], torch.zeros(len(x), 4)
    class Dec(torch.nn.Module):
        cond_dims = 4
        def forward(self, z, cond): return torch.full((len(z), 3, 128, 128), 120 / 127.5 - 1)

    res = infer_map(frame, mask, Enc(), Dec(), 'cpu', patch=32, stride=16, sigma=0,
                    conditioner=Conditioner('coord'), area_masks=dict(zip(names, stack)))
    assert res['area_scores']['PRight'] > res['area_scores']['PLeft'] + .1
    assert set(res['area_coverage']) == set(names)
    with pytest.raises(ValueError, match='input channels'):
        infer_map(frame, mask, Enc(), Dec(), 'cpu', patch=32, stride=16)   # conditioned model, no conditioner


def test_area_scores_uncovered_is_nan():
    amap = np.ones((4, 4), np.float32); valid = np.zeros((4, 4), bool); valid[:, :2] = True
    a = np.zeros((4, 4), np.uint8); a[:, 2:] = 1
    scores, cov = area_scores(amap, valid, {'X': a})
    assert np.isnan(scores['X']) and cov['X'] == 0


def test_checkpoint_roundtrip_attaches_conditioner(tmp_path):
    names, stack = two_areas()
    paths = {}
    for n, m in zip(names, stack):
        paths[n] = tmp_path / f'{n}.png'; cv2.imwrite(str(paths[n]), m * 255)
    cond = build_conditioner('coord_area', area_paths=paths)
    enc, dec, _ = build_models(8, 'cpu', 3 + cond.n_channels, cond.cond_dims)
    ck = dict(encoder_state_dict=enc.state_dict(), decoder_state_dict=dec.state_dict(), latent_dims=8,
              config=dict(condition='coord_area', condition_areas=list(names),
                          condition_area_paths={k: str(v) for k, v in paths.items()}))
    torch.save(ck, tmp_path / 'm.pt')
    assert checkpoint_condition(ck)[2:] == (7, 8)
    enc2, dec2, _ = load_models(tmp_path / 'm.pt', 'cpu')
    assert enc2.conditioner.mode == 'coord_area' and enc2.conditioner.area_names == names
    frame = np.full((64, 96, 3), 80, np.uint8)
    out = infer_map(frame, np.ones((64, 96), np.uint8), enc2, dec2, 'cpu', patch=32, stride=32, sigma=0)
    assert out['map'].shape == (64, 96)


def test_legacy_checkpoint_still_loads(tmp_path):
    enc, dec = Encoder(8), Decoder(8)
    torch.save(dict(encoder_state_dict=enc.state_dict(), decoder_state_dict=dec.state_dict(), latent_dims=8,
                    config={}), tmp_path / 'old.pt')
    enc2, dec2, _ = load_models(tmp_path / 'old.pt', 'cpu')
    assert enc2.in_channels == 3 and dec2.cond_dims == 0 and enc2.conditioner.mode == 'none'
    assert dec2(torch.zeros(1, 8)).shape == (1, 3, 128, 128)


def test_load_area_stack_rejects_size_mismatch(tmp_path):
    cv2.imwrite(str(tmp_path / 'a.png'), np.zeros((8, 8), np.uint8))
    cv2.imwrite(str(tmp_path / 'b.png'), np.zeros((8, 9), np.uint8))
    with pytest.raises(ValueError, match='Inconsistent'):
        load_area_stack({'a': tmp_path / 'a.png', 'b': tmp_path / 'b.png'})
