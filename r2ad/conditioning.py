"""Location conditioning for R2AD patches.

A single SafetyZone model trained on random rectangles otherwise never learns *where*
a patch came from, so a normal-looking object in the wrong area (operator inside the
robot cell, a box on the walkway) can reconstruct well. Conditioning gives the model the
patch location so that it can learn location-specific normal appearance.

Conditioning is packed into the model input as extra channels after RGB:

* ``coord``      -> 2 channels: absolute frame x and y of every pixel, scaled to [-1, 1]
                    (CoordConv, Liu et al. 2018). Encodes position *and* patch extent.
* ``coord_area`` -> the 2 coordinate channels plus one binary membership channel per
                    component area (PLeft, PRight, RoboArm, ConvBelt) cropped from the
                    original-frame component masks.

Packing into channels keeps every existing ``enc(x)`` call site working. The encoder
receives all channels (CoordConv). The decoder additionally receives a compact vector
(per-channel spatial mean and std of the conditioning maps) so that the location prior
reaches the reconstruction directly, not only through the latent code. The residual is
always computed on RGB only (``x[:, :3]``).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

MODES = ('none', 'coord', 'coord_area')
COMPONENT_AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt')


def channel_count(mode, n_areas=0):
    if mode not in MODES:
        raise ValueError(f'Unknown condition mode {mode!r}; choose from {MODES}')
    return {'none': 0, 'coord': 2, 'coord_area': 2 + n_areas}[mode]


def cond_vector_dims(mode, n_areas=0):
    """Decoder condition vector: mean and std of every conditioning channel."""
    return 2 * channel_count(mode, n_areas)


class Conditioner:
    """Builds conditioning channels for boxes given in ORIGINAL frame coordinates."""

    def __init__(self, mode='none', frame_hw=None, area_stack=None, area_names=()):
        if mode not in MODES:
            raise ValueError(f'Unknown condition mode {mode!r}; choose from {MODES}')
        if mode == 'coord_area' and (area_stack is None or not len(area_stack)):
            raise ValueError('coord_area conditioning requires component area masks')
        self.mode = mode
        self.frame_hw = tuple(frame_hw) if frame_hw is not None else None
        self.area_stack = None if area_stack is None else np.ascontiguousarray(area_stack, dtype=np.uint8)
        self.area_names = tuple(area_names)
        if self.area_stack is not None and self.frame_hw is not None and self.area_stack.shape[1:] != self.frame_hw:
            raise ValueError(f'Area masks {self.area_stack.shape[1:]} do not match frame {self.frame_hw}')

    @property
    def enabled(self):
        return self.mode != 'none'

    @property
    def n_channels(self):
        return channel_count(self.mode, len(self.area_names))

    @property
    def cond_dims(self):
        return 2 * self.n_channels

    def for_frame(self, frame_hw):
        """Same conditioner bound to a frame size (coordinate scaling needs it)."""
        frame_hw = tuple(frame_hw[:2])
        if self.frame_hw == frame_hw:
            return self
        return Conditioner(self.mode, frame_hw, self.area_stack, self.area_names)

    def warped(self, matrix):
        """Apply the same affine camera augmentation used for the image and safety mask."""
        if self.area_stack is None:
            return self
        h, w = self.area_stack.shape[1:]
        stack = np.stack([cv2.warpAffine(m, matrix, (w, h), flags=cv2.INTER_NEAREST,
                                         borderMode=cv2.BORDER_CONSTANT) for m in self.area_stack])
        return Conditioner(self.mode, self.frame_hw, stack, self.area_names)

    def channels(self, box, size=128):
        """(n_channels, size, size) float tensor for one (x, y, w, h) box, or None."""
        if not self.enabled:
            return None
        if self.frame_hw is None:
            raise ValueError('Conditioner needs frame size; call for_frame(frame.shape) first')
        x, y, w, h = box
        fh, fw = self.frame_hw
        # Pixel centres of the resized patch, mapped back to absolute frame coordinates.
        xs = x + (np.arange(size, dtype=np.float32) + .5) * (w / size)
        ys = y + (np.arange(size, dtype=np.float32) + .5) * (h / size)
        gx = np.broadcast_to((xs / fw) * 2 - 1, (size, size))
        gy = np.broadcast_to(((ys / fh) * 2 - 1)[:, None], (size, size))
        maps = [gx, gy]
        if self.mode == 'coord_area':
            for area in self.area_stack:
                crop = area[y:y + h, x:x + w].astype(np.float32)
                maps.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST) * 2 - 1)
        return torch.from_numpy(np.ascontiguousarray(np.stack(maps).astype(np.float32)))

    def describe(self):
        return dict(condition=self.mode, condition_areas=list(self.area_names),
                    condition_channels=self.n_channels, condition_dims=self.cond_dims)


def load_area_stack(area_paths, shape=None):
    """Read component masks (dict name -> path) without resizing; returns names, stack."""
    names, masks = [], []
    for name, path in area_paths.items():
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f'Cannot read component mask {name}: {path}')
        if shape is not None and raw.shape != tuple(shape[:2]):
            raise ValueError(f'Component mask {name} {raw.shape} does not match frame {tuple(shape[:2])}')
        if masks and raw.shape != masks[0].shape:
            raise ValueError(f'Inconsistent component mask sizes: {name} {raw.shape} vs {masks[0].shape}')
        names.append(name)
        masks.append((raw > 127).astype(np.uint8))
    if not masks:
        return (), None
    return tuple(names), np.stack(masks)


def component_mask_paths(cfg, areas=COMPONENT_AREAS, strict=True):
    """Resolve data.mask_types.<area> from the existing ADVIS YAML."""
    root = Path(cfg.get('data', {}).get('dataset_base', '.')).expanduser()
    mask_cfg = cfg.get('data', {}).get('mask_types', {})
    paths = {}
    for area in areas:
        if area not in mask_cfg:
            if strict:
                raise KeyError(f'Missing data.mask_types.{area}')
            continue
        p = Path(mask_cfg[area]).expanduser()
        p = p if p.is_absolute() else root / p
        if not p.is_file():
            if strict:
                raise FileNotFoundError(f'Component mask missing for {area}: {p}')
            continue
        paths[area] = p
    return paths


def build_conditioner(mode, cfg=None, area_paths=None, frame_hw=None):
    if mode == 'none':
        return Conditioner('none')
    if mode == 'coord':
        return Conditioner('coord', frame_hw)
    if area_paths is None:
        if cfg is None:
            raise ValueError('coord_area needs the YAML config or explicit component mask paths')
        area_paths = component_mask_paths(cfg)
    names, stack = load_area_stack(area_paths)
    frame_hw = frame_hw or stack.shape[1:]
    return Conditioner('coord_area', frame_hw, stack, names)


def split_input(x):
    """Packed model input -> (rgb, conditioning maps or None)."""
    if x.shape[1] == 3:
        return x, None
    return x[:, :3], x[:, 3:]


def cond_vector(maps):
    """Compact decoder conditioning: per-channel spatial mean and std."""
    if maps is None:
        return None
    flat = maps.float().flatten(2)
    return torch.cat([flat.mean(-1), flat.std(-1, unbiased=False)], dim=1)
