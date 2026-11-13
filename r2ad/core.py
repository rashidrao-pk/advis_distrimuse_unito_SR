"""R2AD shared sampling, model, reconstruction, scoring and stitching.

Masks define regions in the ORIGINAL frame's pixel coordinates. All coordinates
are (x,y,w,h). RGB model input is normalized to [-1,+1].
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

IMAGE_EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}

def images(root):
    p=Path(root)
    if p.is_file() and p.suffix.lower() == '.csv':
        from .frame_manifest import read_frame_manifest
        return read_frame_manifest(p)
    if p.is_file(): return [p]
    if not p.exists(): raise FileNotFoundError(p)
    return sorted(x for x in p.rglob('*') if x.suffix.lower() in IMAGE_EXT)

def read_mask(path, shape):
    mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if mask is None: raise FileNotFoundError(f'Mask missing/unreadable: {path}')
    h,w=shape[:2]
    if mask.shape!=(h,w):
        raise ValueError(f'Mask dimensions {mask.shape} do not match frame {(h,w)}. Use an original-frame mask (no silent resize).')
    return (mask>127).astype(np.uint8)

def boxes(mask, patch, stride, min_coverage=.85):
    h,w=mask.shape
    if h<patch or w<patch:
        raise ValueError(f'Frame {w}x{h} smaller than source patch {patch}; choose smaller patch.')
    ys=list(range(0,h-patch+1,stride)); xs=list(range(0,w-patch+1,stride))
    if ys[-1]!=h-patch:ys.append(h-patch)
    if xs[-1]!=w-patch:xs.append(w-patch)
    ii=cv2.integral(mask.astype(np.uint8))
    out=[]
    for y in ys:
        for x in xs:
            covered=int(ii[y+patch,x+patch]-ii[y,x+patch]-ii[y+patch,x]+ii[y,x])
            if covered/(patch*patch)>=min_coverage:out.append((x,y,patch,patch))
    if not out: raise ValueError('No rectangles satisfy mask coverage; lower --min-coverage, choose a smaller --patch-size, or check the mask.')
    return out

def random_boxes(mask, patch, count, rng, min_coverage=.85, scale=(.9,1.1), tries=250):
    h,w=mask.shape; valid=np.argwhere(mask>0)
    if not len(valid): raise ValueError('Mask has no positive pixels')
    out=[]
    for _ in range(count):
        accepted=None
        for _ in range(tries):
            p=min(h,w,max(16,int(round(patch*rng.uniform(*scale)))))
            if p>min(h,w):continue
            cy,cx=valid[int(rng.integers(len(valid)))]
            x=int(np.clip(cx-p//2,0,w-p)); y=int(np.clip(cy-p//2,0,h-p))
            coverage=mask[y:y+p,x:x+p].mean()
            if coverage>=min_coverage:accepted=(x,y,p,p);break
        if accepted is None:
            # deterministic fallback ensures feasible narrow/irregular ROI failures are explicit
            candidates=boxes(mask,min(patch,h,w),max(1,patch//4),min_coverage)
            accepted=candidates[int(rng.integers(len(candidates)))]
        out.append(accepted)
    return out

def extract(frame, box, size=128, conditioner=None, condition_box=None):
    """RGB patch in [-1,1]; with an enabled conditioner, location channels are appended.

    ``condition_box`` is the box in ORIGINAL frame coordinates when ``box`` refers to a
    locally re-rendered crop (training crop-mode augmentation)."""
    x,y,w,h=box
    patch=cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2RGB)
    patch=cv2.resize(patch,(size,size),interpolation=cv2.INTER_AREA if w>size else cv2.INTER_LINEAR)
    rgb=torch.from_numpy(np.ascontiguousarray(patch.transpose(2,0,1))).float().div(127.5).sub(1.)
    if conditioner is None or not conditioner.enabled:
        return rgb
    return torch.cat([rgb,conditioner.channels(condition_box or box,size)])

class Encoder(nn.Module):
    def __init__(self,z_size=64,in_channels=3):
        super().__init__()
        self.in_channels=in_channels
        layers=[]; channels=[in_channels,64,128,256,512]
        for a,b in zip(channels[:-1],channels[1:]):layers += [nn.Conv2d(a,b,4,2,1),nn.ReLU()]
        self.conv_layers=nn.Sequential(*layers,nn.Flatten())
        self.fc_mu=nn.Linear(512*8*8,z_size)
        self.fc_logvar=nn.Linear(512*8*8,z_size)
    def forward(self,x):
        h=self.conv_layers(x)
        return self.fc_mu(h),self.fc_logvar(h)

class Decoder(nn.Module):
    def __init__(self,z_size=64,cond_dims=0):
        super().__init__()
        self.cond_dims=cond_dims
        # Condition vector is concatenated with z; cond_dims=0 keeps the legacy layout.
        self.fc=nn.Linear(z_size+cond_dims,512*8*8)
        self.deconv_layers=nn.Sequential(nn.ReLU(),nn.Unflatten(1,(512,8,8)),
            nn.ConvTranspose2d(512,256,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(256,128,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(64,3,4,2,1),nn.Tanh())
    def forward(self,z,cond=None):
        if self.cond_dims:
            if cond is None:
                raise ValueError('Location-conditioned decoder needs cond; use r2ad.core.autoencode(enc,dec,x)')
            z=torch.cat([z,cond.to(z.dtype)],dim=1)
        return self.deconv_layers(self.fc(z))

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers=nn.Sequential(nn.Conv2d(3,32,3,1,1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,1,1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,1,1),nn.ReLU(),nn.MaxPool2d(2))
        self.fc_layers=nn.Sequential(nn.Flatten(),nn.Linear(128*16*16,256),nn.ReLU(),nn.Dropout(.5),nn.Linear(256,1))
    def forward(self,x):return self.fc_layers(self.conv_layers(x))
    def features(self,x):
        """Intermediate discriminator features for feature-matching loss."""
        return self.conv_layers(x).flatten(1)

def build_models(z,device,in_channels=3,cond_dims=0):
    return Encoder(z,in_channels).to(device),Decoder(z,cond_dims).to(device),Discriminator().to(device)

def checkpoint_condition(ck):
    """(mode, area names, encoder input channels, decoder condition dims) from metadata."""
    from .conditioning import channel_count
    cfg=ck.get('config',{}) or {}
    mode=cfg.get('condition','none') or 'none'
    areas=tuple(cfg.get('condition_areas') or ())
    channels=channel_count(mode,len(areas))
    return mode,areas,3+channels,2*channels

def load_models(checkpoint,device):
    try: ck=torch.load(checkpoint,map_location=device,weights_only=False)
    except TypeError:ck=torch.load(checkpoint,map_location=device)
    z=int(ck.get('latent_dims',ck.get('config',{}).get('latent_dims',64)))
    _,_,in_channels,cond_dims=checkpoint_condition(ck)
    enc,dec=Encoder(z,in_channels).to(device),Decoder(z,cond_dims).to(device)
    enc.load_state_dict(ck['encoder_state_dict']);dec.load_state_dict(ck['decoder_state_dict'])
    enc.eval();dec.eval()
    # Attach the training-time conditioner so infer_map/extract callers need no changes.
    try:enc.conditioner=checkpoint_conditioner(ck)
    except (FileNotFoundError,ValueError,KeyError) as exc:
        enc.conditioner=None
        print(f'[warn] Could not rebuild location conditioner from checkpoint ({exc}); pass one explicitly',flush=True)
    return enc,dec,ck

def checkpoint_conditioner(ck,cfg=None,area_paths=None):
    """Rebuild the inference conditioner a checkpoint was trained with.

    coord_area masks come from ``area_paths``, else the YAML ``cfg`` (data.mask_types),
    else the absolute paths recorded in the checkpoint at training time."""
    from .conditioning import Conditioner,build_conditioner,component_mask_paths
    mode,areas,_,_=checkpoint_condition(ck)
    if mode=='none':return Conditioner('none')
    if mode=='coord':return Conditioner('coord')
    if area_paths is None:
        if cfg is not None:area_paths=component_mask_paths(cfg,areas)
        else:area_paths=(ck.get('config',{}) or {}).get('condition_area_paths')
        if not area_paths:raise ValueError('Checkpoint uses coord_area conditioning; supply the YAML config')
    area_paths={a:area_paths[a] for a in areas}
    return build_conditioner('coord_area',area_paths=area_paths)

def autoencode(enc,dec,x,sample=False):
    """One forward pass for packed inputs. Returns mu, logvar, reconstruction, RGB target.

    The decoder receives the location vector when it was built with cond_dims>0. Old
    3-channel models and test doubles without ``cond_dims`` take the legacy path."""
    from .conditioning import split_input,cond_vector
    rgb,maps=split_input(x)
    mu,logvar=enc(x)
    z=mu.float()+torch.randn_like(mu.float())*torch.exp(.5*logvar.float()) if sample else mu
    cond_dims=getattr(dec,'cond_dims',0)
    recon=dec(z,cond_vector(maps).to(z.device)) if cond_dims else dec(z)
    return mu,logvar,recon,rgb

def _gaussian_window(size=11,sigma=1.5,device='cpu'):
    g=torch.arange(size,dtype=torch.float32,device=device)-(size-1)/2
    g=torch.exp(-g.square()/(2*sigma*sigma));g=g/g.sum()
    return (g[:,None]*g[None,:])[None,None]

def ssim_map(a,b,window=11,sigma=1.5):
    """Per-pixel SSIM averaged over channels for [-1,1] images: (B,H,W) in [-1,1]."""
    a=(a.float()+1)/2;b=(b.float()+1)/2
    c=a.shape[1];w=_gaussian_window(window,sigma,a.device).expand(c,1,window,window)
    pad=window//2
    blur=lambda t:F.conv2d(F.pad(t,(pad,)*4,mode='reflect'),w,groups=c)
    mu_a,mu_b=blur(a),blur(b)
    va=blur(a*a)-mu_a.square();vb=blur(b*b)-mu_b.square();cov=blur(a*b)-mu_a*mu_b
    c1,c2=.01**2,.03**2
    s=((2*mu_a*mu_b+c1)*(2*cov+c2))/((mu_a.square()+mu_b.square()+c1)*(va+vb+c2))
    return s.mean(1)

SCORE_MODES=('l1','ssim','mix')

def residual_map(inp,pred,mode='l1'):
    """Per-pixel residual on RGB in [0,1]: L1/2, (1-SSIM)/2, or their average."""
    if mode not in SCORE_MODES:raise ValueError(f'score mode must be one of {SCORE_MODES}')
    l1=lambda:(inp-pred).abs().mean(1)/2.0
    ss=lambda:((1-ssim_map(inp,pred))/2).clamp(0,1)
    if mode=='l1':return l1()
    if mode=='ssim':return ss()
    return .5*l1()+.5*ss()


def checkpoint_patch_settings(checkpoint,patch=None,stride=None):
    """Use trained source size; prevent accidentally testing a different scale."""
    recorded=checkpoint.get('config',{}).get('patch_size')
    if recorded is not None and patch is not None and int(patch)!=int(recorded):
        raise ValueError(f'Patch-size mismatch: checkpoint trained at {recorded}, requested {patch}. Use a new matching experiment.')
    patch=int(recorded if patch is None and recorded is not None else patch if patch is not None else 224)
    stride=int(stride if stride is not None else 64 if patch>=224 else max(1,patch//4))
    if patch<1 or stride<1:raise ValueError('Patch size and stride must be positive')
    return patch,stride

def transform_frame(frame, tx=0,ty=0,angle=0,scale=1):
    h,w=frame.shape[:2]
    M=cv2.getRotationMatrix2D((w/2,h/2),angle,scale)
    M[:,2] += (tx,ty)
    return cv2.warpAffine(frame,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)

def infer_map(frame,mask,enc,dec,device,patch=224,stride=64,coverage=.85,batch=32,sigma=1.,return_reconstruction=False,on_patch=None,
              conditioner=None,score_mode='l1',area_masks=None):
    """Fixed-grid reconstruction residual map. ``area_masks`` (name -> binary mask) adds
    per-area q99 scores restricted to covered pixels of each area."""
    h,w=frame.shape[:2]
    if conditioner is None:conditioner=getattr(enc,'conditioner',None)
    if conditioner is not None:conditioner=conditioner.for_frame(frame.shape)
    expected=3+(conditioner.n_channels if conditioner is not None else 0)
    if getattr(enc,'in_channels',expected)!=expected:
        raise ValueError(f'Encoder expects {enc.in_channels} input channels but conditioning provides {expected}; '
                         'load the checkpoint with r2ad.core.load_models or pass its conditioner')
    coords=boxes(mask,patch,stride,coverage)
    accum=np.zeros((h,w),np.float32);weights=np.zeros((h,w),np.float32)
    reconstructed=np.zeros((h,w,3),np.float32) if return_reconstruction else None
    # Keep window weights strictly positive at boundaries; no divide-by-zero seams.
    hann=np.outer(np.hanning(patch),np.hanning(patch)).astype(np.float32)
    hann=np.maximum(hann,.01)
    patch_scores=[]
    for begin in range(0,len(coords),batch):
        chunk=coords[begin:begin+batch]
        cpu_inputs=torch.stack([extract(frame,b,conditioner=conditioner) for b in chunk])
        inp=cpu_inputs.to(device)
        with torch.inference_mode():
            _,_,pred,rgb_in=autoencode(enc,dec,inp)
            residual=residual_map(rgb_in.float(),pred.float(),score_mode).cpu().numpy()
            if return_reconstruction or on_patch is not None:
                rgb=((pred.float().permute(0,2,3,1).cpu().numpy()+1)/2).clip(0,1)
        for index,(b,res) in enumerate(zip(chunk,residual)):
            x,y,p,_=b
            resized=cv2.resize(res,(p,p),interpolation=cv2.INTER_LINEAR)
            if sigma>0:resized=cv2.GaussianBlur(resized,(0,0),sigma)
            accum[y:y+p,x:x+p] += resized*hann[:p,:p] if p==patch else resized*np.maximum(np.outer(np.hanning(p),np.hanning(p)),.01)
            weights[y:y+p,x:x+p] += hann[:p,:p] if p==patch else np.maximum(np.outer(np.hanning(p),np.hanning(p)),.01)
            if return_reconstruction:
                reconstructed[y:y+p,x:x+p]+=cv2.resize(rgb[index],(p,p),interpolation=cv2.INTER_LINEAR)*hann[...,None]
            patch_scores.append(float(np.quantile(res,.99)))
            if on_patch is not None:
                covered=(weights>0)&(mask>0)
                current=np.divide(accum,weights,out=np.zeros_like(accum),where=weights>0)
                current[mask==0]=0
                on_patch(dict(index=begin+index+1,total=len(coords),box=b,
                              input_rgb=((cpu_inputs[index,:3].permute(1,2,0).numpy()+1)/2).clip(0,1),
                              reconstruction_rgb=rgb[index],patch_error=res,map=current,covered=covered))
    valid=(weights>0)&(mask>0)
    amap=np.divide(accum,weights,out=np.zeros_like(accum),where=weights>0)
    amap[mask==0]=0
    if not valid.any():raise ValueError('No valid pixels after patch stitching')
    score=float(np.quantile(amap[valid],.99))
    result={'score':score,'map':amap,'covered':valid,'boxes':coords,'patch_scores':patch_scores,'coverage_ratio':float(valid.sum()/max(mask.sum(),1)),
            'score_mode':score_mode}
    if area_masks:
        result['area_scores'],result['area_coverage']=area_scores(amap,valid,area_masks)
    if return_reconstruction:
        reconstructed=np.divide(reconstructed,weights[...,None],out=np.zeros_like(reconstructed),where=weights[...,None]>0)
        reconstructed[~valid]=0
        result['reconstruction']=np.ascontiguousarray((reconstructed[...,::-1]*255).clip(0,255).astype(np.uint8))
    return result

def area_scores(amap,valid,area_masks,quantile=.99):
    """q99 of the stitched map inside each component area (covered pixels only).

    Returns (scores, coverage); an area with no covered pixel gets NaN, never 0, so that
    an uncovered area is not silently reported as normal."""
    scores,coverage={},{}
    for name,area in area_masks.items():
        area=area>0
        if area.shape!=amap.shape:raise ValueError(f'Area mask {name} {area.shape} does not match map {amap.shape}')
        sel=valid&area
        coverage[name]=float(sel.sum()/max(area.sum(),1))
        scores[name]=float(np.quantile(amap[sel],quantile)) if sel.any() else float('nan')
    return scores,coverage

def save_map(out,frame,mask,result,vmin=0.,vmax=.5):
    from matplotlib import colormaps
    if not 0 <= vmin < vmax <= 1:
        raise ValueError('Require 0 <= vmin < vmax <= 1')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    amap=result['map'];valid=result['covered']
    # Fixed RGB residual scale permits comparison across frames; no per-image normalization.
    rgb=colormaps['Reds'](np.clip((amap-vmin)/(vmax-vmin),0,1),bytes=True)[...,:3]
    heat=np.ascontiguousarray(rgb[...,::-1])
    heat[(mask>0)&~valid]=(140,140,140)
    heat[mask==0]=(255,255,255)
    overlay=frame.copy(); overlay[valid]=cv2.addWeighted(frame,.6,heat,.4,0)[valid]
    cv2.imwrite(str(out),overlay)
    cv2.imwrite(str(out.with_name(out.stem+'_heat.png')),heat)
    np.save(str(out.with_suffix('.npy')),amap)
    out.with_name(out.stem+'_scale.json').write_text(json.dumps(dict(cmap='Reds',vmin=vmin,vmax=vmax)))
