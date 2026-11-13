#!/usr/bin/env python3
import argparse,csv,json,sys
from pathlib import Path
import cv2,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from r2ad.core import images,read_mask,load_models,infer_map,save_map,transform_frame,checkpoint_patch_settings,checkpoint_conditioner,SCORE_MODES
from r2ad.conditioning import component_mask_paths,load_area_stack,COMPONENT_AREAS
from r2ad.config import resolve, DEFAULT_CONFIG, load_config
from r2ad.mcap_data import load_manifest, McapFrameReader
from r2ad.frame_manifest import read_frame_manifest

def main():
    p=argparse.ArgumentParser(description='R2AD inference, validation threshold calibration and shift tests')
    p.add_argument('--dataset-source',choices=('images','mcap'),default='images')
    p.add_argument('--manifest',help='Indexed MCAP manifest')
    p.add_argument('--split',choices=('train','val','test'),help='MCAP split override')
    p.add_argument('--config',default=str(DEFAULT_CONFIG));p.add_argument('--safety-area',required=True,choices=('PLeft','PRight','RoboArm','ConvBelt','SafetyZone'))
    p.add_argument('--input');p.add_argument('--mask');p.add_argument('--checkpoint')
    p.add_argument('--output-dir');p.add_argument('--threshold-json')
    p.add_argument('--calibrate',action='store_true',help='Compute a normal-only percentile threshold')
    p.add_argument('--threshold-percentile',type=float,default=99.0)
    p.add_argument('--patch-size',type=int,default=None,help='Defaults to checkpoint training size; mismatches are rejected');p.add_argument('--stride',type=int,default=None)
    p.add_argument('--min-coverage',type=float,default=.85);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--sigma',type=float,default=1.);p.add_argument('--save-maps',action='store_true')
    p.add_argument('--map-vmin',type=float,default=0.)
    p.add_argument('--map-vmax',type=float,default=.5)
    p.add_argument('--tx',type=float,default=0);p.add_argument('--ty',type=float,default=0)
    p.add_argument('--angle',type=float,default=0);p.add_argument('--scale',type=float,default=1)
    p.add_argument('--device',default='auto');p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--score-mode',choices=SCORE_MODES,default=None,
                   help='Residual: l1 (legacy), ssim or mix. Default: the calibrated mode in --threshold-json, else l1')
    p.add_argument('--area-scores',action=argparse.BooleanOptionalAction,default=True,
                   help='Also score/threshold each component area (PLeft, PRight, RoboArm, ConvBelt) inside the model mask')
    args=p.parse_args()
    if not 0 <= args.map_vmin < args.map_vmax <= 1:
        p.error('Require 0 <= map-vmin < map-vmax <= 1')
    if args.dataset_source=='mcap':
        cfg=load_config(args.config);root=Path(cfg['data']['dataset_base']).expanduser();rcfg=cfg.get('r2ad') or {}
        mask_cfg=(rcfg.get('safety_zone_mask') or cfg.get('data',{}).get('mask_types',{}).get('SafetyZone')) if args.safety_area=='SafetyZone' else cfg['data']['mask_types'].get(args.safety_area)
        args.mask=args.mask or mask_cfg
        if not args.mask:raise ValueError('No area mask configured')
        args.mask=str(root/args.mask if not Path(args.mask).is_absolute() else args.mask)
        args.manifest=args.manifest or rcfg.get('manifest') or str(root/'r2ad'/'manifest.csv')
        args.manifest=str(root/args.manifest if not Path(args.manifest).is_absolute() else args.manifest)
        base=Path(cfg.get('results',{}).get('output_dir','results'))/str(rcfg.get('dataset_version','V6'))/'r2ad'/args.safety_area
        args.checkpoint=args.checkpoint or str(base/'model_r2ad.pt')
        args.output_dir=args.output_dir or str(base/('calibration' if args.calibrate else 'test'))
        if not args.threshold_json and not args.calibrate:args.threshold_json=str(base/'calibration'/'threshold.json')
        args.split=args.split or ('val' if args.calibrate else 'test')
        if args.calibrate and args.split!='val':p.error('Calibration must use normal validation split')
    else:args=resolve(args,'calibrate' if args.calibrate else 'evaluate')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    enc,dec,ck=load_models(args.checkpoint,device)
    args.patch_size,args.stride=checkpoint_patch_settings(ck,args.patch_size,args.stride)
    yaml_cfg=load_config(args.config) if Path(args.config).is_file() else None
    conditioner=checkpoint_conditioner(ck,yaml_cfg)
    area_paths=component_mask_paths(yaml_cfg,strict=False) if (args.area_scores and yaml_cfg) else {}
    area_names,area_stack=load_area_stack(area_paths) if area_paths else ((),None)
    if args.area_scores and not area_names:
        print('[warn] No component masks found in data.mask_types; per-area scores disabled',flush=True)
    if args.dataset_source=='mcap':
        paths=load_manifest(args.manifest,args.split)
        if args.calibrate and any(r['label']!='normal' for r in paths):raise ValueError('Calibration must be normal-only')
        reader=McapFrameReader()
    else:paths=images(args.input)
    frame_labels = {}
    if args.dataset_source == 'images' and Path(args.input).suffix.lower() == '.csv':
        frame_labels = {str(row['source']): row for row in read_frame_manifest(args.input, with_metadata=True)}
    if args.max_frames>0:paths=paths[:args.max_frames]
    if not paths:raise ValueError('No input frames')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if args.calibrate and (args.tx or args.ty or args.angle or args.scale!=1.):
        p.error('Calibrate on unshifted normal validation images only')
    tau=None;area_tau={}
    if args.threshold_json and not args.calibrate:
        cfg=json.loads(Path(args.threshold_json).read_text())
        calibrated_mode=cfg.get('score_mode','l1')
        if args.score_mode is None:args.score_mode=calibrated_mode
        expected={k:getattr(args,k) for k in ('patch_size','stride','min_coverage','sigma')}
        expected['score_mode']=args.score_mode
        for k,v in expected.items():
            if cfg.get(k,'l1' if k=='score_mode' else None)!=v:raise ValueError(f'Threshold config mismatch for {k}: calibrated {cfg.get(k)}, current {v}')
        tau=float(cfg['threshold']);area_tau={k:float(v) for k,v in (cfg.get('area_thresholds') or {}).items()}
    args.score_mode=args.score_mode or 'l1'
    print(f'[setup] condition={conditioner.mode} score_mode={args.score_mode} patch={args.patch_size} stride={args.stride} '
          f'areas={list(area_names) or "-"}',flush=True)
    records=[]
    for i,path in enumerate(paths):
        frame=reader.read(path) if args.dataset_source=='mcap' else cv2.imread(str(path))
        if frame is None:raise RuntimeError(f'Unreadable input: {path}')
        mask=read_mask(args.mask,frame.shape)
        frame=transform_frame(frame,args.tx,args.ty,args.angle,args.scale) if (args.tx or args.ty or args.angle or args.scale!=1) else frame
        area_masks=None
        if area_names:
            if area_stack.shape[1:]!=frame.shape[:2]:raise ValueError(f'Component masks {area_stack.shape[1:]} do not match frame {frame.shape[:2]}')
            # Only areas that overlap this model's mask can be scored.
            area_masks={n:m&mask for n,m in zip(area_names,area_stack) if (m&mask).any()}
        result=infer_map(frame,mask,enc,dec,device,args.patch_size,args.stride,args.min_coverage,args.batch_size,args.sigma,
                         conditioner=conditioner,score_mode=args.score_mode,area_masks=area_masks)
        identifier=(f"{path['scenario']}:{path['ordinal']}" if args.dataset_source=='mcap' else str(path))
        rec={'file':identifier,'score':result['score'],'n_patches':len(result['boxes']),
             'covered_mask_fraction':result['coverage_ratio'],'tx':args.tx,'ty':args.ty,'angle':args.angle,'scale':args.scale}
        if frame_labels:
            annotation = frame_labels[identifier]
            area_label = annotation.get(f'label_{args.safety_area}', annotation.get('label', 'unknown'))
            rec.update(ground_truth=area_label,
                       **{key: annotation.get(key, '') for key in
                          ('scenario', 'camera', 'frame_id', 'label_PLeft', 'label_PRight', 'label_RoboArm', 'label_ConvBelt')})
        for name,value in (result.get('area_scores') or {}).items():
            rec[f'score_{name}']=value;rec[f'coverage_{name}']=result['area_coverage'][name]
        if tau is not None:rec.update(threshold=tau,anomalous=int(result['score']>tau))
        if area_tau:
            flags={n:int(rec[f'score_{n}']>t) for n,t in area_tau.items() if f'score_{n}' in rec and np.isfinite(rec[f'score_{n}'])}
            for n,f in flags.items():rec[f'anomalous_{n}']=f
            rec['anomalous_any_area']=int(any(flags.values()))
        records.append(rec)
        if args.save_maps:save_map(out/f'{i:06d}_overlay.png',frame,mask,result,args.map_vmin,args.map_vmax)
        print(f'[{i+1}/{len(paths)}] {identifier} score={result["score"]:.6f} coverage={result["coverage_ratio"]:.3f}')
    with (out/'scores.csv').open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in records for k in r))
        writer=csv.DictWriter(f,fieldnames=fields,restval='');writer.writeheader();writer.writerows(records)
    if args.calibrate:
        scores=np.array([r['score'] for r in records]);tau=float(np.percentile(scores,args.threshold_percentile))
        area_thresholds={}
        for name in area_names:
            values=np.array([r.get(f'score_{name}',np.nan) for r in records],dtype=float)
            values=values[np.isfinite(values)]
            if len(values):area_thresholds[name]=float(np.percentile(values,args.threshold_percentile))
        config={'threshold':tau,'calibration_percentile':args.threshold_percentile,
                **{k:getattr(args,k) for k in ('patch_size','stride','min_coverage','sigma','score_mode')},
                'area_thresholds':area_thresholds,'condition':conditioner.mode,
                'scorer':{'l1':'mean_absolute_residual_rgb','ssim':'one_minus_ssim_rgb','mix':'mean_of_l1_and_ssim'}[args.score_mode]+'_gaussian_stitched_q99',
                'n_calibration_frames':len(scores),'checkpoint':str(args.checkpoint)}
        (out/'threshold.json').write_text(json.dumps(config,indent=2))
        print('[calibrated]',tau,'saved',out/'threshold.json')
    elif tau is not None:
        print('[summary] anomalies',sum(r['anomalous'] for r in records),'/',len(records))
        if area_tau:print('[summary] any-area anomalies',sum(r.get('anomalous_any_area',0) for r in records),'/',len(records))
    else: print('[info] No threshold provided; scores only')
if __name__=='__main__':main()
