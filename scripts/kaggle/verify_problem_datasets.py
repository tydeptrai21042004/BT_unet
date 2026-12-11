#!/usr/bin/env python3
"""Full network acquisition, preprocessing and split validation (no GPU)."""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.kaggle.auto_acquire import acquire, validate, EXPECTED


def check_loaders(name, work, splits, image_size, *, full_scan=False, smoke_device=None, all_models=False, smoke_batch_size=2):
    import torch
    from torch.utils.data import DataLoader
    from src.datasets import build_dataset, build_eval_transforms, build_train_transforms
    report = {}
    for part, expected in splits.items():
        ds = build_dataset(name, work, split=part, image_size=image_size,
                           transform=build_eval_transforms(image_size=image_size))
        if set(ds.get_ids()) != expected or len(ds) != len(expected):
            raise ValueError(f'{name}/{part}: loader membership differs from split')
        seen = set()
        for batch in DataLoader(ds, batch_size=6, shuffle=False, num_workers=0):
            x, y = batch['image'], batch['mask']
            if x.shape[1:] != (3,image_size,image_size) or y.shape[1:] != (1,image_size,image_size):
                raise ValueError(f'{name}/{part}: unexpected tensor shape')
            if not torch.isfinite(x).all() or not ((y == 0) | (y == 1)).all():
                raise ValueError(f'{name}/{part}: non-finite image or nonbinary mask')
            seen.update(batch['id'])
            if not full_scan: break
        if full_scan and seen != expected: raise ValueError(f'{name}/{part}: incomplete loader scan')
        report[part] = len(seen)
    ds = build_dataset(name, work, split='train', image_size=image_size,
                       transform=build_train_transforms(image_size=image_size, preset="strong"))
    batch = next(iter(DataLoader(ds, batch_size=smoke_batch_size, shuffle=False, num_workers=0)))
    if batch['image'].shape != (smoke_batch_size,3,image_size,image_size) or batch['mask'].shape != (smoke_batch_size,1,image_size,image_size):
        raise ValueError('Augmented train batch has wrong shape')
    if not torch.isfinite(batch['image']).all() or not ((batch['mask']==0)|(batch['mask']==1)).all():
        raise ValueError('Augmented train batch has invalid data')
    smoke = {}
    if smoke_device:
        import yaml
        from src.models import build_model
        import csv, gc
        from scripts.train_one import build_loss, build_optimizer
        from src.engine.output_utils import compute_supervised_loss, parse_model_output
        device = torch.device(smoke_device)
        x, y = batch['image'].to(device), batch['mask'].to(device)
        configs = ['unet', 'dapr_hermitian']
        if all_models:
            if (ROOT/'BT_UNET_PLAN_AUTO_441.csv').is_file():
                from scripts.kaggle.extension441 import BASELINES
                configs = [*BASELINES, 'dapr_hermitian']
            else:
                with (ROOT/'BT_UNET_PLAN_AUTO_324.csv').open(newline='') as f:
                    names = list(dict.fromkeys(r['model'] for r in csv.DictReader(f) if r['dataset']==name))
                configs = ['dapr_hermitian' if n=='dapr_unet' else n for n in names]
        for cfg_name in configs:
            cfg = yaml.safe_load((ROOT/'configs/fair'/f'{cfg_name}.yaml').read_text())
            tr = cfg['train']
            model = build_model(cfg['model']['name'], config={k:v for k,v in cfg['model'].items() if k!='name'}).to(device).train()
            opt = build_optimizer(model,cfg)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss, _, parsed = compute_supervised_loss(pred,y, main_loss_fn=build_loss(tr.get('loss','bce_dice')),
                aux_loss_fn=build_loss(tr.get('aux_loss',tr.get('loss','bce_dice'))) if tr.get('aux_output_weights') is not None else None,
                aux_weights=tr.get('aux_output_weights'), boundary_loss_fn=build_loss(tr['boundary_loss']) if tr.get('boundary_loss') else None,
                boundary_weight=float(tr.get('boundary_weight',0)), use_aux_outputs=bool(tr.get('aux_loss_weight',1)))
            if parsed.main.shape != y.shape or not torch.isfinite(loss): raise ValueError(f'{cfg_name}: output/loss invalid')
            loss.backward()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().sum()>0 for g in grads):
                raise ValueError(f'{cfg_name}: missing or invalid gradients')
            opt.step()
            model.eval()
            with torch.no_grad():
                out=parse_model_output(model(x)).main
                if out.shape!=y.shape or not torch.isfinite(out).all(): raise ValueError(f'{cfg_name}: evaluation output invalid')
            smoke[cfg_name] = {'status':'PASS','loss':float(loss.detach().cpu()),'batch_size':smoke_batch_size,'image_size':image_size}
            print('[MODEL SMOKE PASS]',name,cfg_name,flush=True)
            del model, opt, pred, loss, parsed, grads, out
            gc.collect()
            if device.type=='cuda': torch.cuda.empty_cache()
    return {'samples_checked':report,'full_scan':full_scan,'augmented_train_batch':'PASS','smoke':smoke}


def check_one(name, cache, image_size=352, *, full_scan=False, smoke_device=None, all_models=False, smoke_batch_size=2):
    cache.mkdir(parents=True,exist_ok=True)
    receipt = acquire(name, cache)
    pairs = validate(Path(receipt['path']), name)
    with tempfile.TemporaryDirectory(prefix='bt_validate_', dir=cache) as td:
        work = Path(td)
        subprocess.run([sys.executable, str(ROOT/'scripts/prepare_dataset.py'), '--dataset', name,
                        '--source-dir', receipt['path'], '--data-root', str(work), '--image-size', str(image_size),
                        '--skip-raw-copy', '--force'], cwd=ROOT, check=True)
        split_cmd = [sys.executable, str(ROOT/'scripts/make_splits.py'), '--dataset', name,
                     '--data-root', str(work), '--image-size', str(image_size), '--seed', '42']
        if name in {'isbi2012','cvc_clinicdb','cvc_colondb','etis'}: split_cmd += ['--strategy','contiguous']
        if name == 'ph2': split_cmd += ['--ph2-labels', str(Path(receipt['path'])/'diagnoses.json')]
        subprocess.run(split_cmd, cwd=ROOT, check=True)
        splits = {part: set((work/'splits'/name/(part+'.txt')).read_text().splitlines()) for part in ('train','val','test')}
        if any(not v for v in splits.values()) or sum(map(len,splits.values())) != len(set.union(*splits.values())) or set.union(*splits.values()) != {p[0] for p in pairs}:
            raise ValueError('Invalid split coverage or overlap')
        if name == 'bus_uclm':
            groups = [{sid.split('_')[0] for sid in v} for v in splits.values()]
            if sum(map(len,groups)) != len(set.union(*groups)) or len(set.union(*groups)) != 38:
                raise ValueError('BUS patient leakage')
        loaders = check_loaders(name, work, splits, image_size, full_scan=full_scan, smoke_device=smoke_device, all_models=all_models, smoke_batch_size=smoke_batch_size)
        return {'status':'PASS','pairs':len(pairs),'splits':{k:len(v) for k,v in splits.items()},'receipt':receipt,'loaders':loaders}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=tuple(EXPECTED),default=list(EXPECTED))
    p.add_argument('--cache',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    p.add_argument('--image-size',type=int,default=352)
    p.add_argument('--full-loader-scan',action='store_true')
    p.add_argument('--smoke-device',choices=('cpu','cuda'),default=None)
    p.add_argument('--all-models',action='store_true'); p.add_argument('--smoke-batch-size',type=int,default=2)
    a=p.parse_args(); a.cache.mkdir(parents=True,exist_ok=True); a.report.parent.mkdir(parents=True,exist_ok=True)
    results={}
    for name in a.datasets:
        try: results[name]=check_one(name,a.cache,a.image_size,full_scan=a.full_loader_scan,smoke_device=a.smoke_device,all_models=a.all_models,smoke_batch_size=a.smoke_batch_size)
        except Exception as exc: results[name]={'status':'FAIL','error':repr(exc)}
        a.report.write_text(json.dumps(results,indent=2)+'\n')
        print('[FULL DATA VALIDATION]',name,results[name]['status'],flush=True)
    return int(any(v['status']!='PASS' for v in results.values()))
if __name__=='__main__': raise SystemExit(main())
