#!/usr/bin/env python3
"""Full network acquisition, preprocessing and split validation (no GPU)."""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.kaggle.auto_acquire import acquire, validate, EXPECTED


def check_one(name, cache, image_size=352):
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
        subprocess.run(split_cmd, cwd=ROOT, check=True)
        splits = {part: set((work/'splits'/name/(part+'.txt')).read_text().splitlines()) for part in ('train','val','test')}
        if any(not v for v in splits.values()) or sum(map(len,splits.values())) != len(set.union(*splits.values())) or set.union(*splits.values()) != {p[0] for p in pairs}:
            raise ValueError('Invalid split coverage or overlap')
        if name == 'bus_uclm':
            groups = [{sid.split('_')[0] for sid in v} for v in splits.values()]
            if sum(map(len,groups)) != len(set.union(*groups)) or len(set.union(*groups)) != 38:
                raise ValueError('BUS patient leakage')
        return {'status':'PASS','pairs':len(pairs),'splits':{k:len(v) for k,v in splits.items()},'receipt':receipt}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=tuple(EXPECTED),default=list(EXPECTED))
    p.add_argument('--cache',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    p.add_argument('--image-size',type=int,default=352)
    a=p.parse_args(); a.cache.mkdir(parents=True,exist_ok=True); a.report.parent.mkdir(parents=True,exist_ok=True)
    results={}
    for name in a.datasets:
        try: results[name]=check_one(name,a.cache,a.image_size)
        except Exception as exc: results[name]={'status':'FAIL','error':repr(exc)}
        a.report.write_text(json.dumps(results,indent=2)+'\n')
        print('[FULL DATA VALIDATION]',name,results[name]['status'],flush=True)
    return int(any(v['status']!='PASS' for v in results.values()))
if __name__=='__main__': raise SystemExit(main())
