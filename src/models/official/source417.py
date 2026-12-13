"""Only author-source models. No fallback architecture. Controlled training adaptation."""
import importlib, json, os, subprocess, sys, copy, re
from pathlib import Path
import torch
from torch import nn
URLS={'afdseg':'https://github.com/promisedong/AFDSeg.git','transunet':'https://github.com/Beckschen/TransUNet.git'}

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()

def install(name,root,requested=''):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    checkout=root/name; lock=root/(name+'.json')
    if requested and not re.fullmatch('[0-9a-f]{40}',requested): raise ValueError('Use full upstream SHA')
    old=json.loads(lock.read_text()) if lock.exists() else None
    if old and requested and requested!=old['commit']: raise ValueError('Conflicting upstream lock')
    if not checkout.exists(): subprocess.run(['git','clone',URLS[name],str(checkout)],check=True,timeout=600)
    if git(checkout,'remote','get-url','origin')!=URLS[name]: raise ValueError('Unexpected upstream remote')
    if git(checkout,'status','--porcelain','--untracked-files=no'): raise ValueError('Dirty upstream source')
    commit=(old or {}).get('commit') or requested or git(checkout,'rev-parse','HEAD')
    subprocess.run(['git','-C',str(checkout),'checkout','--detach',commit],check=True,timeout=120)
    record={'repository':URLS[name],'commit':git(checkout,'rev-parse','HEAD')}
    if old and record!=old: raise ValueError('Upstream lock mismatch')
    lock.write_text(json.dumps(record,indent=2)); return checkout,record['commit']

def source(name,source_dir,source_commit):
    root=Path(source_dir).resolve()
    if not re.fullmatch('[0-9a-f]{40}',source_commit) or git(root,'rev-parse','HEAD')!=source_commit: raise ValueError('Upstream commit mismatch')
    if git(root,'remote','get-url','origin')!=URLS[name] or git(root,'status','--porcelain','--untracked-files=no'): raise ValueError('Wrong or edited upstream source')
    sys.path.insert(0,str(root)); return root

def binary(z,x):
    if z.ndim!=4 or z.shape[1]!=2 or z.shape[-2:]!=x.shape[-2:]: raise ValueError(f'Invalid upstream binary logits {z.shape}; expected two channels at input resolution')
    return z[:,1:2]-z[:,:1]



def resolve_source_config(name, config):
    """Resolve the author-source lock into the persisted checkpoint config."""
    cfg=dict(config)
    if bool(cfg.get('source_dir')) != bool(cfg.get('source_commit')):
        raise ValueError('Specify both source_dir and source_commit or neither')
    if not cfg.get('source_dir'):
        base=Path(os.environ.get('BT417_UPSTREAM_ROOT','third_party/auto417')).resolve()
        cfg['source_dir']=str(base/name)
        cfg['source_commit']=json.loads((base/(name+'.json')).read_text())['commit']
    cfg['source_dir']=str(Path(cfg['source_dir']).resolve())
    return cfg
