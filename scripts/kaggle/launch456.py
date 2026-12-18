"""Kaggle clone launcher implementation, called by either standalone single cell."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
from datetime import datetime
URL='https://github.com/tydeptrai21042004/BT_unet.git'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def zip_files(target,base,files,limit=None):
    tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for f in sorted(set(files)):z.write(f,f.relative_to(base))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC verification failed')
    if limit is not None and tmp.stat().st_size>limit:
        tmp.unlink();raise ValueError('Compact result exceeds 100 MB; no evidence silently removed')
    tmp.replace(target);return target
def restore(archive,base,identity,recovery=False):
    with zipfile.ZipFile(archive) as z:
        if json.loads(z.read('source_identity.json'))!=identity:raise ValueError('Imported ZIP identity mismatch')
        for name in z.namelist():
            p=Path(name)
            if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe import path')
            if name=='source_identity.json' or name.endswith('/'):continue
            if recovery:
                if not (len(p.parts)==3 and p.parts[0]=='experiments' and p.name=='recovery.pt'):continue
            else:
                if p.suffix not in ('.json','.csv','.txt','.yaml','.png'):continue
                if p.parts[0] not in ('experiments','qualitative'):continue
                if p.parts[0]=='experiments' and any(x in p.parts for x in ('checkpoints','probabilities','masks')):continue
            out=base/p;out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists():
                h=hashlib.sha256()
                with z.open(name) as f:
                    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
                if sha(out)!=h.hexdigest():raise ValueError('Import conflict '+name)
            else:
                with z.open(name) as src,out.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
def run_session(session,session_hours=11.5,workers=2,repo_commit='',archive='',import_results='',import_recovery='',save_recovery=False,start=None):
    start=start or time.monotonic();work=Path('/kaggle/working');assert work.is_dir(),'Run on Kaggle'
    repo=Path(__file__).resolve().parents[2]
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if repo_commit and commit!=repo_commit:raise ValueError('Wrong repo commit')
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():raise ValueError('Tracked repo files modified')
    # Use temporary workspace: Kaggle output should include compact ZIP only unless recovery requested.
    base=Path('/kaggle/temp')/f'BT_AUTO456_S{session}_{commit[:12]}';base.mkdir(parents=True,exist_ok=True)
    identity={'protocol':'AUTO456_BUS_BRA','session':session,'repo_commit':commit,'manifest_sha256':sha(repo/'BT_UNET_PLAN_AUTO_456.csv')}
    lock=base/'source_identity.json'
    if lock.exists() and json.loads(lock.read_text())!=identity:raise ValueError('Workspace identity mismatch')
    lock.write_text(json.dumps(identity,indent=2))
    if import_results:restore(import_results,base,identity)
    if import_recovery:restore(import_recovery,base,identity,True)
    env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    for k in ('BT_KAGGLE_TEST_CPU','BT_KAGGLE_TEST_EPOCHS','BT_SPLITS_DIR','BT417_HISTORICAL_FINGERPRINTS'):env.pop(k,None)
    reserve=20*60 if save_recovery else 8*60
    remaining=session_hours*3600-(time.monotonic()-start)-reserve
    if remaining<900:raise RuntimeError('Insufficient session time')
    cmd=[sys.executable,'-u','-m','scripts.kaggle.pending456','--session',str(session),'--workdir',str(base),'--workers',str(workers),'--hours',str(remaining/3600)]
    if archive:cmd+=['--archive',archive]
    result=subprocess.run(cmd,cwd=repo,env=env,check=False)
    status=base/'status.json'
    print('Runner exit code:',result.returncode,flush=True)
    if status.exists():print(status.read_text(),flush=True)
    else:print('Dataset or preflight blocked before results; inspect runner output.',flush=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    files=[p for p in base.iterdir() if p.is_file() and p.suffix in ('.json','.csv')]
    # Include split data (small manifests only), selected input/GT and compact verified per-model evidence.
    for folder in (base/'qualitative',base/'data/splits/bus_bra'):
        files.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.png','.csv','.json','.txt'))
    for out in (base/'experiments').glob('*'):
        rec=out/'complete.json'
        if rec.is_file():
            data=json.loads(rec.read_text());files.append(rec)
            for name,h in data['evidence'].items():
                path=out/name
                if sha(path)!=h:raise ValueError('Cannot export modified evidence '+str(path))
                files.append(path)
        else:
            files.extend(p for p in (out/'config.yaml',out/'profile.json') if p.is_file())
    shutil.copy2(repo/'BT_UNET_PLAN_AUTO_456.csv',base/'manifest.csv');files.append(base/'manifest.csv')
    path=zip_files(work/f'BT_UNET_AUTO456_S{session}_RESULTS_{stamp}.zip',base,files,100_000_000)
    print('Compact results:',path,round(path.stat().st_size/1e6,3),'MB',flush=True)
    if save_recovery:
        recoveries=[p for p in (base/'experiments').glob('*/recovery.pt') if not (p.parent/'complete.json').exists()]
        if recoveries:
            rp=zip_files(work/f'BT_UNET_AUTO456_S{session}_RECOVERY_{stamp}.zip',base,[lock]+recoveries)
            print('Separate optional recovery (may exceed 100 MB):',rp,flush=True)
    try:
        from IPython.display import display,FileLink
        os.chdir(work);display(FileLink(path.name))
        if save_recovery and recoveries:display(FileLink(rp.name))
    except ImportError:pass
    print('Completed ZIP contains no fabricated results; pending IDs may require another session.')
    return path
