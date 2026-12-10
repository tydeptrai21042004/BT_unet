# Paste this entire file into one Kaggle Python cell. Internet ON, GPU T4 ON.
import os, sys, subprocess, time, json, csv
from pathlib import Path
from IPython.display import display, FileLink
REPO_URL='https://github.com/tydeptrai21042004/BT_unet.git'
PINNED_COMMIT='' # optionally pin the new GitHub commit after uploading patch
FIRST_EXPERIMENT=1 # begin at 1 when attaching all previous result archives
LAST_EXPERIMENT=402
SESSION_HOURS=11.5
REUSE_DIR='/kaggle/input'
REQUIRE_PRIOR_ARCHIVES=True # prevent accidental retraining when old ZIPs are missing
PLAN_ONLY=False
CHECK_PH2_ONLY=False # True for real-data download/preparation check without training
started=time.monotonic()
work=Path('/kaggle/working'); assert work.is_dir(), 'Run on Kaggle'
assert 1<=FIRST_EXPERIMENT<=LAST_EXPERIMENT<=402 and .25<=SESSION_HOURS<=12
base=work/'BT_UNET_AUTO402'; base.mkdir(exist_ok=True)
checkout=work/'BT_unet_auto402_checkout'
if not checkout.exists(): subprocess.run(['git','clone',REPO_URL,str(checkout)],check=True)
else:
    remote=subprocess.check_output(['git','-C',str(checkout),'remote','get-url','origin'],text=True).strip()
    if remote.rstrip('/')!=REPO_URL.rstrip('/'): raise RuntimeError('Unexpected Git repository')
    subprocess.run(['git','-C',str(checkout),'fetch','origin'],check=True)
    if not PINNED_COMMIT: subprocess.run(['git','-C',str(checkout),'merge','--ff-only','origin/HEAD'],check=True)
if PINNED_COMMIT: subprocess.run(['git','-C',str(checkout),'checkout','--detach',PINNED_COMMIT],check=True)
commit=subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
runner=checkout/'scripts/kaggle/multi_t4_runner.py'
assert '--unified-402' in runner.read_text(), 'Upload code-change ZIP to GitHub first'
base_env=os.environ.copy(); base_env.pop('BT_AUTO_EXCLUDE_DATASETS',None); base_env.pop('BT_KAGGLE_TEST_EPOCHS',None)
base_env.update(BT_KAGGLE_WORKDIR=str(base),BT_T4_MONOTONIC_START=str(started),BT_UNET_COMMIT=commit,PYTHONUNBUFFERED='1')
cmd=[sys.executable,'-u',str(runner),'--scope','AUTO','--unified-402','--one-based','--start-index',str(FIRST_EXPERIMENT),'--end-experiment',str(LAST_EXPERIMENT),'--max-hours',str(SESSION_HOURS),'--bundle-session']
subprocess.run(cmd+['--plan-only'],cwd=checkout,env=base_env,check=True)
with (base/'BT_UNET_PLAN_AUTO.csv').open() as f: plan=list(csv.DictReader(f))
assert len(plan)==402 and len({r['id'] for r in plan})==402
assert not {'bus_uclm','isic2018'} & {r['dataset'] for r in plan}
assert sum(r['dataset']=='ph2' for r in plan)==39
print('[COMMIT]',commit,'[VALIDATED] 402 entries, PH2=39')
if CHECK_PH2_ONLY:
    cache=base/'ph2_preflight'; data=base/'ph2_preflight_data'
    subprocess.run([sys.executable,'scripts/kaggle/auto_acquire.py','--dataset','ph2','--cache',str(cache)],cwd=checkout,env=base_env,check=True)
    receipt=json.loads((cache/'ph2.json').read_text()); source=Path(receipt['path'])
    subprocess.run([sys.executable,'scripts/prepare_dataset.py','--dataset','ph2','--data-root',str(data),'--source-dir',str(source),'--skip-raw-copy','--force','--image-size','352'],cwd=checkout,env=base_env,check=True)
    subprocess.run([sys.executable,'scripts/make_splits.py','--dataset','ph2','--data-root',str(data),'--image-size','352','--ph2-labels',str(source/'diagnoses.json')],cwd=checkout,env=base_env,check=True)
    subprocess.run([sys.executable,'-c',"from src.datasets import build_dataset; import sys; ds=[build_dataset('ph2',sys.argv[1],split=p,image_size=352) for p in ('train','val','test')]; assert [len(d) for d in ds]==[160,20,20]; [d[0] for d in ds]; print('PH2 data-loader verified: 160/20/20')",str(data)],cwd=checkout,env=base_env,check=True)
    print('[PH2 REAL DATA PREFLIGHT PASSED]',receipt)
elif not PLAN_ONLY:
    import torch
    assert torch.cuda.is_available(), 'Enable GPU T4 in Kaggle settings'
    archives=sorted(Path(REUSE_DIR).rglob('BT_UNET_SESSION_AUTO_*.zip'))
    print('[PRIOR ARCHIVES]',len(archives))
    if not archives and REQUIRE_PRIOR_ARCHIVES:
        raise RuntimeError('Attach previous BT_UNET_SESSION_AUTO_*.zip files as Kaggle inputs. Set REQUIRE_PRIOR_ARCHIVES=False only for intentional training without old results.')
    if not archives: print('[WARNING] No previous archives found; old runs cannot be automatically reused.')
    if archives: cmd+=['--reuse-dir',REUSE_DIR]
    result=subprocess.run(cmd,cwd=checkout,env=base_env,check=False)
    os.chdir(work)
    for p in sorted(base.glob('BT_UNET_SESSION_AUTO_*.zip'))+sorted(base.glob('BT_UNET_*AUTO.csv'))+sorted(base.glob('BT_UNET_NEXT_AUTO.json')):
        display(FileLink(str(p.relative_to(work))))
    state=base/'BT_UNET_NEXT_AUTO.json'
    if state.exists(): print('[SESSION STATUS]',state.read_text())
    if result.returncode: raise RuntimeError(f'Runner exit {result.returncode}; retain archives/checkpoints and inspect log')
