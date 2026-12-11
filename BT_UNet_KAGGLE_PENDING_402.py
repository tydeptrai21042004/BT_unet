# Paste the entire file into one Kaggle cell. Internet ON; GPU T4 x2 recommended.
import os, sys, time, subprocess, json
from pathlib import Path
from IPython.display import display, FileLink
REPO_URL='https://github.com/tydeptrai21042004/BT_unet.git'
EXPERIMENT_RANGES='280-300,322-345,364-402'  # replace with next_ranges after each independent session
MAX_GPU_WORKERS=2
SESSION_HOURS=11.5
PLAN_ONLY=False
CHECK_DATASETS_ONLY=False
PARTIAL_TRAINING=False  # True only if you will save and transfer recovery .pt files
PINNED_COMMIT=''
started=time.monotonic()
work=Path('/kaggle/working'); assert work.is_dir(), 'Run on Kaggle'
base=work/'BT_UNET_PENDING402'; base.mkdir(exist_ok=True)
repo=work/'BT_unet_auto402_checkout'
if not repo.exists(): subprocess.run(['git','clone',REPO_URL,str(repo)],check=True)
else:
    remote=subprocess.check_output(['git','-C',str(repo),'remote','get-url','origin'],text=True).strip()
    assert remote.rstrip('/')==REPO_URL.rstrip('/'), 'Unexpected checkout remote'
    subprocess.run(['git','-C',str(repo),'fetch','origin'],check=True)
    if not PINNED_COMMIT: subprocess.run(['git','-C',str(repo),'merge','--ff-only','origin/HEAD'],check=True)
if PINNED_COMMIT: subprocess.run(['git','-C',str(repo),'checkout','--detach',PINNED_COMMIT],check=True)
commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert (repo/'scripts/kaggle/pending402.py').is_file(), 'Upload the pending-402 patch to GitHub first'
env=os.environ.copy(); env.update(BT_UNET_COMMIT=commit,BT_T4_MONOTONIC_START=str(started),PYTHONUNBUFFERED='1')
print('[COMMIT]',commit)
if CHECK_DATASETS_ONLY:
    subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt','-r','requirements/revision.txt'],cwd=repo,check=True)
    result=subprocess.run([sys.executable,'scripts/kaggle/verify_problem_datasets.py','--datasets','isbi2012','ph2','--cache',str(base/'preflight_cache'),'--report',str(base/'preflight.json'),'--full-loader-scan'],cwd=repo,env=env)
else:
    cmd=[sys.executable,'-u','scripts/kaggle/pending402.py','--workdir',str(base),'--ranges',EXPERIMENT_RANGES,'--workers',str(MAX_GPU_WORKERS),'--max-hours',str(SESSION_HOURS)]
    if PLAN_ONLY: cmd+=['--plan-only']
    if PARTIAL_TRAINING: cmd+=['--partial-training']
    result=subprocess.run(cmd,cwd=repo,env=env)
os.chdir(work)
for pattern in ('BT_UNET_NEW_*','BT_UNET_REMAINING_EXPERIMENTS.json','preflight.json','attempts/**/BT_UNET_SESSION_AUTO_*.zip','attempts/**/BT_UNET_RECOVERY/*.pt','attempts/**/worker.log'):
    for p in sorted(base.glob(pattern)):
        if p.is_file(): display(FileLink(str(p.relative_to(work))))
state=base/'BT_UNET_REMAINING_EXPERIMENTS.json'
if state.exists(): print('[STATE]',state.read_text())
if result.returncode: raise RuntimeError(f'One or more jobs blocked/failed (exit {result.returncode}); save outputs and inspect worker.log')
