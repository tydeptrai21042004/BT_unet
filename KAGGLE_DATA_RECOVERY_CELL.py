# Copy this entire file into ONE Kaggle notebook cell after pushing the patch.
# Internet ON; GPU optional when VERIFY_ONLY=True, required for training.
import os, sys, subprocess, time, csv, json, tempfile, shutil
from pathlib import Path

REPO_URL = 'https://github.com/tydeptrai21042004/BT_unet.git'
PINNED_COMMIT = ''  # Set to NEW GitHub commit after uploading this patch, not b419cf7.
FIRST_EXPERIMENT = 94
LAST_EXPERIMENT = 105
VERIFY_ONLY = True  # Change to False to verify then run the selected range.
VERIFY_DATASETS = ['kvasir_seg','hyper_kvasir_seg','isbi2012','kvasir_instrument','bus_uclm','cvc_clinicdb','cvc_colondb','etis','isic2018']  # Used in verify-only mode.
EXCLUDE_DATASETS = []  # Explicit fallback only: ['bus_uclm'] and/or ['isic2018'].
SESSION_HOURS = 11.5
EXPECTED_PLAN_SHA = 'd32234989e36cffaa22a88eb40c9b511657f87dc709cf81169a82aecb192b4c5'

STARTED = time.monotonic()
WORK = Path('/kaggle/working')
assert WORK.is_dir(), 'Run in Kaggle.'
assert 1 <= FIRST_EXPERIMENT <= LAST_EXPERIMENT <= 324
assert set(EXCLUDE_DATASETS) <= {'bus_uclm','isic2018'}
# Temporary storage is not exported as Kaggle notebook output. It is lost when
# the runtime restarts. A previous verified cache is reused in this runtime.
CACHE = Path('/tmp/BT_UNET_VALIDATED_DATASETS_V2')
CACHE.mkdir(parents=True, exist_ok=True)
REPO = Path(tempfile.mkdtemp(prefix='bt_unet_repaired_'))/'repo'
subprocess.run(['git','clone',REPO_URL,str(REPO)],check=True)
if PINNED_COMMIT:
    subprocess.run(['git','-C',str(REPO),'checkout','--detach',PINNED_COMMIT],check=True)
COMMIT = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
assert (REPO/'scripts/kaggle/verify_problem_datasets.py').is_file(), 'Upload the repair ZIP contents to GitHub first.'
print('[COMMIT]',COMMIT,flush=True)
subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt','-r','requirements/revision.txt'],cwd=REPO,check=True)
os.environ['BT_KAGGLE_WORKDIR']=str(WORK)
os.environ['BT_AUTO_ACQUIRE_CACHE']=str(CACHE)
os.environ.setdefault('BT_AUTO_DATASET_TLS_FALLBACK','0')
os.environ['BT_UNET_COMMIT']=COMMIT
os.environ['BT_AUTO_EXCLUDE_DATASETS']=','.join(EXCLUDE_DATASETS)
os.environ['BT_T4_MONOTONIC_START']=str(STARTED)
os.environ.pop('BT_KAGGLE_TEST_EPOCHS',None)
os.environ.pop('BT_ALLOW_ISIC_MEDSEGDB',None)
RUNNER=[sys.executable,'-u',str(REPO/'scripts/kaggle/multi_t4_runner.py'),'--scope','AUTO','--rerun-proposal','--one-based']
plan=subprocess.run(RUNNER+['--start-index','1','--plan-only'],cwd=REPO,check=True,capture_output=True,text=True)
assert EXPECTED_PLAN_SHA in plan.stdout and 'PLAN ONLY AUTO jobs 324' in plan.stdout, 'Experiment protocol changed.'
with (WORK/'BT_UNET_PLAN_AUTO.csv').open(newline='') as f: rows=list(csv.DictReader(f))
assert len(rows)==324 and len({r['id'] for r in rows})==324
requested=set(VERIFY_DATASETS) if VERIFY_ONLY else {r['dataset'] for r in rows[FIRST_EXPERIMENT-1:LAST_EXPERIMENT]}
selected=requested-set(EXCLUDE_DATASETS)
print('[VALIDATE]',sorted(selected),'[EXPLICIT EXCLUSIONS]',EXCLUDE_DATASETS,flush=True)
print('[FREE DISK GiB]',round(shutil.disk_usage(CACHE).free/1024**3,1),flush=True)
if selected:
    report=WORK/'BT_UNET_DATA_DOWNLOAD_VALIDATION.json'
    cmd=[sys.executable,'-u',str(REPO/'scripts/kaggle/verify_problem_datasets.py'), '--datasets',*sorted(selected),'--cache',str(CACHE),'--report',str(report)]
    subprocess.run(cmd,cwd=REPO,check=True)
    print(report.read_text(),flush=True)
if not VERIFY_ONLY:
    import torch
    assert torch.cuda.is_available(),'Enable GPU before training.'
    cmd=RUNNER+['--start-index',str(FIRST_EXPERIMENT),'--end-experiment',str(LAST_EXPERIMENT),'--max-hours',str(SESSION_HOURS),'--bundle-session']
    if Path('/kaggle/input').is_dir():cmd+=['--reuse-dir','/kaggle/input']
    subprocess.run(cmd,cwd=REPO,check=True)
    print('[SESSION ZIP FILES]',*[str(p) for p in sorted(WORK.glob('BT_UNET_SESSION_AUTO_*.zip'))],sep='\n')
else:
    print('[VALIDATION ONLY] No training launched.',flush=True)
