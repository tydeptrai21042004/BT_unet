# Paste the entire file into a Kaggle Python cell. Internet ON; GPU T4 x2.
# Push the patch to GitHub first. First run preflights the chosen dataset(s).
import os, sys, time, json, subprocess, hashlib, shutil
from pathlib import Path
from IPython.display import display, FileLink

FIRST_EXPERIMENT, LAST_EXPERIMENT = 94, 105
SESSION_HOURS = 11.5
PREFLIGHT_BOTH = False       # True to download/test both zero-result datasets
RUN_TRAINING = False         # True after verifying preflight and BUS overlays
ALLOW_BUS_FRAME_RESIZE = True # Explicit exploratory assumption; inspect overlays
APPROVE_BUS_GEOMETRY = False  # Set True only after reviewing all nonempty mismatches
GPU_SMOKE = True              # U-Net + Hermitian DAPR one optimizer step, no paper results
REPO_URL = 'https://github.com/tydeptrai21042004/BT_unet.git'
WORK = Path('/kaggle/working')
TEMP = Path('/kaggle/temp') if Path('/kaggle/temp').is_dir() else Path('/tmp')
CACHE = TEMP/'BT_UNET_ZERO_DATA_CACHE'
REPO = WORK/'BT_unet_zero_result_checkout'
REPORT = WORK/'BT_UNET_ZERO_DATA_PREFLIGHT.json'
assert WORK.is_dir(), 'Run on Kaggle'
assert 0.25 <= SESSION_HOURS <= 12
ranges = [(94,105,'bus_uclm'),(280,282,'bus_uclm'),(247,273,'isic2018'),(319,324,'isic2018'),(176,192,'cvc_clinicdb'),(193,219,'cvc_colondb')]
selected = next((n for lo,hi,n in ranges if lo <= FIRST_EXPERIMENT <= LAST_EXPERIMENT <= hi), None)
assert selected, 'Select one contiguous missing interval from ranges.'
# Preserve notebook wall-clock accounting across review/reruns within this kernel.
if '_BT_ZERO_STARTED' not in globals(): _BT_ZERO_STARTED = time.monotonic()
if not REPO.exists():
    subprocess.run(['git','clone',REPO_URL,str(REPO)],check=True)
else:
    assert subprocess.check_output(['git','-C',str(REPO),'remote','get-url','origin'],text=True).strip()==REPO_URL
    subprocess.run(['git','-C',str(REPO),'pull','--ff-only'],check=True)
commit = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
runner = REPO/'scripts/kaggle/multi_t4_runner.py'
assert '--allow-dataset-skips' in runner.read_text(), 'Push the patch first.'
assert '--all-models' in (REPO/'scripts/kaggle/verify_problem_datasets.py').read_text(), 'Push the new verifier first.'
print('[COMMIT]',commit,'[CACHE]',CACHE,'[FREE GiB]',round(shutil.disk_usage(TEMP).free/2**30,2))
for key in ('BT_AUTO_EXCLUDE_DATASETS','BT_KAGGLE_TEST_EPOCHS','BT_ALLOW_ISIC_MEDSEGDB','BT_KAGGLE_TEST_CPU'):
    os.environ.pop(key,None)
for name in ('bus_uclm','isic2018','cvc_clinicdb','cvc_colondb'):
    for suffix in ('SOURCE','ZIP'):
        os.environ.pop('BT_DATA_'+name.upper()+'_'+suffix,None)
os.environ.update(BT_BUS_ALLOW_FRAME_RESIZE='1' if ALLOW_BUS_FRAME_RESIZE else '0',
                  BT_T4_MONOTONIC_START=str(_BT_ZERO_STARTED), BT_KAGGLE_WORKDIR=str(WORK),
                  BT_AUTO_ACQUIRE_CACHE=str(CACHE), BT_UNET_COMMIT=commit, PYTHONUNBUFFERED='1')
subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt','-r','requirements/revision.txt'],cwd=REPO,check=True,timeout=1400)
base=[sys.executable,'-u',str(runner),'--scope','AUTO','--rerun-proposal','--one-based']
subprocess.run(base+['--start-index','1','--plan-only'],cwd=REPO,check=True,timeout=120)
assert (WORK/'BT_UNET_PLAN_AUTO.csv').read_bytes()==(REPO/'BT_UNET_PLAN_AUTO_324.csv').read_bytes()
import torch
if GPU_SMOKE or RUN_TRAINING: assert torch.cuda.is_available(),'Enable GPU in Kaggle settings.'
names=list(dict.fromkeys(([selected,'bus_uclm','isic2018'] if PREFLIGHT_BOTH else [selected])))
cmd=[sys.executable,'-u','scripts/kaggle/verify_problem_datasets.py','--datasets',*names,'--cache',str(CACHE),'--report',str(REPORT),'--image-size','352','--full-loader-scan']
if GPU_SMOKE: cmd+=['--smoke-device','cuda','--all-models','--smoke-batch-size','6']
# Ensure preflight cannot consume the entire notebook budget.
remaining=int(SESSION_HOURS*3600-(time.monotonic()-_BT_ZERO_STARTED)-1200)
if remaining<=0: raise RuntimeError('No remaining safe session budget.')
result=subprocess.run(cmd,cwd=REPO,check=False,timeout=remaining)
os.chdir(WORK)
if REPORT.exists(): display(FileLink(REPORT.name))
if result.returncode: raise RuntimeError('Dataset preflight failed; review JSON and logs. No training started.')
reports=json.loads(REPORT.read_text())
for name in names:
    r=reports[name]; assert r['status']=='PASS' and sum(r['loaders']['samples_checked'].values())==r['pairs']
    print('[FULL LOADER PASS]',name,r['pairs'],r['splits'],r['loaders']['smoke'])
# Produce exact training-resolution overlays for every nonempty BUS mismatch.
if 'bus_uclm' in reports:
    from PIL import Image
    rec=reports['bus_uclm']['receipt']; root=Path(rec['path'])
    audit=WORK/'BT_UNET_BUS_GEOMETRY_OVERLAYS'; audit.mkdir(exist_ok=True)
    mismatches=[m for m in rec.get('bus_dimension_audit',[]) if not m['empty_mask']]
    for m in mismatches:
        sid=m['sample_id']; ip=next((root/'images').glob(sid+'.*'))
        with Image.open(ip) as im: image=im.convert('RGB').resize((352,352),Image.Resampling.BILINEAR)
        with Image.open(root/'masks'/f'{sid}.png') as mm: mask=mm.convert('L').resize((352,352),Image.Resampling.NEAREST)
        overlay=Image.composite(Image.blend(image,Image.new('RGB',image.size,(255,70,40)),.4),image,mask)
        panel=Image.new('RGB',(704,352)); panel.paste(image,(0,0)); panel.paste(overlay,(352,0)); panel.save(audit/f'{sid}.png')
        print('[GEOMETRY REVIEW]',m); display(panel)
    if RUN_TRAINING and selected=='bus_uclm' and mismatches and not APPROVE_BUS_GEOMETRY:
        raise RuntimeError('Review BUS overlays and explicitly approve the geometry before training.')
if RUN_TRAINING:
    os.environ['BT_KAGGLE_SKIP_PIP']='1'
    cmd=base+['--start-index',str(FIRST_EXPERIMENT),'--end-experiment',str(LAST_EXPERIMENT),'--max-hours',str(SESSION_HOURS),'--bundle-session']
    # Never silently skip an acquisition failure.
    status=subprocess.run(cmd,cwd=REPO,check=False)
    for path in sorted(WORK.glob('BT_UNET_SESSION_AUTO_H2_*.zip')): display(FileLink(path.name))
    state=WORK/'BT_UNET_NEXT_AUTO.json'
    if state.exists(): print(json.loads(state.read_text())); display(FileLink(state.name))
    if status.returncode: raise RuntimeError(f'Runner exit {status.returncode}; preserve logs and resume the first unfinished experiment.')
else:
    print('Preflight complete. Enable RUN_TRAINING after reviewing the report and any BUS mismatches.')
