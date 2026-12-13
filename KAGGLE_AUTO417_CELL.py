# AUTO417 -- copy this entire file into one Kaggle cell after uploading the patch.
# Historical IDs 1-363 are NEVER submitted for training.
import os,sys,time,subprocess,json,shutil,zipfile,hashlib
from pathlib import Path
from IPython.display import display,FileLink

RANGES = '382,403'  # One full run of each new baseline on ETIS
SESSION_HOURS = 11.5
MAX_GPU_WORKERS = 2
PLAN_ONLY = False
PREFLIGHT_ONLY = False
RUN_REVIEWER_ANALYSES = False  # new baselines; checkpoint evidence for old runs is not recreated
REPO_COMMIT = ''  # pin your patched BT_unet commit here on subsequent sessions
AFDSEG_COMMIT = ''  # first use locks the fetched full SHA; copy it here or restore upstream/*.json next time
TRANSUNET_COMMIT = ''
IMPORT_RESULTS_DIR = ''  # optionally attach a previous AUTO417 export directory (NOT legacy AUTO402)
MSD_LIVER_SOURCE = ''   # optionally attach extracted Task03_Liver folder with dataset.json
MSD_PROSTATE_SOURCE = ''
HISTORICAL_FINGERPRINTS = ''  # optional JSON matching earlier content & split hash records

START=time.monotonic();WORK=Path('/kaggle/working');assert WORK.is_dir(),'Run on Kaggle'
REPO=WORK/'BT_unet_auto417_checkout';BASE=WORK/'BT_UNET_AUTO417';BASE.mkdir(exist_ok=True)
URL='https://github.com/tydeptrai21042004/BT_unet.git'
def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args],text=True).strip()
if not REPO.exists():subprocess.run(['git','clone',URL,str(REPO)],check=True)
else:
    assert git('remote','get-url','origin')==URL
    assert not git('status','--porcelain','--untracked-files=no'),'Tracked files modified; preserve your work and use a clean checkout.'
    subprocess.run(['git','-C',str(REPO),'fetch','origin'],check=True)
subprocess.run(['git','-C',str(REPO),'remote','set-head','origin','--auto'],check=True)
subprocess.run(['git','-C',str(REPO),'checkout','--detach',REPO_COMMIT or 'origin/HEAD'],check=True)
assert (REPO/'scripts/kaggle/pending417.py').is_file(),'Upload the AUTO417 patch to GitHub first.'
COMMIT=git('rev-parse','HEAD');print('[REPO COMMIT]',COMMIT)
identity={'repo_commit':COMMIT,'manifest_sha256':hashlib.sha256((REPO/'BT_UNET_PLAN_AUTO_417.csv').read_bytes()).hexdigest()}
if not PLAN_ONLY:
    if IMPORT_RESULTS_DIR:
        incoming=Path(IMPORT_RESULTS_DIR)
        assert json.loads((incoming/'source_identity.json').read_text())==identity,'Imported result identity mismatch'
        # No overwrites: verify byte equality if a file already exists.
        for group in ('experiments','upstream','dataset_audits'):
            for f in (incoming/group).rglob('*'):
                if not f.is_file() or '.git' in f.parts or (group=='upstream' and f.suffix!='.json'):continue
                dest=BASE/f.relative_to(incoming);dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():assert file_hash(f)==file_hash(dest),f'Import conflict {dest}'
                else:shutil.copy2(f,dest)
    lock=BASE/'source_identity.json'
    if lock.exists():assert json.loads(lock.read_text())==identity,'Use the original patched repository commit to resume'
    else:lock.write_text(json.dumps(identity,indent=2))
    subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt','-r','requirements/revision.txt','-r','requirements/auto417.txt'],cwd=REPO,check=True,timeout=1800)
ENV=os.environ.copy()
for key in ('BT_KAGGLE_TEST_CPU','BT_KAGGLE_TEST_EPOCHS','BT_AUTO_EXCLUDE_DATASETS','BT_KAGGLE_SKIP_PIP'):ENV.pop(key,None)
for k,v in [('BT_DATA_MSD_LIVER_SOURCE',MSD_LIVER_SOURCE),('BT_DATA_MSD_PROSTATE_SOURCE',MSD_PROSTATE_SOURCE),('BT417_HISTORICAL_FINGERPRINTS',HISTORICAL_FINGERPRINTS)]:
    if v:ENV[k]=v
hours=SESSION_HOURS-(time.monotonic()-START)/3600
assert hours>=.25,'Insufficient time after initialization'
cmd=[sys.executable,'-u','scripts/kaggle/multi_t4_runner.py','--unified-417','--ranges',RANGES,'--workdir',str(BASE),'--hours',str(hours),'--workers',str(MAX_GPU_WORKERS),'--afdseg-commit',AFDSEG_COMMIT,'--transunet-commit',TRANSUNET_COMMIT]
if PLAN_ONLY:cmd+=['--plan-only']
if PREFLIGHT_ONLY:cmd+=['--preflight-only']
if RUN_REVIEWER_ANALYSES:cmd+=['--analyses']
result=subprocess.run(cmd,cwd=REPO,env=ENV,check=False)
if not PLAN_ONLY:
    os.chdir(WORK)
    # Small metadata bundle. Large checkpoints are exported per experiment to avoid a second full copy of every run.
    metadata=[p for p in BASE.glob('*.json')]+list(BASE.glob('*.csv'))+list((BASE/'upstream').glob('*.json'))+list((BASE/'dataset_audits').glob('*.json'))
    archive=WORK/'BT_UNET_AUTO417_METADATA.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in metadata:z.write(p,p.relative_to(BASE))
    display(FileLink(archive.name))
    for job in sorted((BASE/'experiments').glob('*')):
        # Include checkpoints, logs, prediction files and recovery, even if interrupted.
        if not job.is_dir():continue
        files=[p for p in job.rglob('*') if p.is_file() and p.suffix!='.tmp'];needed=sum(p.stat().st_size for p in files)
        if shutil.disk_usage(WORK).free<needed+512*1024**2:
            print('[ARCHIVE DISK LIMIT]',job,'save individual files below')
            for p in files:
                if p.suffix in ('.pt','.csv','.json','.yaml','.log'):display(FileLink(str(p.relative_to(WORK))))
            continue
        target=WORK/(job.name+'.zip');tmp=target.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for p in files:z.write(p,p.relative_to(BASE))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:raise IOError('Archive verification failed')
        tmp.replace(target);display(FileLink(target.name))
    for name in ('new_2d_results.csv','new_3d_results.csv','master_2d_results.csv','status.json','blocked.json','errors.json'):
        path=BASE/name
        if path.is_file():display(FileLink(str(path.relative_to(WORK))))
    print('Save metadata and each experiment archive across independent Kaggle sessions. Extract archives into one directory before import.')
print('[EXIT]',result.returncode)
if result.returncode:raise RuntimeError('Some selected runs or analyses failed/deferred. See saved logs and status; do not discard completed results.')
