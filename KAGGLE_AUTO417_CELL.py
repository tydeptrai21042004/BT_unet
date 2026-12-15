# AUTO411 MRI-only protocol (AUTO417 filenames retained).
# Paste this entire file into one Kaggle cell, or execute it from the patched clone.
import os, sys, time, subprocess, json, shutil, zipfile, hashlib, csv
from pathlib import Path
from datetime import datetime
from IPython.display import display, FileLink

# Edit these or set the corresponding environment variables before executing.
RANGES = os.getenv('BT_AUTO411_RANGES', '412-417')  # other missing IDs: 364-405
SESSION_HOURS = float(os.getenv('BT_AUTO411_HOURS', '11.5'))
MAX_GPU_WORKERS = int(os.getenv('BT_AUTO411_WORKERS', '2'))
PLAN_ONLY = False
PREFLIGHT_ONLY = False
RUN_REVIEWER_ANALYSES = False
SAVE_RECOVERY_ZIPS = True
REPO_COMMIT = os.getenv('BT_AUTO411_COMMIT', '')
AFDSEG_COMMIT = '10354fb72c59717da1e520100f0412cf1b14a6f5'  # verified import layout
TRANSUNET_COMMIT = ''
IMPORT_RESULTS_DIR = ''  # optional; never required for a fresh experiment
EXPORT_RESERVE_HOURS = 20 / 60

START = time.monotonic()
WORK = Path('/kaggle/working')
assert WORK.is_dir(), 'Run on Kaggle'
assert .5 <= SESSION_HOURS <= 12 and MAX_GPU_WORKERS in (1, 2)
URL = 'https://github.com/tydeptrai21042004/BT_unet.git'
REPO = Path(os.getenv('BT_AUTO411_CHECKOUT', str(WORK / 'BT_unet_auto411_checkout')))

def run(args, **kwargs):
    print('$', ' '.join(map(str, args)), flush=True)
    return subprocess.run(list(map(str, args)), check=True, **kwargs)

def git(*args):
    return subprocess.check_output(['git', '-C', str(REPO), *args], text=True).strip()

def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

print('[STEP 1] Clone / validate patched GitHub source', flush=True)
if not REPO.exists():
    run(['git', 'clone', URL, REPO], timeout=600)
elif not os.getenv('BT_AUTO411_CHECKOUT'):
    assert git('remote', 'get-url', 'origin') == URL
    assert not git('status', '--porcelain', '--untracked-files=no'), 'Tracked checkout modified'
    run(['git', '-C', REPO, 'fetch', 'origin'], timeout=600)
    run(['git', '-C', REPO, 'remote', 'set-head', 'origin', '--auto'], timeout=120)
    run(['git', '-C', REPO, 'checkout', '--detach', REPO_COMMIT or 'origin/HEAD'], timeout=120)
if REPO_COMMIT:
    run(['git', '-C', REPO, 'checkout', '--detach', REPO_COMMIT], timeout=120)
COMMIT = git('rev-parse', 'HEAD')
assert not git('status', '--porcelain', '--untracked-files=no'), 'Tracked checkout modified'
assert (REPO / 'tests/test_msd_json_regression.py').is_file(), 'Upload MRI JSON fix patch to GitHub first'
print('[REPO COMMIT]', COMMIT, flush=True)
MANIFEST = REPO / 'BT_UNET_PLAN_AUTO_417.csv'
with MANIFEST.open(newline='') as f:
    plan = list(csv.DictReader(f))
allowed = set(range(364, 406)) | set(range(412, 418))
selected = set()
for part in RANGES.split(','):
    ends = [int(v) for v in part.strip().split('-')]
    assert 1 <= len(ends) <= 2 and ends[0] <= ends[-1], 'Invalid range'
    selected.update(range(ends[0], ends[-1]+1))
assert selected and selected <= allowed, 'Only 364–405 and 412–417 are permitted'
assert [int(r['experiment_number']) for r in plan] == list(range(1,406)) + list(range(412,418))
rows = [r for r in plan if int(r['experiment_number']) in selected]
print('[START EXPERIMENT]', min(selected), '[END EXPERIMENT]', max(selected))
print('[SELECTED RUNS]', len(rows), '[TOTAL EPOCHS]', sum(int(r['epochs']) for r in rows))
for r in rows:
    print(r['experiment_number'], r['dataset'], r['model'], 'seed='+r['seed'], 'epochs='+r['epochs'])
BASE = WORK / ('BT_UNET_AUTO411_' + COMMIT[:12])
BASE.mkdir(exist_ok=True)
identity = {'protocol':'AUTO411_MRI_ONLY','repo_commit':COMMIT,'manifest_sha256':file_hash(MANIFEST)}
lock = BASE / 'source_identity.json'
if lock.exists():
    assert json.loads(lock.read_text()) == identity, 'Workspace identity mismatch'
else:
    lock.write_text(json.dumps(identity, indent=2))
if IMPORT_RESULTS_DIR and not PLAN_ONLY:
    incoming = Path(IMPORT_RESULTS_DIR)
    assert json.loads((incoming/'source_identity.json').read_text()) == identity, 'Imported result identity mismatch'
    for group in ('experiments','upstream','dataset_audits'):
        for f in (incoming/group).rglob('*'):
            if not f.is_file() or '.git' in f.parts or (group=='upstream' and f.suffix!='.json'):
                continue
            dest = BASE/f.relative_to(incoming)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                assert file_hash(f) == file_hash(dest), f'Import conflict {dest}'
            else:
                shutil.copy2(f, dest)

ENV = os.environ.copy()
for key in list(ENV):
    if key.startswith('BT_DATA_') or key in ('BT_KAGGLE_TEST_CPU','BT_KAGGLE_TEST_EPOCHS','BT_AUTO_EXCLUDE_DATASETS','BT_KAGGLE_SKIP_PIP','BT_RECOVERY_SEARCH_ROOT','BT_AUTO_ACQUIRE_CACHE','BT417_HISTORICAL_FINGERPRINTS','BT_SPLITS_DIR'):
        ENV.pop(key, None)
ENV.update(PYTHONUNBUFFERED='1', BT_UNET_COMMIT=COMMIT, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
if not PLAN_ONLY:
    print('[STEP 2] Install dependencies and run MRI / AFD-Seg regression checks', flush=True)
    run([sys.executable,'-m','pip','install','-q','-r','requirements.txt','-r','requirements/revision.txt','-r','requirements/auto417.txt'], cwd=REPO, timeout=1800)
    # Real NIfTI fixture must run on Kaggle, not silently skip for missing nibabel.
    run([sys.executable,'-c','import nibabel'], cwd=REPO, env=ENV, timeout=60)
    run([sys.executable,'-m','pytest','-q','tests/test_msd_json_regression.py','tests/test_afdseg_import_compat.py'], cwd=REPO, env=ENV, timeout=180)
    run([sys.executable,'-c','import torch; assert torch.cuda.is_available(), "Enable Kaggle GPU"; print("GPUs:", torch.cuda.device_count()); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'], cwd=REPO, env=ENV, timeout=60)

print('[STEP 3] Auto-download, train, evaluate', flush=True)
hours = SESSION_HOURS - (time.monotonic()-START)/3600 - EXPORT_RESERVE_HOURS
assert hours >= .25, 'Insufficient remaining time'
cmd = [sys.executable,'-u','scripts/kaggle/multi_t4_runner.py','--unified-411','--ranges',RANGES,'--workdir',str(BASE),'--hours',str(hours),'--workers',str(MAX_GPU_WORKERS),'--afdseg-commit',AFDSEG_COMMIT,'--transunet-commit',TRANSUNET_COMMIT]
if PLAN_ONLY: cmd.append('--plan-only')
if PREFLIGHT_ONLY: cmd.append('--preflight-only')
if RUN_REVIEWER_ANALYSES: cmd.append('--analyses')
result = subprocess.run(cmd,cwd=REPO,env=ENV,check=False)
print('[RUNNER EXIT CODE]', result.returncode, flush=True)

print('[STEP 4] Export results, logs and optional recovery evidence', flush=True)
os.chdir(WORK)
stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
status_path = BASE/'status.json'
status = json.loads(status_path.read_text()) if status_path.exists() and not (PLAN_ONLY or PREFLIGHT_ONLY) else None
pending = set(status['pending_new_ids']) if status else allowed
completed = sorted(selected - pending) if status else []
remaining = sorted(selected - set(completed))
summary = {'github_commit':COMMIT,'ranges':RANGES,'selected_ids':sorted(selected),'selected_completed_ids':completed,'selected_remaining_ids':remaining,'historical_entries':363,'new_completed_in_workspace':status['new_completed'] if status else None,'total_planned_entries':411,'runner_exit_code':result.returncode,'plan_only':PLAN_ONLY,'preflight_only':PREFLIGHT_ONLY}
summary_path = BASE/f'session_{stamp}.json'
summary_path.write_text(json.dumps(summary,indent=2))

def archive(target, files, compression):
    tmp = target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=compression,allowZip64=True) as z:
        for f in sorted(set(files)):
            z.write(f,f.relative_to(BASE))
        z.write(MANIFEST,'manifest/BT_UNET_PLAN_AUTO_417.csv')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None: raise IOError('ZIP verification failed')
    tmp.replace(target)
    print('[ZIP]', target.name, flush=True)
    display(FileLink(target.name))

if not PLAN_ONLY:
    extensions={'.csv','.json','.yaml','.yml','.txt','.log','.tex'}
    files=[p for p in BASE.iterdir() if p.is_file() and p.suffix in extensions]
    for group in ('dataset_audits','dataset_logs','sources','upstream'):
        if group in ('sources','upstream'):
            files.extend((BASE/group).glob('*.json'))
        else:
            files.extend(p for p in (BASE/group).rglob('*') if p.is_file() and p.suffix in extensions)
    for r in rows:
        job=BASE/'experiments'/r['id']
        files.extend(p for p in job.rglob('*') if p.is_file() and p.suffix in extensions)
    archive(WORK/f'BT_UNET_AUTO411_RESULTS_{min(selected)}_{max(selected)}_{stamp}.zip',files,zipfile.ZIP_DEFLATED)
    if SAVE_RECOVERY_ZIPS and not PREFLIGHT_ONLY:
        for r in rows:
            job=BASE/'experiments'/r['id']
            if not job.is_dir(): continue
            files=[p for p in job.rglob('*') if p.is_file() and p.suffix!='.tmp']
            if not files: continue
            size=sum(p.stat().st_size for p in files)
            if shutil.disk_usage(WORK).free < size+512*1024**2 or time.monotonic()-START > SESSION_HOURS*3600-120:
                print('[RECOVERY ZIP SKIPPED: time/disk limit]',r['experiment_number'], 'Save loose experiment directory from Kaggle outputs.')
                continue
            archive(WORK/f'BT_UNET_RECOVERY_{r["experiment_number"]}_{stamp}.zip',files,zipfile.ZIP_STORED)
    for name in ('new_2d_results.csv','new_3d_results.csv','master_2d_results.csv','status.json','blocked.json','errors.json'):
        path=BASE/name
        if path.is_file(): display(FileLink(str(path.relative_to(WORK))))
print('[SESSION SUMMARY]', json.dumps(summary,indent=2), flush=True)
if PLAN_ONLY or PREFLIGHT_ONLY:
    print('[NO TRAINING REQUESTED]')
elif remaining:
    print('[MISSING SELECTED IDS]', ','.join(map(str,remaining)))
else:
    print('[ALL SELECTED EXPERIMENTS COMPLETED]')
if result.returncode:
    print('[WARNING] Runner failed or deferred work. Keep exported results and logs.')

# The notebook wrapper waits for this process; export first, then report truthfully.
if result.returncode:
    raise SystemExit(result.returncode if result.returncode > 0 else 1)
if not (PLAN_ONLY or PREFLIGHT_ONLY) and remaining:
    raise SystemExit(1)
