# AUTO456 BUS-BRA | independent Kaggle session 1
# Before running: upload patch files to GitHub, enable Internet and GPU (T4 x2).
# Same REPO_COMMIT for both notebooks. Full training may require repeated sessions.
import os,sys,time,subprocess,json
from pathlib import Path
from IPython.display import display,FileLink
SESSION = 1
REPO_URL = "https://github.com/tydeptrai21042004/BT_unet.git"
REPO_COMMIT = ""  # optionally paste the exact patched commit; both sessions must match
SESSION_HOURS = 11.5
GPU_WORKERS = 2
BUSBRA_ARCHIVE = ""  # optional original checksum-verified ZIP under /kaggle/input
IMPORT_RESULTS_ZIP = ""  # optional prior compact result ZIP from SAME session/commit
IMPORT_RECOVERY_ZIP = ""  # optional trusted epoch recovery ZIP from SAME session/commit
SAVE_RECOVERY_ZIP = False  # True exports a separate potentially multi-GB recovery ZIP
START=time.monotonic()
WORK=Path("/kaggle/working")
assert WORK.is_dir(), "Run on Kaggle"
REPO=Path("/kaggle/temp") / f"BT_AUTO456_SOURCE_S{SESSION}"
REPO.parent.mkdir(parents=True,exist_ok=True)
def run(args, **kw):
    print("$", " ".join(map(str,args)),flush=True)
    return subprocess.run([str(v) for v in args],check=True,**kw)
if not REPO.exists():
    run(["git","clone",REPO_URL,REPO],timeout=600)
else:
    assert subprocess.check_output(["git","-C",str(REPO),"remote","get-url","origin"],text=True).strip()==REPO_URL
    assert not subprocess.check_output(["git","-C",str(REPO),"status","--porcelain","--untracked-files=no"],text=True).strip()
if REPO_COMMIT:
    run(["git","-C",REPO,"checkout","--detach",REPO_COMMIT],timeout=120)
COMMIT=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()
print("REPOSITORY COMMIT:",COMMIT,flush=True)
assert (REPO/"BT_UNET_PLAN_AUTO_456.csv").is_file() and (REPO/"scripts/kaggle/launch456.py").is_file(), "Push AUTO456 patch to GitHub first."
run([sys.executable,"-m","pip","install","-q","-r","requirements.txt","-r","requirements/revision.txt","-r","requirements/auto417.txt"],cwd=REPO,timeout=1500)
run([sys.executable,"-m","tests.test_auto456_busbra"],cwd=REPO,timeout=120)
run([sys.executable,"-c","import torch; assert torch.cuda.is_available(), 'Enable GPU'; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"],cwd=REPO,timeout=60)
options=dict(session=SESSION,session_hours=SESSION_HOURS,workers=GPU_WORKERS,repo_commit=COMMIT,archive=BUSBRA_ARCHIVE,import_results=IMPORT_RESULTS_ZIP,import_recovery=IMPORT_RECOVERY_ZIP,save_recovery=SAVE_RECOVERY_ZIP,start=START)
run([sys.executable,"-c","import json,sys; from scripts.kaggle.launch456 import run_session; run_session(**json.loads(sys.argv[1]))",json.dumps(options)],cwd=REPO)
os.chdir(WORK)
for p in sorted(WORK.glob(f"BT_UNET_AUTO456_S{SESSION}_*_*.zip")):
    print(p.name, round(p.stat().st_size/1e6, 3), "MB")
    display(FileLink(p.name))
