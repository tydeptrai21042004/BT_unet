import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
METRICS='dice iou precision recall mae loss boundary_f1 hd95_pixels assd_pixels pixel_accuracy specificity balanced_accuracy f2_score surface_dice mcc foreground_area_error brier nll ece foreground_prediction_ece auprc complete_miss_rate empty_prediction_rate undefined_distance_rate'.split()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
ACTIVE_IDS = tuple(range(1,406)) + tuple(range(412,418))
NEW_IDS = frozenset(ACTIVE_IDS[363:])
DEFAULT_RANGES = "364-405,412-417"

def plan():
    old=ROOT/'BT_UNET_PLAN_AUTO_402.csv'; frozen=ROOT/'configs/auto417/historical363.csv'; lock=json.loads((ROOT/'configs/auto417/historical_lock.json').read_text())
    if sha(old)!=lock['legacy_manifest_sha256'] or sha(frozen)!=lock['historical_csv_sha256']: raise ValueError('Historical data or manifest changed')
    rows=read(ROOT/'BT_UNET_PLAN_AUTO_417.csv'); legacy=read(old)
    if len(rows)!=411 or rows[:363]!=legacy[:363] or len({r['id'] for r in rows})!=411 or [int(r['experiment_number']) for r in rows]!=list(ACTIVE_IDS) or any(r['dataset'] in {'ph2','msd_liver','msd_spleen'} for r in rows) or any(r['dataset']!='msd_prostate' for r in rows[-6:]):raise ValueError('Invalid manifest')
    return rows
def select(spec):
    nums=set()
    for part in spec.split(','):
        ends=list(map(int,part.strip().split('-')))
        if len(ends)>2 or ends[0]>ends[-1] or ends[0]<364 or ends[-1]>417: raise ValueError('Only new MRI-only IDs 364–405 and 412–417 may run')
        nums.update(range(ends[0],ends[-1]+1))
    if not nums or not nums.issubset(NEW_IDS):
        raise ValueError('Removed CT IDs 406–411 are not eligible; use 364-405,412-417')
    return [r for r in plan() if int(r['experiment_number']) in nums]
