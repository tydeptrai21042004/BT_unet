#!/usr/bin/env python3
"""Run the outstanding AUTO-402 entries only, using isolated existing runners.
Historical manuscript results are intentionally not imported or rewritten.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, queue, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.kaggle.results_export import MAIN, EXTRA, COLUMNS, _write_csv

PENDING = frozenset([*range(280,301), *range(322,346), *range(364,403)])
DEFAULT_RANGES = '280-300,322-345,364-402'
PLAN = ROOT/'BT_UNET_PLAN_AUTO_402.csv'
RUNNER = ROOT/'scripts/kaggle/multi_t4_runner.py'


def parse_ranges(text):
    selected = set()
    for token in text.split(','):
        fields = token.strip().split('-')
        if len(fields) not in (1,2): raise ValueError(f'Invalid range: {token}')
        first, last = int(fields[0]), int(fields[-1])
        if last < first: raise ValueError(f'Reversed range: {token}')
        if first < 1 or last > 402: raise ValueError(f'Out-of-bounds range: {token}')
        ns = set(range(first,last+1))
        if ns & selected: raise ValueError(f'Overlapping range: {token}')
        if not ns <= PENDING: raise ValueError(f'Range touches frozen manuscript results: {token}')
        selected.update(ns)
    if not selected: raise ValueError('No pending experiments selected')
    return selected


def blocks(numbers, plan):
    """Consecutive runs with same dataset; no renumbering and no gap filling."""
    result = []
    for n in sorted(numbers):
        if result and result[-1][1] == n-1 and plan[n-1]['dataset'] == plan[n-2]['dataset']:
            result[-1] = (result[-1][0], n)
        else: result.append((n,n))
    return result


def read_plan():
    with PLAN.open(newline='',encoding='utf-8') as f: plan = list(csv.DictReader(f))
    if len(plan)!=402 or len({r['id'] for r in plan})!=402 or [int(r['experiment_number']) for r in plan]!=list(range(1,403)):
        raise ValueError('Unexpected AUTO-402 plan')
    return plan


def validate_row(row, provenance, plan):
    n = int(row['experiment_number'])
    if n not in PENDING: raise ValueError(f'Unexpected historical row {n}')
    expected = plan[n-1]
    for k in ('dataset','model','variant','seed','epochs'):
        if str(row.get(k,'')) != str(expected[k]): raise ValueError(f'Row {n}: {k} mismatch')
    if row['experiment_id']!=expected['id'] or row['status']!='complete' or any(not math.isfinite(float(row[k])) for k in MAIN):
        raise ValueError(f'Incomplete or invalid row {n}')
    if (provenance.get('experiment',{}).get('id') != expected['id'] or
        provenance.get('test_split')!='test' or not provenance.get('checkpoint_sha256') or not provenance.get('test_sample_count')):
        raise ValueError(f'Incomplete provenance for row {n}')
    return n


def collect(base, plan):
    """Only local atomic compact exports, not console logs or pending CSVs."""
    results, evidence = {}, {}
    fingerprints = {}
    for path in sorted((base/'attempts').glob('*/BT_UNET_MULTI_AUTO_H2_402_from_*/compact_results/[0-9][0-9][0-9][0-9]/paper_row.json')):
        row = json.loads(path.read_text())
        prov = json.loads((path.parent/'provenance.json').read_text())
        n = validate_row(row,prov,plan)
        summary = json.loads((path.parent/'evaluations'/row['dataset']/'summary.json').read_text())
        if summary.get('checkpoint_sha256')!=prov['checkpoint_sha256'] or summary.get('split')!='test' or summary.get('corruption')!='clean':
            raise ValueError(f'Evaluation provenance mismatch in {path}')
        if n in results:
            if row!=results[n] or prov['checkpoint_sha256']!=evidence[n]['provenance']['checkpoint_sha256']:
                raise ValueError(f'Conflicting completed experiment {n}; preserve both attempts for review')
            continue
        metadata=prov.get('training_run',{})
        ds=row['dataset']
        for key in ('dataset_content_sha256','split_membership_sha256'):
            value=metadata.get(key,{}).get(ds)
            if value is None: continue
            old=fingerprints.setdefault((ds,key),value)
            if old!=value: raise ValueError(f'New runs disagree on {ds} {key}; do not merge')
        results[n]=row; evidence[n]={'path':str(path.relative_to(base)), 'provenance':prov}
    return results,evidence


def write_outputs(base, plan, selected, attempts):
    rows,evidence=collect(base,plan)
    output=[rows[n] for n in sorted(rows)]
    _write_csv(base/'BT_UNET_NEW_RESULTS.csv',output,COLUMNS)
    (base/'BT_UNET_NEW_RESULTS.json').write_text(json.dumps(output,indent=2)+'\n')
    (base/'BT_UNET_NEW_PAPER_VALUES.tex').write_text(''.join(
        '% Experiment '+str(r['experiment_number'])+' '+r['experiment_id']+'\n% '+
        ' & '.join(str(r[k]) for k in MAIN+EXTRA)+'\n' for r in output))
    state={'frozen_manuscript_count':318,'new_completed_numbers':sorted(rows),
           'selected_pending':sorted(selected-set(rows)), 'remaining_pending':sorted(PENDING-set(rows)),
           'next_ranges':blocks(selected-set(rows),plan), 'recorded_count':318+len(rows),
           'count_scope':'318 manuscript entries plus locally verified new runs; other notebooks are not counted',
           'historical_compatibility':'provisional: historical dataset/split fingerprints not supplied',
           'attempts':attempts}
    (base/'BT_UNET_REMAINING_EXPERIMENTS.json').write_text(json.dumps(state,indent=2)+'\n')
    (base/'BT_UNET_NEW_PROVENANCE.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('[PRESERVED]',318,'[NEW COMPLETE]',len(rows),'[REMAINING]',len(PENDING-set(rows)),flush=True)
    print('[NEXT RANGES]',state['next_ranges'],flush=True)
    return state


def worker_command(first,last,hours,partial=False):
    cmd=[sys.executable,'-u',str(RUNNER),'--scope','AUTO','--unified-402','--one-based',
         '--start-index',str(first),'--end-experiment',str(last),'--max-hours',str(hours),'--bundle-session']
    if partial: cmd += ['--allow-partial-training']
    return cmd


def run(a):
    selected=parse_ranges(a.ranges); plan=read_plan(); base=a.workdir.resolve(); base.mkdir(parents=True,exist_ok=True)
    start=float(os.environ.get('BT_T4_MONOTONIC_START',time.monotonic()))
    if not .25<=a.max_hours<=12 or a.workers not in (1,2): raise ValueError('Invalid budget/workers')
    # Verify generated plan against the shipped immutable plan, before downloads/training.
    env=os.environ.copy(); env.pop('BT_KAGGLE_TEST_EPOCHS',None); env.pop('BT_AUTO_EXCLUDE_DATASETS',None)
    env.update(BT_KAGGLE_WORKDIR=str(base/'plan_check'), BT_T4_MONOTONIC_START=str(start), PYTHONUNBUFFERED='1')
    subprocess.run(worker_command(1,402,a.max_hours)+['--plan-only'],cwd=ROOT,env=env,check=True,stdout=subprocess.DEVNULL)
    generated=base/'plan_check'/'BT_UNET_PLAN_AUTO.csv'
    if generated.read_bytes()!=PLAN.read_bytes(): raise ValueError('Generated AUTO-402 plan changed')
    previous,_=collect(base,plan)
    tasks=blocks(selected-set(previous),plan)
    print('[FROZEN] 318 historical manuscript entries; no historical training selected',flush=True)
    print('[PLAN SHA256]',hashlib.sha256(PLAN.read_bytes()).hexdigest(),'[TASKS]',tasks,flush=True)
    if a.plan_only: return 0
    if not tasks:
        write_outputs(base,plan,selected,[])
        return 0
    if not os.environ.get('BT_KAGGLE_SKIP_PIP'):
        subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt','-r','requirements/revision.txt'],cwd=ROOT,check=True,timeout=1400)
    import torch
    gpu_count=torch.cuda.device_count()
    if gpu_count<1: raise RuntimeError('Enable a Kaggle GPU accelerator')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    devices=visible.split(',') if visible else [str(i) for i in range(gpu_count)]
    workers=min(a.workers,gpu_count,len(tasks))
    print('[GPU WORKERS]',workers,flush=True)
    todo=queue.Queue()
    for task in tasks: todo.put(task)
    run_id=str(time.time_ns())
    def worker(slot):
        reports=[]
        while start+a.max_hours*3600-time.monotonic()>50*60:
            try: first,last=todo.get_nowait()
            except queue.Empty: break
            attempt=base/'attempts'/f'{run_id}_{first:04d}_{last:04d}_gpu{slot}'
            attempt.mkdir(parents=True,exist_ok=False)
            child_env=env.copy()
            child_env.update(CUDA_VISIBLE_DEVICES=devices[slot], BT_KAGGLE_WORKDIR=str(attempt),
                             BT_KAGGLE_SKIP_PIP='1', BT_RECOVERY_SEARCH_ROOT=str(base/'attempts'))
            # Never let two workers share mutable acquisition, split, result or recovery files.
            child_env.pop('BT_AUTO_ACQUIRE_CACHE',None)
            log=attempt/'worker.log'
            print('[START]',first,last,'GPU',slot,'log:',log,flush=True)
            with log.open('w') as handle:
                ret=subprocess.run(worker_command(first,last,a.max_hours,a.partial_training),cwd=ROOT,env=child_env,stdout=handle,stderr=subprocess.STDOUT).returncode
            state_path=attempt/'BT_UNET_NEXT_AUTO.json'
            state=json.loads(state_path.read_text()) if state_path.exists() else {}
            reports.append({'first':first,'last':last,'gpu':slot,'exit_code':ret,'log':str(log.relative_to(base)),'state':state})
            print('[END]',first,last,'GPU',slot,'exit',ret,'completed',state.get('successful_count_this_session',0),flush=True)
            todo.task_done()
        return reports
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,i) for i in range(workers)]
        reports=[r for f in futures for r in f.result()]
    state=write_outputs(base,plan,selected,reports)
    # The independent worker bundles retain standard archive/provenance format.
    # Never pass incomplete results off as a successful completed queue.
    return 1 if any(r['exit_code'] for r in reports) else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir',type=Path,required=True)
    p.add_argument('--ranges',default=DEFAULT_RANGES)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-hours',type=float,default=11.5)
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--partial-training',action='store_true')
    return run(p.parse_args())

if __name__=='__main__': raise SystemExit(main())
