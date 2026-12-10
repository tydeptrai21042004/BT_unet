"""Regression coverage for the baseline-only append-only 441-entry benchmark."""
import csv, importlib.util, sys
from collections import Counter
from pathlib import Path
from scripts.kaggle.extension441 import BASELINES, BUDGETS, main_run
from scripts.kaggle.reuse_completed import compatible_plan, import_rows
from test_extension324 import get_runner, write_archive
ROOT=Path(__file__).resolve().parents[1]

def load_runner(tmp,monkeypatch):
    monkeypatch.setenv('BT_KAGGLE_WORKDIR',str(tmp))
    monkeypatch.setattr(sys,'argv',['multi_t4_runner.py','--scope','AUTO','--unified-441','--plan-only'])
    spec=importlib.util.spec_from_file_location('runner441',ROOT/'scripts/kaggle/multi_t4_runner.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    return runner

def test_full_queue_and_configs(tmp_path,monkeypatch):
    old=get_runner(tmp_path,monkeypatch,True)
    runner=load_runner(tmp_path,monkeypatch)
    assert runner.QUEUE[:324]==old.QUEUE
    assert len(runner.QUEUE)==441
    assert Counter(j['dataset'] for j in runner.QUEUE if main_run(j))=={d:39 for d in BUDGETS}
    assert Counter(j['group'] for j in runner.QUEUE[324:])=={'unified_baselines':117}
    for j in runner.QUEUE[324:]:
        runner._activate(j)
        train,ckpt,ev,cfg,path=runner.make_job()
        assert cfg['train']['epochs']==cfg['train']['t_max']==j['epochs']
        assert cfg['train']['seed']==j['seed']
        assert cfg['data']['dataset']==j['dataset']
        assert cfg['data']['image_size']==352 and cfg['data']['batch_size']==6
        assert cfg['model']['name']==j['model']
        assert path.is_file() and len(ev)==1
    runner.export_plan()
    assert runner.PLAN_CSV.read_bytes()==(ROOT/'BT_UNET_PLAN_AUTO_441.csv').read_bytes()
    assert runner.PLAN_CSV.read_bytes().startswith((ROOT/'BT_UNET_PLAN_AUTO_324.csv').read_bytes())

def test_reuse_and_merge_extended_plan(tmp_path,monkeypatch):
    old=get_runner(tmp_path,monkeypatch,True)
    runner=load_runner(tmp_path,monkeypatch)
    write_archive(tmp_path/'BT_UNET_SESSION_AUTO_old324.zip',ROOT/'BT_UNET_PLAN_AUTO_324.csv',old.QUEUE,[1,4,324])
    write_archive(tmp_path/'BT_UNET_SESSION_AUTO_new441.zip',ROOT/'BT_UNET_PLAN_AUTO_441.csv',runner.QUEUE,[325,441])
    runner.export_plan()
    assert import_rows(tmp_path,runner.PLAN_CSV,tmp_path/'compact',runner.QUEUE)=={1,4,324,325,441}
    from scripts.kaggle.merge_paper_metrics import merge_paper_results
    merged=merge_paper_results(tmp_path,tmp_path/'merged')
    assert len(merged)==441
    assert [i+1 for i,r in enumerate(merged) if r['status']=='complete']==[1,4,324,325,441]
    assert merged[325]['dice']=='---'

def test_legacy_477_prefix_gate():
    with (ROOT/'BT_UNET_PLAN_AUTO_441.csv').open(newline='') as f: plan=list(csv.DictReader(f))
    assert compatible_plan(plan+[{}]*36,plan)
    corrupted=[dict(p) for p in plan];corrupted[324]['id']='wrong'
    assert not compatible_plan(corrupted+[{}]*36,plan)

def test_import_from_retired_477_archive(tmp_path,monkeypatch):
    runner=load_runner(tmp_path,monkeypatch)
    runner.export_plan()
    plan_path=tmp_path/'old477.csv'
    with runner.PLAN_CSV.open(newline='') as f:
        reader=csv.DictReader(f); rows=list(reader); fields=reader.fieldnames
    tail=[]
    for n in range(442,478):
        row=dict(rows[-1],experiment_number=str(n),id=f'retired__{n}')
        rows.append(row); tail.append(dict(runner.QUEUE[-1],id=row['id']))
    with plan_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write_archive(tmp_path/'BT_UNET_SESSION_AUTO_prior477.zip',plan_path,runner.QUEUE+tail,[325,441,442,477])
    assert import_rows(tmp_path,runner.PLAN_CSV,tmp_path/'compact',runner.QUEUE)=={325,441}
    assert not (tmp_path/'compact'/'0442').exists()
