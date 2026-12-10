import csv, importlib.util, json, sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw
from scripts.kaggle.extension402 import main_run, BUDGETS, EXCLUDED
from scripts.kaggle.reuse_completed import import_rows
from scripts.kaggle.results_export import update_reports
from scripts.kaggle.ph2_acquire import acquire_ph2, labels_from_text
from scripts.kaggle.auto_acquire import unpack
from test_extension324 import write_archive
from test_extension441 import load_runner
ROOT=Path(__file__).resolve().parents[1]

def new_runner(tmp,monkeypatch):
    monkeypatch.setenv('BT_KAGGLE_WORKDIR',str(tmp))
    monkeypatch.setattr(sys,'argv',['runner','--scope','AUTO','--unified-402','--plan-only'])
    spec=importlib.util.spec_from_file_location('runner402',ROOT/'scripts/kaggle/multi_t4_runner.py')
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r);return r

def test_plan_and_archive_migration(tmp_path,monkeypatch):
    old=load_runner(tmp_path,monkeypatch); new=new_runner(tmp_path,monkeypatch)
    assert new.QUEUE[:363]==[j for j in old.QUEUE if j['dataset'] not in EXCLUDED]
    assert Counter(j['dataset'] for j in new.QUEUE if main_run(j))=={d:39 for d in BUDGETS}
    for j in new.QUEUE[363:]:
        new._activate(j);_,_,_,cfg,_=new.make_job()
        assert cfg['data']['dataset']=='ph2' and cfg['train']['epochs']==cfg['train']['t_max']==50
        assert cfg['model'].get('fourier_hermitian_constraint',False)==(j['model']=='dapr_unet')
    new.export_plan()
    assert new.PLAN_CSV.read_bytes()==(ROOT/'BT_UNET_PLAN_AUTO_402.csv').read_bytes()
    retained=[i for i,j in enumerate(old.QUEUE,1) if j['dataset'] not in EXCLUDED]
    # Exercise every retained identity, including changed numbering, and all retired rows.
    write_archive(tmp_path/'BT_UNET_SESSION_AUTO_legacy441.zip',ROOT/'BT_UNET_PLAN_AUTO_441.csv',old.QUEUE,list(range(1,442)))
    compact=tmp_path/'compact'
    assert import_rows(tmp_path,new.PLAN_CSV,compact,new.QUEUE)==set(range(1,364))
    for n,old_n in enumerate(retained,1):
        row=json.loads((compact/f'{n:04d}'/'paper_row.json').read_text())
        assert row['experiment_number']==n and row['experiment_id']==old.QUEUE[old_n-1]['id'] and row['dice']=='0.500000'
    assert len(update_reports(tmp_path,compact,new.QUEUE))==363
    with (tmp_path/'BT_UNET_METRIC_COVERAGE_AUTO.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==8 and {r['dataset'] for r in rows if r['metrics_per_model']=='24'}=={'ph2','cvc_clinicdb','cvc_colondb','etis'}

def test_ph2_fixture_pipeline(tmp_path,monkeypatch):
    import shutil, subprocess
    from src.datasets import build_dataset
    root=tmp_path/'PH2Dataset'; root.mkdir(); lines=[]
    for i in range(200):
        name=f'IMD{i+1:03d}'; code=0 if i<80 else 1 if i<160 else 2
        folder=root/name; a=folder/(name+'_Dermoscopic_Image'); b=folder/(name+'_lesion'); a.mkdir(parents=True); b.mkdir()
        im=Image.new('RGB',(768,560),(i,20,30)); im.save(a/(name+'.png'))
        mask=Image.new('L',im.size); ImageDraw.Draw(mask).rectangle((100,100,300,300),fill=255); mask.save(b/(name+'_lesion.png'))
        lines.append(f'|| {name} || || {code} | 0 |')
    (root/'PH2_dataset.txt').write_text('\n'.join(lines))
    assert len(labels_from_text(root/'PH2_dataset.txt'))==200
    monkeypatch.setenv('BT_ACQUIRE_PH2_SOURCE',str(root))
    def no_download(*a,**kw): raise AssertionError('Unexpected external download')
    receipt=acquire_ph2(tmp_path/'cache',no_download,unpack)
    data=tmp_path/'data'
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_dataset.py'),'--dataset','ph2','--data-root',str(data),'--source-dir',receipt['path'],'--skip-raw-copy','--image-size','352'],check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/make_splits.py'),'--dataset','ph2','--data-root',str(data),'--image-size','352','--ph2-labels',str(Path(receipt['path'])/'diagnoses.json')],check=True)
    sets=[]
    for part,n in [('train',160),('val',20),('test',20)]:
        d=build_dataset('ph2',str(data),split=part,image_size=352)
        assert len(d)==n; sets.append({x[0] for x in d.samples}); d[0]
    assert len(set.union(*sets))==200 and sum(map(len,sets))==200
