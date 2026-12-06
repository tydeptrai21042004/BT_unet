"""Offline regression tests: tiny images with full dataset counts and IDs."""
import io, itertools, shutil, zipfile, sys, types
from pathlib import Path
import pytest
from PIL import Image
from scripts.kaggle import auto_acquire as a
from scripts.kaggle import dataset_preflight as pre
from scripts.kaggle.verify_problem_datasets import check_one


def img_bytes(mode,color):
    buf=io.BytesIO(); Image.new(mode,(8,8),color).save(buf,format='PNG'); return buf.getvalue()


def bus_rows():
    patients=['cope','anfo','elco','crci','flka']+['aa'+''.join(x) for x in itertools.islice(itertools.product('abcdefghijklmnopqrstuvwxyz',repeat=2),33)]
    classes=['normal']*419+['benign']*174+['malignant']*90
    image=img_bytes('RGB',(10,20,30)); masks={k:img_bytes('RGB',v) for k,v in {'normal':(0,0,0),'benign':(0,255,0),'malignant':(255,0,0)}.items()}
    for i,label in enumerate(classes):
        patient=patients[i%38]; sid=f'{patient}_{i//38:03d}'
        yield {'image_id':sid.upper(),'patient_id':patient.upper(),'class_label':label,'image':{'bytes':image},'mask':{'bytes':masks[label]}}


def isic_archives(tmp):
    paths=[]
    for file,folder,suffix,content in [(a.ISIC_FILES[0],'ISIC2018_Task1-2_Training_Input','.png',img_bytes('RGB',(10,20,30))),(a.ISIC_FILES[1],'ISIC2018_Task1_Training_GroundTruth','_segmentation.png',img_bytes('L',255))]:
        dest=tmp/file
        with zipfile.ZipFile(dest,'w') as z:
            for i in range(2594):z.writestr(f'{folder}/ISIC_{i:07d}{suffix}',content)
        paths.append(dest)
    return paths


def test_full_bus_acquisition_preprocessing_and_grouped_splits(tmp_path,monkeypatch):
    rows=list(bus_rows())
    class FakeParquet:
        metadata=types.SimpleNamespace(num_rows=len(rows))
        def __init__(self,path):assert Path(path).read_bytes().startswith(b'PAR1')
        def iter_batches(self,**kwargs):
            for i in range(0,len(rows),16):yield types.SimpleNamespace(to_pylist=lambda i=i:rows[i:i+16])
    pq=types.ModuleType('pyarrow.parquet'); pq.ParquetFile=FakeParquet
    pa=types.ModuleType('pyarrow'); pa.parquet=pq
    monkeypatch.setitem(sys.modules,'pyarrow',pa); monkeypatch.setitem(sys.modules,'pyarrow.parquet',pq)
    def download(url,dest,**kwargs):
        assert url==a.HF_BUS_PARQUET; dest.write_bytes(b'PAR1mock'); return dest
    monkeypatch.setattr(a,'_maybe_download',download)
    cache=tmp_path/'cache'; cache.mkdir(); report=check_one('bus_uclm',cache,16)
    assert report['pairs']==683 and report['receipt']['source']=='hf_parquet'
    assert sum(report['splits'].values())==683
    pairs=a.validate(cache/'bus_uclm','bus_uclm')
    assert sum(not a.load_binary_mask(p[2]).getbbox() for p in pairs)==419
    monkeypatch.setattr(a,'_maybe_download',lambda *args,**kwargs:pytest.fail('cache should be reused'))
    assert a.acquire('bus_uclm',cache)['pairs']==683


def test_full_isic_official_pair_preprocessing_and_splits(tmp_path,monkeypatch):
    archives=isic_archives(tmp_path)
    def download(url,dest,**kwargs):
        assert url.startswith(a.ISIC_OFFICIAL)
        source=next(p for p in archives if p.name==Path(url).name); shutil.copy2(source,dest); return dest
    monkeypatch.setattr(a,'_maybe_download',download)
    cache=tmp_path/'cache'; cache.mkdir(); r=check_one('isic2018',cache,16)
    assert r['pairs']==2594 and r['receipt']['source']=='isic_official_pair'
    assert sum(r['splits'].values())==2594


def test_isic_nested_pair_zip(tmp_path,monkeypatch):
    files=isic_archives(tmp_path); outer=tmp_path/'bundle.zip'
    with zipfile.ZipFile(outer,'w') as z:
        for p in files:z.write(p,'nested/'+p.name)
    monkeypatch.setenv('BT_ACQUIRE_ISIC2018_SOURCE',str(outer))
    assert a.acquire('isic2018',tmp_path/'cache')['pairs']==2594


def test_bus_wrong_label_is_rejected(tmp_path):
    rows=list(bus_rows()); rows[0]['mask']={'bytes':img_bytes('RGB',(255,0,0))}
    with pytest.raises(ValueError,match='mask/label/dimension'):a.write_bus_rows(rows,tmp_path/'bad')


def test_isic_duplicate_missing_dimension_and_empty(tmp_path,monkeypatch):
    monkeypatch.setitem(a.EXPECTED,'isic2018',1)
    (tmp_path/'images').mkdir(); (tmp_path/'masks').mkdir()
    image=tmp_path/'images/ISIC_0000001.png'; mask=tmp_path/'masks/ISIC_0000001_segmentation.png'
    Image.new('RGB',(8,8)).save(image); Image.new('L',(8,8),255).save(mask)
    assert len(a.validate(tmp_path,'isic2018'))==1
    duplicate=image.with_suffix('.jpg'); Image.new('RGB',(8,8)).save(duplicate)
    with pytest.raises(ValueError,match='duplicate'):a.validate(tmp_path,'isic2018')
    duplicate.unlink(); mask.unlink()
    with pytest.raises(ValueError,match='unmatched'):a.validate(tmp_path,'isic2018')
    Image.new('L',(9,8),255).save(mask)
    with pytest.raises(ValueError,match='dimension'):a.validate(tmp_path,'isic2018')
    Image.new('L',(8,8),0).save(mask)
    with pytest.raises(ValueError,match='empty'):a.validate(tmp_path,'isic2018')


def test_html_and_zip_traversal_rejected(tmp_path):
    f=tmp_path/'bad.zip'; f.write_text('<html>access denied</html>')
    with pytest.raises(ValueError,match='valid ZIP'):a.unpack(f,tmp_path/'out')
    with zipfile.ZipFile(f,'w') as z:z.writestr('../escape','bad')
    with pytest.raises(ValueError,match='Unsafe'):a.unpack(f,tmp_path/'out')
    assert not (tmp_path/'escape').exists()


def test_preflight_requires_both_isic_archives():
    urls=pre.candidate_urls('isic2018'); assert urls==tuple(a.ISIC_OFFICIAL+f for f in a.ISIC_FILES)
    def probe(url):
        if url.endswith(a.ISIC_FILES[1]):raise RuntimeError('bad mask archive')
        return {'url':url}
    assert not pre.check_sources(['isic2018'],probe=probe)['isic2018']['available']


def test_no_unapproved_isic_mirror(tmp_path,monkeypatch):
    monkeypatch.delenv('BT_ALLOW_ISIC_MEDSEGDB',raising=False)
    urls=[]
    def fail(url,*args,**kwargs):urls.append(url); raise RuntimeError('simulated unavailable')
    monkeypatch.setattr(a,'_maybe_download',fail)
    with pytest.raises(RuntimeError,match='All original-dataset sources failed'):a.acquire('isic2018',tmp_path)
    assert urls==[a.ISIC_OFFICIAL+a.ISIC_FILES[0], 'https://www.kaggle.com/api/v1/datasets/download/tschandl/isic2018-challenge-task1-data-segmentation']


def test_explicit_exclusion_preserves_plan_and_skips_only_48(tmp_path,monkeypatch):
    import importlib.util
    root=Path(__file__).resolve().parents[1]
    monkeypatch.setenv('BT_AUTO_EXCLUDE_DATASETS','bus_uclm,isic2018')
    monkeypatch.setenv('BT_KAGGLE_WORKDIR',str(tmp_path))
    monkeypatch.setattr(sys,'argv',['runner','--scope','AUTO','--rerun-proposal','--one-based','--plan-only'])
    spec=importlib.util.spec_from_file_location('test_repair_runner',root/'scripts/kaggle/multi_t4_runner.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    assert len(runner.QUEUE)==324 and len({j['id'] for j in runner.QUEUE})==324
    affected=[i+1 for i,j in enumerate(runner.QUEUE) if runner._auto_needs(j).intersection(runner.AUTO_UNAVAILABLE)]
    assert affected==list(range(94,106))+list(range(247,274))+list(range(280,283))+list(range(319,325))
    runner.export_plan();assert runner.PLAN_CSV.read_bytes()==(root/'BT_UNET_PLAN_AUTO_324.csv').read_bytes()
