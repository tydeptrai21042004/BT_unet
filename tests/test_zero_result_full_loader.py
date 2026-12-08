import shutil
from PIL import Image
from scripts.kaggle import auto_acquire as a
from scripts.kaggle.verify_problem_datasets import check_one
from test_dataset_acquisition_repair import bus_rows, isic_archives


def test_bus_full_loader_and_source_fallback(tmp_path, monkeypatch):
    # Full count fixture, same dimension mismatch as the user's log.
    import io
    rows = list(bus_rows())
    buf = io.BytesIO(); Image.new('RGB',(790,468)).save(buf,format='PNG')
    rows[419]['image']={'bytes':buf.getvalue()}
    buf=io.BytesIO(); m=Image.new('L',(856,606)); m.paste(255,(100,100,500,400)); m.save(buf,format='PNG')
    rows[419]['mask']={'bytes':buf.getvalue()}
    monkeypatch.setenv(a.BUS_RESIZE_ENV,'1')
    monkeypatch.setattr(a,'parquet_bus',lambda *args: (_ for _ in ()).throw(RuntimeError('simulated HF download failure')))
    monkeypatch.setattr(a,'hf_bus',lambda target:a.write_bus_rows(rows,target))
    report=check_one('bus_uclm',tmp_path/'cache',32,full_scan=True,smoke_device='cpu')
    assert sum(report['loaders']['samples_checked'].values())==683
    assert report['receipt']['source']=='hf_dataset' and report['receipt']['failed_sources']
    assert len(report['receipt']['bus_dimension_audit'])==1
    assert len(report['loaders']['smoke'])==2


def test_isic_full_loader_and_official_archives(tmp_path, monkeypatch):
    archives=isic_archives(tmp_path)
    def download(url,dest,**kwargs):
        from pathlib import Path
        shutil.copy2(next(p for p in archives if p.name==Path(url).name),dest)
        return dest
    monkeypatch.setattr(a,'_maybe_download',download)
    report=check_one('isic2018',tmp_path/'cache',32,full_scan=True,smoke_device='cpu')
    assert sum(report['loaders']['samples_checked'].values())==2594
    assert report['receipt']['source']=='isic_official_pair'
    assert len(report['loaders']['smoke'])==2
    monkeypatch.setattr(a,'_maybe_download',lambda *a,**k: (_ for _ in ()).throw(AssertionError('cache must be reused')))
    assert a.acquire('isic2018',tmp_path/'cache')['pairs']==2594
