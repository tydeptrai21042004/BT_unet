import shutil
from pathlib import Path
import pytest
from scripts.kaggle import auto_acquire as a
from scripts.kaggle.verify_problem_datasets import check_one
from test_dataset_acquisition_repair import bus_rows, isic_archives

@pytest.mark.parametrize('name,count,models',[('bus_uclm',683,13),('isic2018',2594,13)])
def test_all_scheduled_models(name,count,models,tmp_path,monkeypatch):
    if name=='bus_uclm':
        monkeypatch.setattr(a,'parquet_bus',lambda source,target,tmp:a.write_bus_rows(bus_rows(),target))
    else:
        archives=isic_archives(tmp_path)
        def download(url,dest,**kwargs):
            shutil.copy2(next(p for p in archives if p.name==Path(url).name),dest); return dest
        monkeypatch.setattr(a,'_maybe_download',download)
    report=check_one(name,tmp_path/'cache',64,full_scan=True,smoke_device='cpu',all_models=True)
    assert sum(report['loaders']['samples_checked'].values())==count
    assert len(report['loaders']['smoke'])==models
    assert all(x['status']=='PASS' for x in report['loaders']['smoke'].values())


def test_isic_archive_cache_survives_second_download_failure(tmp_path,monkeypatch):
    archives=isic_archives(tmp_path); cache=tmp_path/'cache'
    def download(url,dest,**kwargs):
        if url.endswith(a.ISIC_FILES[0]): shutil.copy2(archives[0],dest); return dest
        raise RuntimeError('network interrupted')
    monkeypatch.setattr(a,'_maybe_download',download)
    with pytest.raises(RuntimeError): a.acquire('isic2018',cache)
    assert (cache/'official_isic_archives'/a.ISIC_FILES[0]).is_file()
    def retry(url,dest,**kwargs):
        assert url.endswith(a.ISIC_FILES[1]); shutil.copy2(archives[1],dest); return dest
    monkeypatch.setattr(a,'_maybe_download',retry)
    assert a.acquire('isic2018',cache)['pairs']==2594
    assert not (cache/'official_isic_archives').exists()
