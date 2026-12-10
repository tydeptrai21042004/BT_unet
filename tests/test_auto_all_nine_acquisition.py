from pathlib import Path
import zipfile
import pytest
from PIL import Image
from scripts.kaggle import auto_acquire as a
from scripts.kaggle.verify_problem_datasets import check_one


def test_all_nine_datasets_have_acquisition_routes():
    assert len(a.EXPECTED) == 10 and a.EXPECTED['ph2']==200  # 9 historical routes + PH2
    assert set(a.EXPECTED) <= set(a.URLS) | set(a.KAGGLE)


def test_isbi_stack_archive_acquire_prepare_split(tmp_path, monkeypatch):
    raw=tmp_path/'raw'; raw.mkdir()
    for name in ['train-volume.tif','train-labels.tif']:
        frames=[Image.new('L',(8,8),i*8) for i in range(30)]
        frames[0].save(raw/name,save_all=True,append_images=frames[1:])
    archive=tmp_path/'isbi.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for p in raw.iterdir(): z.write(p,'challenge/'+p.name)
    monkeypatch.setenv('BT_ACQUIRE_ISBI2012_SOURCE',str(archive))
    (tmp_path/"cache").mkdir()
    report=check_one('isbi2012',tmp_path/'cache',16)
    assert report['pairs']==30 and report['splits']=={'train':24,'val':3,'test':3}


def test_generic_acquire_rejects_incomplete_then_falls_back(tmp_path,monkeypatch):
    monkeypatch.setitem(a.EXPECTED,'kvasir_seg',3)
    source=tmp_path/'source'; (source/'images').mkdir(parents=True); (source/'masks').mkdir()
    for i in range(3):
        Image.new('RGB',(8,8),100).save(source/'images'/f'{i}.png')
        Image.new('L',(8,8),255).save(source/'masks'/f'{i}.png')
    bad=tmp_path/'bad'; (bad/'images').mkdir(parents=True); (bad/'masks').mkdir()
    Image.new('RGB',(8,8)).save(bad/'images'/'0.png')
    monkeypatch.setenv('BT_ACQUIRE_KVASIR_SEG_SOURCE',str(bad))
    def download(url,dest,**kwargs):
        with zipfile.ZipFile(dest,'w') as z:
            for p in source.rglob('*.png'): z.write(p,p.relative_to(source))
        return dest
    monkeypatch.setattr(a,'_maybe_download',download)
    report=a.acquire('kvasir_seg',tmp_path/'cache')
    assert report['pairs']==3 and report['source']=='https_zip' and report['failed_sources']
    assert a.acquire('kvasir_seg',tmp_path/'cache')['pairs']==3


def test_bus_empty_mask_dimension_normalization(tmp_path,monkeypatch):
    from test_dataset_acquisition_repair import bus_rows
    rows=list(bus_rows())
    import io
    buf=io.BytesIO(); Image.new('RGB',(6,8)).save(buf,format='PNG')
    rows[0]['image']={'bytes':buf.getvalue()}
    out=a.write_bus_rows(rows,tmp_path/'bus')
    sid=rows[0]['image_id'].lower()
    with Image.open(out/'masks'/f'{sid}.png') as mask:
        assert mask.size==(6,8) and mask.getbbox() is None
    rows[419]['image']={'bytes':buf.getvalue()}
    with pytest.raises(ValueError,match='mask/label/dimension'): a.write_bus_rows(rows,tmp_path/'bad')
