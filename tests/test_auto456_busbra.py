import csv,zipfile
from pathlib import Path
import unittest,tempfile
from PIL import Image
from scripts.kaggle.extension456 import plan,selected,new_rows,MODELS
from scripts.kaggle.extension417 import plan as previous
from scripts.kaggle.busbra_acquire import collect,safe_extract
from scripts.kaggle.pending456 import configuration
def test_manifest_and_sessions():
    assert plan()[:411]==previous()
    assert len(plan())==456 and len(new_rows())==45
    a,b=({r['experiment_number'] for r in selected(i)} for i in (1,2))
    assert len(a)==24 and len(b)==21 and not a&b and a|b=={str(i) for i in range(418,463)}
    assert len({(r['model'],r['seed']) for r in new_rows()})==45
    assert {r['model'] for r in new_rows()}==set(MODELS)
def test_config_hermitian(tmp_path):
    r=next(x for x in new_rows() if x['model']=='dapr_unet')
    cfg=configuration(r,tmp_path,tmp_path/'exp',3,{})
    assert cfg['model']['fourier_hermitian_constraint'] is True
    assert cfg['train']['epochs']==50 and cfg['train']['gradient_accumulation_steps']==2
def fixture(root):
    (root/'Images').mkdir();(root/'Masks').mkdir()
    records=[('bus_0001-l',1,'benign'),('bus_0001-r',1,'benign'),('bus_0002-l',2,'malignant'),('bus_0003-l',3,'benign')]
    for sid,fold,pathology in records:
        Image.new('RGB',(8,8),(0,10,20)).save(root/'Images'/f'{sid}.png')
        Image.new('L',(8,8),255).save(root/'Masks'/f'mask_{sid[4:]}.png')
    with (root/'5-fold-cv.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ID','kFold','Pathology']);w.writerows(records)
def test_prefix_pairing_and_grouping(tmp_path):
    fixture(tmp_path)
    rows,imgs,masks=collect(tmp_path,expected=4,groups=3)
    assert len(rows)==4 and len(imgs)==4 and len(masks)==4
    assert rows[0]['split']==rows[1]['split']=='test'
    assert {r['split'] for r in rows}=={'train','val','test'}
    (tmp_path/'Masks/mask_0001-r.png').unlink()
    with unittest.TestCase().assertRaisesRegex(ValueError,'exact pairs'):collect(tmp_path,expected=4,groups=3)
def test_leaking_fold_rejected(tmp_path):
    fixture(tmp_path)
    p=tmp_path/'5-fold-cv.csv';p.write_text(p.read_text().replace('bus_0001-r,1','bus_0001-r,2'))
    with unittest.TestCase().assertRaisesRegex(ValueError,'fold audit'):collect(tmp_path,expected=4,groups=3)
def test_zip_path_rejected(tmp_path):
    p=tmp_path/'bad.zip'
    with zipfile.ZipFile(p,'w') as z:z.writestr('../escape','oops')
    with unittest.TestCase().assertRaisesRegex(ValueError,'Unsafe'):safe_extract(p,tmp_path/'out')

if __name__=='__main__':
    test_manifest_and_sessions()
    for f in (test_config_hermitian,test_prefix_pairing_and_grouping,test_leaking_fold_rejected,test_zip_path_rejected):
        with tempfile.TemporaryDirectory() as d:f(Path(d))
    print("PASS: 5 AUTO456 manifest, config, pairing, leakage and archive path tests")
