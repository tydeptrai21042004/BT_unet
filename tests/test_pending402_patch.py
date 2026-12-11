import csv, json, zipfile, stat
from pathlib import Path
import pytest
from PIL import Image
from scripts.kaggle import auto_acquire as ac
from scripts.kaggle import ph2_acquire as ph
from scripts.kaggle import pending402 as pending


def test_isbi_restricted_extract_and_real_slice_pipeline(tmp_path):
    # Synthetic original-format TIFFs; no network or substituted research results.
    a,b=tmp_path/'volume.tif',tmp_path/'labels.tif'
    frames=[Image.new('L',(512,512),i) for i in range(30)]
    masks=[Image.new('L',(512,512),255) for i in range(30)]
    frames[0].save(a,save_all=True,append_images=frames[1:]); masks[0].save(b,save_all=True,append_images=masks[1:])
    archive=tmp_path/'unsafe.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.write(a,'folder/train-volume.tif'); z.write(b,'folder/train-labels.tif')
        z.writestr('../../outside.txt','unsafe unrelated file')
    with pytest.raises(ValueError,match='Unsafe ZIP path'): ac.unpack(archive,tmp_path/'generic')
    root=ac.unpack_isbi(archive,tmp_path/'selected')
    assert sorted(p.name for p in root.iterdir())==['train-labels.tif','train-volume.tif']
    assert not (tmp_path/'outside.txt').exists()
    result=ac.resolve_nested(root,'isbi2012',tmp_path/'nested')
    assert len(ac.validate(result,'isbi2012'))==30


@pytest.mark.parametrize('duplicate',[False,True])
def test_isbi_rejects_symlink_or_duplicate(tmp_path,duplicate):
    archive=tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('train-labels.tif','data')
        if duplicate:
            z.writestr('a/train-volume.tif','data');z.writestr('b/train_volume.tiff','data')
        else:
            item=zipfile.ZipInfo('train-volume.tif');item.create_system=3;item.external_attr=(stat.S_IFLNK|0o777)<<16
            z.writestr(item,'target')
    with pytest.raises(ValueError): ac.unpack_isbi(archive,tmp_path/'out')


def test_ph2_mirror_roles_and_duplicates(tmp_path):
    for folder in ('trainx','trainy','testx','testy','valx','valy'): (tmp_path/folder).mkdir()
    for i in range(200):
        x,y=('trainx','trainy') if i<160 else ('testx','testy')
        name=f'IMD{i:03d}.bmp';im=Image.new('RGB',(768,560),(i,2,3));mask=Image.new('L',im.size);mask.putpixel((1,1),255)
        im.save(tmp_path/x/name);mask.save(tmp_path/y/name)
        if i==2:
            im.save(tmp_path/'valx'/name);mask.save(tmp_path/'valy'/name)
    rows=ph.pairs(tmp_path);assert len(rows)==200
    assert rows[2][2].parent.name=='trainy'
    ph.validate_pairs(rows)
    Image.new('RGB',(768,560),(0,0,0)).save(tmp_path/'valx'/'IMD002.bmp')
    with pytest.raises(ValueError,match='Conflicting duplicate'): ph.pairs(tmp_path)


def test_pending_exact_and_frozen():
    plan=pending.read_plan(); selected=pending.parse_ranges(pending.DEFAULT_RANGES)
    assert len(selected)==84 and len(set(range(1,403))-selected)==318
    assert pending.blocks(selected,plan)==[(280,300),(322,345),(364,402)]
    assert pending.blocks({280,282,322},plan)==[(280,280),(282,282),(322,322)]
    for bad in ('1-402','279-280','300-322','280,280','364-403','300-280'):
        with pytest.raises(ValueError): pending.parse_ranges(bad)
    assert '--allow-partial-training' in pending.worker_command(280,300,11.5,True)
    assert '--allow-partial-training' not in pending.worker_command(280,300,11.5)


def test_frozen_and_conflicting_rows(tmp_path):
    plan=pending.read_plan(); expected=plan[279]; row={k:expected[k] for k in ('dataset','model','variant','seed','epochs')}
    row.update(experiment_number=280,experiment_id=expected['id'],status='complete')
    row.update({k:'0.5' for k in pending.MAIN+pending.EXTRA})
    prov={'experiment':{'id':expected['id']},'checkpoint_sha256':'mock-checksum','test_split':'test','test_sample_count':100}
    assert pending.validate_row(row,prov,plan)==280
    def write(folder,r):
        p=tmp_path/'attempts'/folder/'BT_UNET_MULTI_AUTO_H2_402_from_280'/'compact_results'/'0280';p.mkdir(parents=True)
        (p/'paper_row.json').write_text(json.dumps(r));(p/'provenance.json').write_text(json.dumps(prov))
        e=p/'evaluations'/r['dataset'];e.mkdir(parents=True)
        (e/'summary.json').write_text(json.dumps({'checkpoint_sha256':'mock-checksum','split':'test','corruption':'clean'}))
    write('first',row)
    state=pending.write_outputs(tmp_path,plan,pending.PENDING,[])
    assert state['recorded_count']==319 and 280 not in state['remaining_pending']
    assert len(list(csv.DictReader((tmp_path/'BT_UNET_NEW_RESULTS.csv').open())))==1
    write('second',dict(row,dice='0.6'))
    with pytest.raises(ValueError,match='Conflicting completed'): pending.collect(tmp_path,plan)
