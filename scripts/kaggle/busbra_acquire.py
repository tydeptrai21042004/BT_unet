"""Pinned official BUS-BRA ZIP, strict pairing and grouped fixed split.

Prepares only data/processed/bus_bra and data/splits/bus_bra. No other dataset
is read or changed. Source layout and group assumptions are checked, not guessed
silently. Official fold 1=test, fold 2=val, folds 3-5=train if patient groups
are disjoint. Otherwise fail rather than report a leaking benchmark.
"""
import argparse,csv,hashlib,json,os,re,shutil,tempfile,time,urllib.request,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image
URL='https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1'
API='https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content'
MD5='1f8b2be6476d58fc97bfb5e5a1ea9bab'
N_IMAGES=1875
N_GROUPS=1064
SIZE=352
def digest(path,kind='sha256'):
    h=hashlib.new(kind)
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(path)
def write_csv(path,rows,fields):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def download(archive,local=None):
    archive=Path(archive);archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.is_file() and digest(archive,'md5')==MD5:return archive
    if local:
        if digest(local,'md5')!=MD5:raise ValueError('Local BUS-BRA archive checksum mismatch')
        shutil.copy2(local,archive);return archive
    errors=[]
    for url in (URL,API):
        for attempt in range(3):
            tmp=archive.with_suffix('.partial')
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'BT-UNet academic dataset preparation'})
                with urllib.request.urlopen(req,timeout=90) as src,tmp.open('wb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
                if digest(tmp,'md5')!=MD5:raise ValueError('Official archive checksum mismatch')
                tmp.replace(archive);return archive
            except Exception as exc:
                errors.append(f'{url}: {exc}');tmp.unlink(missing_ok=True);time.sleep(2)
    raise RuntimeError('BUS-BRA download failed; enable Internet or supply verified original ZIP via BT_BUSBRA_ARCHIVE. '+' | '.join(errors))
def safe_extract(archive,dest):
    dest=Path(dest).resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target=(dest/member.filename).resolve()
            if not target.is_relative_to(dest) or (member.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Unsafe archive path')
        z.extractall(dest)
def read_meta(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def collect(root,expected=N_IMAGES,groups=N_GROUPS):
    root=Path(root)
    def index(role,prefix):
        out={}
        for p in sorted(root.rglob('*.png')):
            if '__MACOSX' in p.parts or p.name.startswith('.'):continue
            if p.parent.name.lower().rstrip('s')!=role.rstrip('s') or not p.stem.lower().startswith(prefix+'_'):continue
            key='bus_'+p.stem.lower().split('_',1)[1]
            if key in out:raise ValueError('Duplicate BUS-BRA image/mask: '+key)
            out[key]=p
        return out
    images=index('images','bus');masks=index('masks','mask')
    if len(images)!=expected or set(images)!=set(masks):raise ValueError(f'Expected {expected} exact pairs: images={len(images)}, masks={len(masks)}, matched={len(set(images)&set(masks))}')
    folds=[p for p in root.rglob('5-fold-cv.csv') if '__MACOSX' not in p.parts]
    if len(folds)!=1:raise ValueError('Expected exactly one official 5-fold-cv.csv')
    meta={}
    for r in read_meta(folds[0]):
        sid=Path(r['ID'].strip()).stem.lower()
        if sid in meta:raise ValueError('Duplicate official fold ID '+sid)
        fold=int(float(r['kFold']));pathology=r['Pathology'].strip().lower()
        if fold not in range(1,6) or pathology not in ('benign','malignant'):raise ValueError('Unexpected official metadata: '+sid)
        meta[sid]=(fold,pathology)
    if set(meta)!=set(images):raise ValueError('Fold metadata/image membership does not match')
    group_folds=defaultdict(set);group_path=defaultdict(set);records=[]
    for sid in sorted(images):
        # Official filename uses a numeric case prefix with view suffixes; verify
        # full cardinality and author-fold consistency before treating as groups.
        m=re.fullmatch(r'bus_(\d+)(?:[-_].+)?',sid)
        if not m:raise ValueError('Unexpected BUS-BRA case ID: '+sid)
        patient=m.group(1);fold,pathology=meta[sid]
        group_folds[patient].add(fold);group_path[patient].add(pathology)
        records.append(dict(sample_id=sid,cluster_id=patient,fold=fold,pathology=pathology,
            split='test' if fold==1 else 'val' if fold==2 else 'train'))
    if len(group_folds)!=groups or any(len(v)!=1 for v in group_folds.values()) or any(len(v)!=1 for v in group_path.values()):
        raise ValueError(f'BUS-BRA patient prefix/fold audit failed: {len(group_folds)} groups, expected {groups}; do not silently use image-level splits')
    return records,images,masks
def verify_prepared(root):
    root=Path(root);processed=root/'processed/bus_bra';splits=root/'splits/bus_bra';audit=json.loads((splits/'split_audit.json').read_text())
    records=read_meta(splits/'patient_groups.csv')
    if len(records)!=N_IMAGES or len({r['sample_id'] for r in records})!=N_IMAGES or len({r['cluster_id'] for r in records})!=N_GROUPS:raise ValueError('Prepared metadata cardinality mismatch')
    expected_ids={r['sample_id'] for r in records}
    for kind in ('images','masks'):
        found={p.stem for p in (processed/f'{kind}_{SIZE}').glob('*.png')}
        if found!=expected_ids:raise ValueError('Unexpected prepared file membership: '+kind)
    h=hashlib.sha256();parts={};groups={}
    for split in ('train','val','test'):
        ids=(splits/(split+'.txt')).read_text().splitlines()
        if not ids or ids!=sorted(r['sample_id'] for r in records if r['split']==split):raise ValueError('Split membership mismatch '+split)
        parts[split]=digest(splits/(split+'.txt'));groups[split]={r['cluster_id'] for r in records if r['split']==split}
    if any(groups[a]&groups[b] for a,b in (('train','val'),('train','test'),('val','test'))):raise ValueError('Case group overlap')
    for r in sorted(records,key=lambda r:r['sample_id']):
        for kind in ('images','masks'):
            p=processed/f'{kind}_{SIZE}'/(r['sample_id']+'.png')
            h.update((kind+'/'+p.name).encode());h.update(digest(p).encode())
    if h.hexdigest()!=audit['prepared_sha256'] or parts!=audit['split_sha256'] or digest(splits/'patient_groups.csv')!=audit['groups_sha256']:raise ValueError('Prepared content or split fingerprint changed')
    return audit
def prepare(base,local=None,data_root=None):
    base=Path(base);base.mkdir(parents=True,exist_ok=True);root=Path(data_root) if data_root is not None else base/'data';processed=root/'processed/bus_bra';splits=root/'splits/bus_bra'
    if (splits/'split_audit.json').is_file():return verify_prepared(root)
    archive=download(base/'sources/BUSBRA.zip',local)
    with tempfile.TemporaryDirectory(dir=base) as td:
        stage=Path(td);safe_extract(archive,stage/'extract')
        rows,images,masks=collect(stage/'extract')
        pp=stage/'processed';ss=stage/'splits';ss.mkdir()
        for name in ('images','masks'):(pp/f'{name}_{SIZE}').mkdir(parents=True)
        hh=hashlib.sha256();meta=[];raw_hashes={}
        for r in rows:
            sid=r['sample_id']
            with Image.open(images[sid]) as im,Image.open(masks[sid]) as mask:
                im=im.convert('RGB');mask=mask.convert('L')
                if im.size!=mask.size:raise ValueError('Image/mask shape mismatch: '+sid)
                vals=set(mask.getdata())
                if not vals.issubset({0,1,255}) or not vals.intersection({1,255}):raise ValueError('Unexpected nonbinary or empty original mask: '+sid)
                mask=mask.point(lambda n:255 if n else 0)
                # Check exact image duplicates crossing splits (same-split duplicates retained).
                key=hashlib.sha256(im.tobytes()).hexdigest()
                if key in raw_hashes and raw_hashes[key]!=r['split']:raise ValueError('Identical image content across splits: '+sid)
                raw_hashes[key]=r['split']
                out_im=im.resize((SIZE,SIZE),Image.Resampling.BILINEAR)
                out_ma=mask.resize((SIZE,SIZE),Image.Resampling.NEAREST)
                if not out_ma.getbbox():raise ValueError('Lesion disappeared on resize: '+sid)
                for kind,obj in [('images',out_im),('masks',out_ma)]:
                    f=pp/f'{kind}_{SIZE}'/(sid+'.png');obj.save(f)
                    hh.update((kind+'/'+f.name).encode());hh.update(digest(f).encode())
                meta.append({'id':sid,'dataset':'bus_bra','orig_width':im.width,'orig_height':im.height,'proc_width':SIZE,'proc_height':SIZE})
        write_csv(pp/'metadata.csv',meta,list(meta[0]))
        write_csv(ss/'patient_groups.csv',rows,list(rows[0]))
        for part in ('train','val','test'):
            (ss/(part+'.txt')).write_text(''.join(r['sample_id']+'\n' for r in rows if r['split']==part))
        audit={'dataset':'bus_bra','source_url':URL,'archive_md5':MD5,'images':len(rows),'groups':N_GROUPS,
               'split_protocol':'official_5fold_fixed_test1_val2_train345_verified_numeric_case_groups',
               'counts':dict(Counter(r['split'] for r in rows)),
               'group_counts':{p:len({r['cluster_id'] for r in rows if r['split']==p}) for p in ('train','val','test')},
               'pathology_counts':dict(Counter(r['pathology'] for r in rows)),
               'prepared_sha256':hh.hexdigest(),'groups_sha256':digest(ss/'patient_groups.csv'),
               'split_sha256':{p:digest(ss/(p+'.txt')) for p in ('train','val','test')}}
        atomic_json(ss/'split_audit.json',audit)
        # Replace only this dataset, after all validation has passed.
        for src,dst in ((pp,processed),(ss,splits)):
            dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():shutil.rmtree(dst)
            src.rename(dst)
    return verify_prepared(root)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True,type=Path);p.add_argument('--archive',default=os.getenv('BT_BUSBRA_ARCHIVE'));a=p.parse_args()
    a.base.mkdir(parents=True,exist_ok=True);print(json.dumps(prepare(a.base,a.archive),indent=2))
