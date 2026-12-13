"""Acquire validated MSD labeled volumes and deterministic patient splits."""
import argparse,os,json,random,shutil,tarfile,hashlib
from pathlib import Path
import numpy as np
from scripts.kaggle.extension417 import sha
TASKS={'msd_liver':('Task03_Liver',131,91,20,1),'msd_prostate':('Task05_Prostate',32,22,5,2)}

def acquire(dataset,base,source=None):
    import requests,nibabel as nib
    task,n,nt,nv,c=TASKS[dataset]; base=Path(base);base.mkdir(parents=True,exist_ok=True)
    root=Path(source).resolve() if source else base/task
    if source and not (root/'dataset.json').is_file(): raise FileNotFoundError(root/'dataset.json')
    if not (root/'dataset.json').is_file():
        url=f'https://msd-for-monai.s3-us-west-2.amazonaws.com/{task}.tar'; archive=base/(task+'.tar')
        if not archive.exists():
            # Use archive size from server; reserve space for extraction as well.
            response=requests.head(url,timeout=60);response.raise_for_status(); size=int(response.headers.get('Content-Length',0))
            if size and shutil.disk_usage(base).free<2*size+2*1024**3:raise OSError('Insufficient disk for archive and extraction; attach extracted MSD data instead')
            tmp=archive.with_suffix('.part')
            with requests.get(url,stream=True,timeout=(30,120)) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for chunk in r.iter_content(1024*1024):f.write(chunk)
            if size and tmp.stat().st_size!=size:raise IOError('Incomplete MSD archive')
            tmp.replace(archive)
        md5=hashlib.md5()
        with archive.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):md5.update(chunk)
        expected={'Task03_Liver':'a90ec6c4aa7f6a3d087205e23d4e6397','Task05_Prostate':'35138f08b1efaef89d7424d2bcc928db'}[task]
        if md5.hexdigest()!=expected:raise ValueError('MSD archive MD5 mismatch; remove damaged archive and retry')
        with tarfile.open(archive) as t:
            members=[m for m in t.getmembers() if m.name.lstrip('./').startswith(task+'/') and ('/imagesTr/' in m.name or '/labelsTr/' in m.name or m.name.endswith('/dataset.json')) and not Path(m.name).name.startswith('._')]
            if not members:raise ValueError('MSD archive has no expected training members')
            for m in members:
                if not (m.isfile() or m.isdir()) or not (base/m.name).resolve().is_relative_to(base.resolve()):raise ValueError('Unsafe archive member')
            if shutil.disk_usage(base).free<sum(m.size for m in members)+1024**3:raise OSError('Insufficient disk for extracted labeled volumes')
            t.extractall(base,members=members,filter='data')
    info=json.loads((root/'dataset.json').read_text()); rows=[]
    for item in info['training']:
        ip=(root/item['image']).resolve(); mp=(root/item['label']).resolve()
        if not ip.is_relative_to(root.resolve()) or not mp.is_relative_to(root.resolve()):raise ValueError('Invalid volume path')
        x,y=nib.load(str(ip)),nib.load(str(mp)); shape=x.shape
        if tuple(shape[:3])!=tuple(y.shape) or len(y.shape)!=3 or (len(shape)!=3 if c==1 else len(shape)!=4 or shape[-1]!=c) or not np.allclose(x.affine,y.affine,atol=1e-4):raise ValueError(f'MSD geometry/modalities mismatch {ip}')
        spacing=x.header.get_zooms()[:3]; units=x.header.get_xyzt_units()[0]
        if units not in ('mm','unknown') or not np.isfinite(spacing).all() or min(spacing)<=0:raise ValueError(f'Invalid spacing {ip}')
        # Validate actual voxel data, not only headers. Both datasets have labels 0,1,2.
        mask=np.asarray(y.dataobj)
        if not np.isfinite(mask).all() or not set(np.unique(mask)).issubset({0,1,2}) or not (mask>0).any():raise ValueError(f'Invalid label {mp}')
        if not np.isfinite(np.asarray(x.dataobj)).all():raise ValueError(f'Nonfinite image {ip}')
        rows.append({'id':ip.name.removesuffix('.nii.gz'),'image':str(ip),'mask':str(mp),'image_sha256':sha(ip),'mask_sha256':sha(mp),'spacing_dhw':list(spacing[::-1]),'units':units})
    if len(rows)!=n or len({r['id'] for r in rows})!=n or len({r['image_sha256'] for r in rows})!=n:raise ValueError(f'{task} expected {n} unique labeled patients')
    rows.sort(key=lambda r:r['id']);random.Random(42).shuffle(rows)
    split={'train':rows[:nt],'val':rows[nt:nt+nv],'test':rows[nt+nv:]}
    return split


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=TASKS);p.add_argument('--base',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    from scripts.kaggle.results_export import write_evidence_json
    write_evidence_json(Path(a.output),acquire(a.dataset,a.base,os.getenv('BT_DATA_'+a.dataset.upper()+'_SOURCE')))
