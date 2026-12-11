"""Acquire the original PH2 lesion pairs, never substitute another dataset.
Only PH2 uses this path; existing dataset preparation remains unchanged.
"""
import csv
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from PIL import Image

ZENODO='https://zenodo.org/records/17498821/files/PH2.zip?download=1'
KAGGLE='https://www.kaggle.com/api/v1/datasets/download/athina123/ph2dataset'
LABEL_URL='https://raw.githubusercontent.com/vikaschouhan/PH2-dataset/master/PH2_dataset.txt'
EXPECTED_COUNTS={0:80,1:80,2:40}

MASK_DIRS = {'mask','masks','groundtruth','ground_truth','trainy','testy','valy','validy','validationy','labels','label','segmentation','segmentations'}
IMAGE_DIRS = {'image','images','trainx','testx','valx','validx','validationx'}


def _pixel_identity(path, is_mask):
    with Image.open(path) as im:
        im.load()
        if is_mask:
            im = im.convert('L')
            values = {i for i,n in enumerate(im.histogram()) if n}
            if not values.issubset({0,1,255}):
                raise ValueError(f'Nonbinary PH2 mask: {path}')
            im = im.point(lambda v: 255 if v else 0)
        else:
            im = im.convert('RGB')
        return im.size, hashlib.sha256(im.tobytes()).hexdigest()


def pairs(root):
    images={}; masks={}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.bmp','.png','.jpg','.jpeg','.tif','.tiff'} or '__MACOSX' in p.parts: continue
        stem=p.stem.lower()
        match=re.fullmatch(r'(imd\d{3})(?:_dermoscopic_?image)?',stem)
        mask=re.fullmatch(r'(imd\d{3})_(?:lesion|mask|segmentation)',stem)
        # Canonical layout uses matching stems in images/ and masks/.
        roles = [part.lower() for part in p.relative_to(root).parts[:-1]]
        # Closest explicit directory role wins; canonical IMDxxx_lesion names
        # also identify masks regardless of layout.
        role = next((r for r in reversed(roles) if r in MASK_DIRS or r in IMAGE_DIRS), None)
        if match and role in MASK_DIRS: mask,match=match,None
        if not (match or mask): continue
        dest=masks if mask else images; sid=(mask or match).group(1)
        if sid in dest:
            if _pixel_identity(dest[sid], bool(mask)) != _pixel_identity(p, bool(mask)):
                raise ValueError(f'Conflicting duplicate PH2 {"mask" if mask else "image"} {sid}: {dest[sid]} vs {p}')
            continue
        dest[sid]=p
    if len(images)!=200 or set(images)!=set(masks):
        raise ValueError(f'PH2 requires 200 matched lesion pairs; images={len(images)}, masks={len(masks)}, matched={len(set(images)&set(masks))}')
    return [(sid,images[sid],masks[sid]) for sid in sorted(images)]

def labels_from_text(path):
    labels={}
    for line in path.read_text(errors='replace').splitlines():
        # Official format: || ID || histology || clinical diagnosis | ...
        match=re.match(r'^\s*\|\|\s*(IMD\d{3})\s*\|\|.*?\|\|\s*([012])\s*\|',line,re.I)
        if match:
            sid=match.group(1).lower()
            if sid in labels: raise ValueError(f'Duplicate PH2 annotation: {sid}')
            labels[sid]=int(match.group(2))
    return labels

def validate_labels(labels, ids):
    if set(labels)!=set(ids) or Counter(labels.values())!=EXPECTED_COUNTS:
        raise ValueError(f'PH2 clinical diagnosis metadata mismatch: {Counter(labels.values())}, {len(labels)} entries')
    return labels

def read_labels(root, ids, tmp, download):
    for p in sorted(root.rglob('diagnoses.json')):
        try: return validate_labels(json.loads(p.read_text()),ids),str(p)
        except (ValueError,TypeError): pass
    for p in sorted(root.rglob('*')):
        if p.name.lower()=='ph2_dataset.txt':
            try: return validate_labels(labels_from_text(p),ids),str(p)
            except ValueError: pass
    # Public copy of the authors' annotation text, not a different image dataset.
    p=download(LABEL_URL,tmp/'PH2_dataset.txt',verify=True)
    return validate_labels(labels_from_text(p),ids),LABEL_URL

def validate_pairs(rows):
    hashes=set()
    for sid,im,ma in rows:
        with Image.open(im) as image, Image.open(ma) as mask:
            image.load(); mask.load()
            if image.size!=mask.size: raise ValueError(f'PH2 size mismatch {sid}: {image.size} vs {mask.size}')
            if image.size!=(768,560): raise ValueError(f'PH2 original resolution mismatch {sid}: {image.size}')
            # Ground-truth masks are binary. Do not silently threshold arbitrary annotations.
            mask=mask.convert('L'); values={i for i,n in enumerate(mask.histogram()) if n}
            if not values.issubset({0,1,255}) or 0 not in values or not (values & {1,255}): raise ValueError(f'Invalid PH2 binary mask: {sid}')
            digest=hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
            if digest in hashes: raise ValueError(f'Duplicate PH2 image content: {sid}')
            hashes.add(digest)

def acquire_ph2(cache, download, unpack):
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    final=cache/'ph2'; receipt=cache/'ph2.json'
    if final.is_dir() and receipt.is_file():
        try:
            rows=pairs(final); validate_pairs(rows); validate_labels(json.loads((final/'diagnoses.json').read_text()),[r[0] for r in rows])
            return json.loads(receipt.read_text()) | {'path':str(final)}
        except (ValueError, OSError, TypeError) as exc:
            print('[PH2 CACHE INVALID]',repr(exc),flush=True)
            receipt.unlink(missing_ok=True)
            shutil.rmtree(final)
    sources=[]
    explicit=os.environ.get('BT_ACQUIRE_PH2_SOURCE')
    if explicit: sources.append(('local',explicit))
    local=Path('/kaggle/input')
    if local.is_dir():
        sources.extend(('local',str(p)) for p in sorted(local.glob('*')) if 'ph2' in p.name.lower())
        sources.extend(('local',str(p)) for p in sorted(local.glob('*/*')) if 'ph2' in p.name.lower())
    sources += [('https_zip',ZENODO),('https_zip',KAGGLE)]
    errors=[]
    for kind,source in sources:
        print('[PH2 ACQUIRE]',kind,source,flush=True)
        try:
            # Avoid repeatedly downloading a large archive on a nearly full disk.
            if shutil.disk_usage(cache).free < 2*1024**3: raise OSError(errno.ENOSPC,'PH2 requires 2 GiB free for staging')
            with tempfile.TemporaryDirectory(dir=cache) as td:
                tmp=Path(td)
                if kind=='https_zip':
                    archive=download(source,tmp/'source.zip',verify=True)
                    if source==ZENODO:
                        with archive.open('rb') as f: digest=hashlib.file_digest(f,'md5').hexdigest()
                        if digest!='a37f6a83c777ca861f055fdf49757991': raise ValueError('Zenodo PH2 archive checksum mismatch')
                    root=unpack(archive,tmp/'extract'); archive.unlink()
                else:
                    root=Path(source)
                    if root.is_file(): root=unpack(root,tmp/'extract')
                rows=pairs(root); validate_pairs(rows)
                labels,label_source=read_labels(root,[r[0] for r in rows],tmp,download)
                staged=tmp/'canonical'; (staged/'images').mkdir(parents=True); (staged/'masks').mkdir()
                for sid,im,ma in rows:
                    # Lossless PNG conversion; original RGB pixels and binary annotation preserved.
                    with Image.open(im) as image: image.convert('RGB').save(staged/'images'/f'{sid}.png')
                    with Image.open(ma) as mask: mask.convert('L').point(lambda v:255 if v else 0).save(staged/'masks'/f'{sid}.png')
                (staged/'diagnoses.json').write_text(json.dumps(labels,sort_keys=True)+'\n')
                validate_pairs(pairs(staged))
                if final.exists(): shutil.rmtree(final)
                staged.rename(final)
                data={'source':kind,'location':source,'path':str(final),'pairs':200,'validation_version':1,'diagnosis_source':label_source,'diagnosis_counts':EXPECTED_COUNTS,'failed_sources':errors}
                receipt.write_text(json.dumps(data,indent=2)+'\n'); return data
        except Exception as exc:
            errors.append(f'{source}: {exc}'); print('[PH2 FAILED]',errors[-1],flush=True)
            if isinstance(exc,OSError) and exc.errno==errno.ENOSPC: raise
    raise RuntimeError('PH2 acquisition failed: '+' | '.join(errors))
