"""Acquire the nine AUTO datasets with validated source fallback.
All candidates must pass the full expected pair count before use.
"""
from __future__ import annotations
import argparse, io, json, os, re, shutil, sys, tempfile, zipfile
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.prepare_kvasir_seg import _find_dataset_root, _maybe_download, _find_isbi2012_stacks, _expand_isbi2012_stacks
from src.datasets.kvasir_seg_dataset import (_resolve_image_mask_dirs, canonical_sample_id,
    looks_like_mask_stem, VALID_IMAGE_EXTENSIONS, KvasirPaths)
from src.datasets import load_binary_mask
from PIL import Image

EXPECTED = {'kvasir_seg': 1000, 'hyper_kvasir_seg': 1000, 'isbi2012': 30, 'kvasir_instrument': 590, 'bus_uclm': 683, 'cvc_clinicdb':612, 'cvc_colondb':380, 'etis':196, 'isic2018':2594, 'ph2':200}
KAGGLE = {'kvasir_seg':'debeshjha1/kvasirseg', 'kvasir_instrument':'debeshjha1/kvasirinstrument', 'bus_uclm':'orvile/bus-uclm-breast-ultrasound-dataset', 'cvc_clinicdb':'balraj98/cvcclinicdb', 'cvc_colondb':'longvil/cvc-colondb', 'etis':'nguyenvoquocduong/etis-laribpolypdb'}
URLS = {'kvasir_instrument': ('https://datasets.simula.no/downloads/kvasir-instrument.zip', 'https://huggingface.co/datasets/medicalai/MedSegDB/resolve/main/Kvasir_Instrument.zip')}
URLS.update({
    'kvasir_seg': ('https://datasets.simula.no/downloads/kvasir-seg.zip',),
    'hyper_kvasir_seg': ('https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-segmented-images.zip', 'https://huggingface.co/datasets/SimulaMet-HOST/HyperKvasir/resolve/main/hyper-kvasir-segmented-images.zip'),
    'isbi2012': ('https://downloads.imagej.net/ISBI-2012-challenge.zip',),
    'cvc_clinicdb': ('https://huggingface.co/datasets/medicalai/MedSegDB/resolve/main/CVC_ClinicDB.zip','https://www.kaggle.com/api/v1/datasets/download/orvile/cvc-clinicdb'),
    'cvc_colondb': ('https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao/view?usp=sharing',),
    'etis': ('https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao/view?usp=sharing',),
    'isic2018': ('https://huggingface.co/datasets/medicalai/MedSegDB/resolve/main/ISIC2018.zip',),
})
from scripts.kaggle.ph2_acquire import ZENODO as PH2_ZENODO, KAGGLE as PH2_KAGGLE
URLS['ph2'] = (PH2_ZENODO, PH2_KAGGLE)
HF_BUS = 'MedOtter/BUS-UCLM'
HF_BUS_PARQUET = 'https://huggingface.co/datasets/MedOtter/BUS-UCLM/resolve/6a03e79e8790e2af214271e74594b95e8b873ffd/data/train-00000-of-00001.parquet'
ISIC_OFFICIAL = 'https://isic-archive.s3.amazonaws.com/challenges/2018/'
ISIC_FILES = ('ISIC2018_Task1-2_Training_Input.zip', 'ISIC2018_Task1_Training_GroundTruth.zip')
STRICT_DATASETS = {'bus_uclm', 'isic2018'}
BUS_RESIZE_ENV = 'BT_BUS_ALLOW_FRAME_RESIZE'


def _bus_frame_resize_enabled():
    return os.environ.get(BUS_RESIZE_ENV) == '1'


def _bus_mismatch_record(sid, image_size, mask):
    return {'sample_id': sid, 'image_size': list(image_size),
            'mask_size': list(mask.size), 'empty_mask': not bool(mask.getbbox()),
            'policy': 'empty_mask_recreate' if not mask.getbbox() else
                      'independent_full_frame_nearest_resize_at_preprocessing'}


def _strict_dirs(root, name):
    if name == 'isic2018':
        dirs = sorted(p for p in root.rglob('*') if p.is_dir())
        inputs = [p for p in dirs if p.name.lower() == 'isic2018_task1-2_training_input']
        masks = [p for p in dirs if p.name.lower() == 'isic2018_task1_training_groundtruth']
        if len(inputs) == len(masks) == 1:
            return KvasirPaths(inputs[0], masks[0])
    return _resolve_image_mask_dirs(root)

def _strict_pairs(dirs, name):
    pattern = {'bus_uclm': r'[a-z]{4}_\d{3}', 'isic2018': r'isic_\d{7}'}.get(name)
    def index(directory, mask):
        result = {}
        for p in sorted(directory.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                continue
            if any(part == '__MACOSX' or part.startswith('.') for part in p.relative_to(directory).parts):
                continue
            if dirs.image_dir == dirs.mask_dir and looks_like_mask_stem(p.stem) != mask:
                continue
            sid = canonical_sample_id(p.stem)
            if pattern and not re.fullmatch(pattern, sid):
                raise ValueError(f'{name}: unexpected sample ID {sid} ({p.name})')
            if sid in result:
                raise ValueError(f'{name}: duplicate {"mask" if mask else "image"} ID {sid}: {result[sid]} and {p}')
            result[sid] = p
        return result
    images, masks = index(dirs.image_dir, False), index(dirs.mask_dir, True)
    if images.keys() != masks.keys():
        raise ValueError(f'{name}: unmatched IDs: missing masks={len(images.keys()-masks.keys())}, missing images={len(masks.keys()-images.keys())}')
    return [(sid, images[sid], masks[sid]) for sid in sorted(images)]


def _binary_mask(path, name):
    if name == 'bus_uclm':
        with Image.open(path) as mask:
            return mask.convert('RGB').point(lambda v: 255 if v else 0).convert('L').point(lambda v: 255 if v else 0)
    return load_binary_mask(path)

def validate(root, name, *, dimension_audit=None):
    dirs = _strict_dirs(root, name) if name in STRICT_DATASETS else _resolve_image_mask_dirs(root)
    if dirs is None: raise ValueError('No image/mask folders')
    pairs = _strict_pairs(dirs, name)
    if len(pairs) != EXPECTED[name]: raise ValueError(f'{name}: expected {EXPECTED[name]} pairs, got {len(pairs)}')
    patients = set(); empty = 0
    for sid, image, mask in pairs:
        with Image.open(image) as im: im.load(); size = im.size
        binary = _binary_mask(mask, name)
        if binary.size != size:
            if name != 'bus_uclm' or (binary.getbbox() and not _bus_frame_resize_enabled()):
                raise ValueError(f'Image/mask dimension mismatch: {sid}: {size} != {binary.size}')
            if dimension_audit is not None:
                dimension_audit.append(_bus_mismatch_record(sid, size, binary))
        if not binary.getbbox():
            empty += 1
            if name == "isic2018": raise ValueError(f"Unexpected empty ISIC lesion mask: {sid}")
        if name == 'bus_uclm':
            if not re.fullmatch(r'[a-z]{4}_\d{3}', sid): raise ValueError(f'Unexpected BUS patient/image ID: {sid}')
            patients.add(sid.split('_')[0])
    if name == 'bus_uclm' and not {'cope','anfo','elco','crci','flka'}.issubset(patients):
        raise ValueError('BUS missing one or more official test patient IDs')
    if name == 'bus_uclm' and (len(patients) != 38 or empty != 419):
        raise ValueError(f'BUS expected 38 patients and 419 empty masks, got {len(patients)}, {empty}')
    return pairs

def find_root(path, name):
    # Try the root, then deterministic candidate directories. Do not swallow the
    # actual validation cause (duplicate IDs, missing masks, invalid dimensions).
    found = _find_dataset_root(path, name)
    candidates = [path] + ([found] if found else []) + sorted(p for p in path.rglob('*') if p.is_dir())
    errors = []
    for candidate in dict.fromkeys(candidates):
        try:
            validate(candidate, name)
            return candidate
        except (ValueError, RuntimeError, OSError) as exc:
            if str(exc) != 'No image/mask folders':
                errors.append(f'{candidate}: {exc}')
    raise ValueError(f'No complete {name} layout in {path}; validation: ' + ' | '.join(errors[:8]))

def unpack(path, target):
    if not zipfile.is_zipfile(path):
        raise ValueError(f'Not a valid ZIP archive: {path}')
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            if (entry.external_attr >> 16) & 0o170000 == 0o120000 or not (target / entry.filename).resolve().is_relative_to(target.resolve()):
                raise ValueError(f'Unsafe ZIP path: {entry.filename!r}')
        required = sum(entry.file_size for entry in z.infolist())
        free = shutil.disk_usage(target).free
        if required > free:
            raise OSError(f'Insufficient disk for ZIP: need {required/1024**3:.2f} GiB, free {free/1024**3:.2f} GiB')
        z.extractall(target)
    return target

def unpack_isbi(path, target):
    """Extract only original labeled TIFF stacks, ignoring unrelated ZIP members.

    Fixed output names avoid path traversal even in archives with unsafe extras.
    Do not accept symlinks, special files, ambiguous stack copies or oversized files.
    A conventional safe ZIP of pre-expanded pairs still uses unpack().
    """
    names = {f'train{sep}{kind}.{ext}': kind for sep in ('-', '_')
             for kind in ('volume', 'labels') for ext in ('tif', 'tiff')}
    with zipfile.ZipFile(path) as z:
        selected = {}
        for entry in z.infolist():
            basename = entry.filename.replace('\\', '/').rsplit('/', 1)[-1].lower()
            kind = names.get(basename)
            if not kind or '__macosx' in entry.filename.lower().split('/'):
                continue
            mode = (entry.external_attr >> 16) & 0o170000
            if entry.is_dir() or mode not in (0, 0o100000):
                raise ValueError(f'ISBI non-regular TIFF member: {entry.filename!r}')
            if kind in selected:
                raise ValueError(f'Ambiguous ISBI {kind} stack: {entry.filename!r}')
            selected[kind] = entry
        if selected:
            if set(selected) != {'volume', 'labels'}:
                raise ValueError('ISBI archive missing labeled TIFF stack')
            target.mkdir(parents=True, exist_ok=True)
            if sum(e.file_size for e in selected.values()) > min(shutil.disk_usage(target).free, 512*1024**2):
                raise ValueError('ISBI TIFF stacks exceed staging size limit')
            for kind, entry in selected.items():
                dest = target / f'train-{kind}.tif'
                with z.open(entry) as src, dest.open('xb') as out:
                    shutil.copyfileobj(src, out)
            return target
    return unpack(path, target)


def unpack_dataset(path, target, name):
    return unpack_isbi(path, target) if name == 'isbi2012' else unpack(path, target)


def _pil(value):
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get('bytes') is not None:
        with Image.open(io.BytesIO(value['bytes'])) as im:
            return im.copy()
    raise ValueError('Expected an embedded image, not an external path')

def write_bus_rows(rows, target):
    (target/'images').mkdir(parents=True); (target/'masks').mkdir()
    classes = Counter(); seen = set()
    for row in rows:
        sid = canonical_sample_id(row['image_id'])
        label = str(row['class_label']).lower()
        if not re.fullmatch(r'[a-z]{4}_\d{3}', sid) or sid in seen or sid.split('_')[0] != str(row['patient_id']).lower():
            raise ValueError(f'Invalid/duplicate patient/image ID: {sid}')
        seen.add(sid); classes[label] += 1
        image = _pil(row['image']).convert('RGB')
        mask = _pil(row['mask'])
        # Mirror already supplies binary L masks; original colored masks need
        # non-black foreground conversion, not luminance thresholding.
        if mask.mode in {'RGB', 'RGBA', 'P'}:
            mask = mask.convert('RGB')
            mask = mask.point(lambda v: 255 if v else 0).convert('L').point(lambda v: 255 if v else 0)
        else:
            mask = mask.convert('L').point(lambda v: 255 if v else 0)
        # A genuinely empty normal mask has no spatial geometry to distort.
        if label == 'normal' and not mask.getbbox() and image.size != mask.size:
            print('[BUS EMPTY MASK SIZE]', sid, mask.size, '->', image.size, flush=True)
            mask = Image.new('L', image.size, 0)
        if (image.size != mask.size and not _bus_frame_resize_enabled()) or (not bool(mask.getbbox())) != (label == 'normal'):
            raise ValueError(f'BUS mask/label/dimension mismatch: {sid}, {label}')
        image.save(target/'images'/f'{sid}.png')
        mask.save(target/'masks'/f'{sid}.png')
    if classes != {'normal':419,'benign':174,'malignant':90}:
        raise ValueError(f'Unexpected BUS classes: {classes}')
    return target

def hf_bus(target):
    from datasets import load_dataset
    return write_bus_rows(load_dataset(HF_BUS, split='train', revision='6a03e79e8790e2af214271e74594b95e8b873ffd'), target)

def parquet_bus(source, target, tmp):
    import pyarrow.parquet as pq
    path = _maybe_download(source, tmp/'bus.parquet', verify=True)
    with path.open('rb') as f:
        if f.read(4) != b'PAR1': raise ValueError('Downloaded BUS file is not Parquet')
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows != EXPECTED['bus_uclm']:
        raise ValueError(f'Unexpected Parquet row count: {pf.metadata.num_rows}')
    rows = (row for batch in pf.iter_batches(batch_size=16, columns=['image','mask','image_id','patient_id','class_label']) for row in batch.to_pylist())
    return write_bus_rows(rows, target)

def resolve_nested(root, name, tmp):
    if name == 'isbi2012':
        stacks = _find_isbi2012_stacks(root)
        if stacks:
            out = tmp/'isbi_slices'
            _expand_isbi2012_stacks(*stacks, out)
            return find_root(out, name)
    try:
        return find_root(root, name)
    except ValueError as initial:
        errors = [str(initial)]
    # Copy/extract only ZIPs, each in a separate directory; do not alter input.
    archives = sorted(root.rglob('*.zip'))
    extracted = tmp/'nested'
    for depth in range(3):
        if not archives: break
        next_archives = []
        for i, archive in enumerate(archives):
            try:
                out = unpack_dataset(archive, extracted/f'{depth}_{i}', name)
                next_archives.extend(sorted(out.rglob('*.zip')))
            except (ValueError, OSError, zipfile.BadZipFile) as exc:
                errors.append(f'{archive.name}: {exc}')
        try:
            if name == 'isbi2012':
                stacks = _find_isbi2012_stacks(extracted)
                if stacks:
                    out = tmp/'isbi_slices'
                    _expand_isbi2012_stacks(*stacks, out)
                    return find_root(out, name)
            return find_root(extracted, name)
        except ValueError as exc:
            errors.append(str(exc))
        archives = next_archives
    raise ValueError(' | '.join(errors))

def _stage_file(source, dest, tmp):
    # Link only temporary extraction files; external input remains read-only.
    if source.resolve().is_relative_to(tmp.resolve()):
        try:
            os.link(source, dest)
            return
        except OSError: pass
    shutil.copy2(source, dest)

def cached_isic_archive(url, archive_dir):
    archive_dir.mkdir(parents=True, exist_ok=True)
    dest = archive_dir / url.rsplit('/', 1)[-1]
    if dest.exists() and not zipfile.is_zipfile(dest): dest.unlink()
    if not dest.exists(): _maybe_download(url, dest, verify=True)
    if not zipfile.is_zipfile(dest):
        dest.unlink(missing_ok=True)
        raise ValueError(f'Invalid official ISIC ZIP: {url}')
    return dest


def acquire(name, cache):
    if name=='ph2':
        from scripts.kaggle.ph2_acquire import acquire_ph2
        return acquire_ph2(cache,_maybe_download,unpack)
    final = cache/name; receipt = cache/(name+'.json')
    cache.mkdir(parents=True, exist_ok=True)
    if final.is_dir() and receipt.is_file():
        try:
            metadata = json.loads(receipt.read_text())
            if metadata.get('validation_version') != 4: raise ValueError('Old validation receipt')
            if name == 'bus_uclm' and metadata.get('bus_frame_resize_enabled') != _bus_frame_resize_enabled():
                raise ValueError('BUS geometry policy changed')
            validate(final,name); metadata['path'] = str(final); return metadata
        except Exception: shutil.rmtree(final); receipt.unlink(missing_ok=True)
    sources = []
    local = Path('/kaggle/input')
    if local.is_dir():
        # Support Kaggle's owner/dataset nested input layout as well.
        for p in sorted(list(local.iterdir()) + [q for d in local.iterdir() if d.is_dir() for q in d.iterdir()]):
            key = re.sub(r'[^a-z0-9]','',p.name.lower())
            tokens={'kvasir_seg':('kvasirseg',), 'hyper_kvasir_seg':('hyperkvasir',), 'isbi2012':('isbi2012',), 'kvasir_instrument':('kvasirinstrument',), 'bus_uclm':('busuclm',),
                    'cvc_clinicdb':('cvcclinicdb','clinicdb'), 'cvc_colondb':('cvccolondb','colondb'),
                    'etis':('etis',), 'isic2018':('isic2018',)}[name]
            if name == 'kvasir_seg' and 'hyper' in key: continue
            if any(t in key for t in tokens):
                sources.append(('kaggle_input', str(p)))
    explicit = os.environ.get('BT_ACQUIRE_'+name.upper()+'_SOURCE')
    if explicit: sources.insert(0, ('local_source', explicit))
    if name == 'bus_uclm': sources += [('hf_parquet', HF_BUS_PARQUET), ('hf_dataset', HF_BUS), ('https_zip','https://www.kaggle.com/api/v1/datasets/download/'+KAGGLE[name]), ('kagglehub', KAGGLE[name])]
    elif name == 'isic2018':
        sources += [('isic_official_pair', ISIC_OFFICIAL), ('https_zip', 'https://www.kaggle.com/api/v1/datasets/download/tschandl/isic2018-challenge-task1-data-segmentation')]
        # MedSegDB is much smaller than the official archives and may be
        # preprocessed. Require explicit consent; never silently change inputs.
        if os.environ.get('BT_ALLOW_ISIC_MEDSEGDB') == '1':
            sources += [('https_zip', u) for u in URLS[name]]
    elif name in {'kvasir_seg','hyper_kvasir_seg','isbi2012'}:
        sources += [('https_zip', u) for u in URLS[name]]
        if name in KAGGLE:
            sources += [('https_zip','https://www.kaggle.com/api/v1/datasets/download/'+KAGGLE[name]), ('kagglehub', KAGGLE[name])]
    elif name == 'kvasir_instrument': sources += [('kagglehub', KAGGLE[name])] + [('https_zip', u) for u in URLS[name]] + [('https_zip','https://www.kaggle.com/api/v1/datasets/download/'+KAGGLE[name])]
    else:
        if name in KAGGLE:
            sources += [('https_zip','https://www.kaggle.com/api/v1/datasets/download/'+KAGGLE[name])]
        sources += [('https_zip', u) for u in URLS.get(name,())]
        if name in KAGGLE: sources += [('kagglehub', KAGGLE[name])]

    errors = []
    for kind, source in sources:
        print('[ACQUIRE]',name,kind,source,flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=cache) as td:
                tmp = Path(td)
                if kind == 'hf_parquet': root = parquet_bus(source, tmp/'hf', tmp)
                elif kind == 'hf_dataset': root = hf_bus(tmp/'hf')
                elif kind == 'kagglehub':
                    import kagglehub
                    root = Path(kagglehub.dataset_download(source))
                elif kind == 'isic_official_pair':
                    root=tmp/'isic'; root.mkdir()
                    for filename in ISIC_FILES:
                        archive = cached_isic_archive(source+filename, cache/'official_isic_archives')
                        try: unpack(archive, root)
                        except zipfile.BadZipFile:
                            archive.unlink(missing_ok=True)
                            raise
                elif kind == 'https_zip': root = unpack_dataset(_maybe_download(source,tmp/'source.zip',verify=True),tmp/'extracted',name)
                else:
                    root = Path(source)
                    if root.is_file(): root = unpack_dataset(root, tmp/'local_extract',name)
                root = resolve_nested(root, name, tmp)
                dimension_audit = []
                pairs = validate(root,name,dimension_audit=dimension_audit)
                if dimension_audit:
                    for item in dimension_audit:
                        print('[BUS GEOMETRY AUDIT]', json.dumps(item), flush=True)
                staged = tmp/'canonical'; (staged/'images').mkdir(parents=True); (staged/'masks').mkdir()
                for sid, image, mask in pairs:
                    _stage_file(image,staged/'images'/f'{sid}{image.suffix.lower()}',tmp)
                    if name == 'bus_uclm':
                        with Image.open(image) as im: size = im.size
                        binary = _binary_mask(mask, name)
                        if binary.size != size and not binary.getbbox():
                            print('[BUS EMPTY MASK SIZE]', sid, binary.size, '->', size, flush=True)
                            binary = Image.new('L',size,0)
                        binary.save(staged/'masks'/f'{sid}.png')
                        continue
                    _stage_file(mask,staged/'masks'/f'{sid}{mask.suffix.lower()}',tmp)
                validate(staged,name)
                if final.exists(): shutil.rmtree(final)
                staged.rename(final)
                result = {'source':kind,'location':source,'path':str(final),'pairs':len(pairs),'failed_sources':errors,'validation_version':4}
                if name == 'bus_uclm':
                    result.update(bus_frame_resize_enabled=_bus_frame_resize_enabled(),
                                  bus_dimension_audit=dimension_audit,
                                  bus_geometry_warning='Nonempty mismatches require overlay verification before publication.' if any(not x['empty_mask'] for x in dimension_audit) else None)
                receipt.write_text(json.dumps(result,indent=2))
                if name == 'isic2018': shutil.rmtree(cache/'official_isic_archives', ignore_errors=True)
                return result
        except Exception as e:
            errors.append(f'{kind} {source}: {e}'); print('[ACQUIRE FAILED]',errors[-1],flush=True)
    raise RuntimeError('All original-dataset sources failed: '+' | '.join(errors))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=EXPECTED,required=True); p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args(); print(json.dumps(acquire(a.dataset,a.cache)),flush=True)
if __name__=='__main__': main()
