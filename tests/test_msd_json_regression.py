"""Regression for the AUTO411 MRI acquisition failure; no network/GPU needed."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.kaggle.acquire_msd import acquire
from scripts.kaggle.results_export import write_evidence_json


def test_strict_json_numpy(tmp_path):
    out = tmp_path / 'receipt.json'
    write_evidence_json(out, {'spacing': [np.float32(0.625), np.float64(3.5)],
                              'count': np.int64(32), 'valid': np.bool_(True),
                              'array': np.array([1, 2], dtype=np.int32)})
    assert json.loads(out.read_text()) == {'spacing': [0.625, 3.5], 'count': 32,
                                           'valid': True, 'array': [1, 2]}
    old = out.read_bytes()
    for invalid in (np.float32(np.nan), np.float32(np.inf), np.array([np.nan]), object()):
        with pytest.raises((ValueError, TypeError)):
            write_evidence_json(out, {'bad': invalid})
        assert out.read_bytes() == old
        assert not out.with_suffix('.tmp').exists()


def _fixture(tmp_path, save):
    root = tmp_path / 'Task05_Prostate'
    (root / 'imagesTr').mkdir(parents=True)
    (root / 'labelsTr').mkdir()
    training = []
    for i in range(32):
        image = f'imagesTr/prostate_{i:02}.nii.gz'
        label = f'labelsTr/prostate_{i:02}.nii.gz'
        save(root / image, root / label, i)
        training.append({'image': './' + image, 'label': './' + label})
    (root / 'dataset.json').write_text(json.dumps({'training': training}))
    return root


def _assert_split(split, tmp_path):
    assert {k: len(v) for k, v in split.items()} == {'train': 22, 'val': 5, 'test': 5}
    rows = [row for part in split.values() for row in part]
    assert len({r['id'] for r in rows}) == 32
    for row in rows:
        assert row['spacing_dhw'] == [3.5, 0.75, 0.625]
        assert all(type(v) is float for v in row['spacing_dhw'])
    # This specifically catches the original bug even with a plain strict encoder.
    json.dumps(split, allow_nan=False)
    output = tmp_path / 'split.json'
    write_evidence_json(output, split)
    assert json.loads(output.read_text()) == split


def test_acquisition_numpy_header(tmp_path, monkeypatch):
    """Exercise actual acquisition logic with a faithful NumPy header double."""
    def save(ip, mp, i):
        ip.write_bytes(f'image-{i}'.encode())
        mp.write_bytes(f'mask-{i}'.encode())
    root = _fixture(tmp_path, save)
    header = SimpleNamespace(get_zooms=lambda: tuple(np.array([.625, .75, 3.5, 1], dtype=np.float32)),
                             get_xyzt_units=lambda: ('mm', 'unknown'))
    def load(path):
        is_image = 'imagesTr' in path
        data = np.ones((4, 5, 6, 2) if is_image else (4, 5, 6), dtype=np.float32)
        return SimpleNamespace(shape=data.shape, affine=np.eye(4), header=header, dataobj=data)
    monkeypatch.setitem(sys.modules, 'nibabel', SimpleNamespace(load=load))
    split = acquire('msd_prostate', tmp_path / 'cache', root)
    _assert_split(split, tmp_path)
    assert split == acquire('msd_prostate', tmp_path / 'cache', root)


def test_real_nifti_acquisition(tmp_path):
    """Use real NIfTI files when nibabel is installed (included on Kaggle)."""
    nib = pytest.importorskip('nibabel')
    affine = np.diag([.625, .75, 3.5, 1.])
    def save(ip, mp, i):
        image = np.full((4, 5, 6, 2), i, dtype=np.float32)
        mask = np.zeros((4, 5, 6), dtype=np.uint8)
        mask[1:3, 1:4, 1:4] = 2
        for path, data in ((ip, image), (mp, mask)):
            obj = nib.Nifti1Image(data, affine)
            obj.header.set_xyzt_units('mm')
            nib.save(obj, str(path))
    root = _fixture(tmp_path, save)
    _assert_split(acquire('msd_prostate', tmp_path / 'cache', root), tmp_path)
