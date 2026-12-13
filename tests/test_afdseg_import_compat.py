"""Import-only regression tests; these are not real AFD-Seg training tests."""
import hashlib
import sys
from pathlib import Path

import pytest

from src.models.official.afdseg import _import_afdseg


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    # Isolate generic author package names from all other tests.
    previous = {k: v for k, v in sys.modules.items() if k == 'nets' or k.startswith('nets.')}
    for name in previous:
        sys.modules.pop(name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    folder = tmp_path / 'nets' / 'FHNet'
    folder.mkdir(parents=True)
    (folder / 'segformer.py').write_text('class TransformerBlock: pass\n')
    (folder / 'TSFormer.py').write_text('from nets.TSFormer.segformer import *\nclass TLGFormer: pass\n')
    try:
        yield tmp_path
    finally:
        for name in list(sys.modules):
            if name == 'nets' or name.startswith('nets.'):
                sys.modules.pop(name)
        sys.modules.update(previous)


def digest(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*.py')}


def test_original_layout_alias(checkout):
    before = digest(checkout)
    mod = _import_afdseg(checkout)
    assert mod.TransformerBlock is sys.modules['nets.FHNet.segformer'].TransformerBlock
    assert sys.modules['nets.TSFormer.segformer'] is sys.modules['nets.FHNet.segformer']
    assert _import_afdseg(checkout) is mod
    assert digest(checkout) == before


def test_existing_correct_layout(checkout):
    folder = checkout / 'nets' / 'TSFormer'
    folder.mkdir()
    (folder / 'segformer.py').write_text('class TransformerBlock: pass\n')
    mod = _import_afdseg(checkout)
    assert mod.TransformerBlock.__module__ == 'nets.TSFormer.segformer'
    assert 'nets.FHNet.segformer' not in sys.modules


def test_unrelated_missing_dependency_propagates(checkout):
    (checkout / 'nets' / 'FHNet' / 'segformer.py').write_text('import absent_afdseg_test_dependency\n')
    with pytest.raises(ModuleNotFoundError, match='absent_afdseg_test_dependency'):
        _import_afdseg(checkout)
    assert 'nets.TSFormer.segformer' not in sys.modules


def test_collision_detected(checkout, monkeypatch):
    import types
    foreign = types.ModuleType('nets')
    foreign.__file__ = str(checkout.parent / 'foreign' / 'nets.py')
    monkeypatch.setitem(sys.modules, 'nets', foreign)
    with pytest.raises(RuntimeError, match='Upstream module collision'):
        _import_afdseg(checkout)
