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
    donor = tmp_path / 'nets' / 'Transim'
    donor.mkdir()
    (donor / 'network.py').write_text('from torch import nn\nclass CBA(nn.Module):\n    def __init__(self, in_planes, out_planes, kernel=3, stride=1):\n        super().__init__()\n        self.layer = nn.Conv2d(in_planes, out_planes, kernel, stride, kernel//2)\n    def forward(self, x): return self.layer(x)\n')
    (folder / 'TSFormer.py').write_text('from nets.TSFormer.segformer import *\nfrom nets.BuildRT import CBA\nclass TLGFormer: pass\n')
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


def test_buildrt_uses_original_class(checkout):
    import torch
    before = digest(checkout)
    mod = _import_afdseg(checkout)
    donor = sys.modules['nets.Transim.network']
    assert mod.CBA is donor.CBA
    assert sys.modules['nets.BuildRT'].CBA is donor.CBA
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    y = mod.CBA(in_planes=3, out_planes=4)(x)
    assert y.shape == (2, 4, 8, 8)
    y.mean().backward()
    assert x.grad is not None
    assert _import_afdseg(checkout) is mod
    assert digest(checkout) == before


def test_real_buildrt_is_preferred(checkout):
    (checkout / 'nets' / 'BuildRT.py').write_text('class CBA: pass\n')
    mod = _import_afdseg(checkout)
    assert mod.CBA.__module__ == 'nets.BuildRT'
    assert 'nets.Transim.network' not in sys.modules


def test_donor_missing_dependency_propagates(checkout):
    (checkout / 'nets' / 'Transim' / 'network.py').write_text('import absent_cba_dependency\n')
    with pytest.raises(ModuleNotFoundError, match='absent_cba_dependency'):
        _import_afdseg(checkout)
    assert 'nets.BuildRT' not in sys.modules


def test_buildrt_collision(checkout, monkeypatch):
    import types
    foreign = types.ModuleType('nets.BuildRT')
    foreign.__file__ = str(checkout.parent / 'foreign' / 'BuildRT.py')
    monkeypatch.setitem(sys.modules, 'nets.BuildRT', foreign)
    with pytest.raises(RuntimeError, match='Upstream module collision'):
        _import_afdseg(checkout)


def test_model_preflight_blocks_only_failed_model(tmp_path, monkeypatch):
    from scripts.kaggle import pending417
    rows = [dict(id='afd1', model='afdseg', dataset='kvasir_seg', experiment_number='364'),
            dict(id='afd2', model='afdseg', dataset='kvasir_seg', experiment_number='365'),
            dict(id='trans1', model='transunet', dataset='kvasir_seg', experiment_number='385')]
    calls = []
    def profile(row, *args):
        calls.append(row['id'])
        if row['model'] == 'afdseg':
            raise RuntimeError('shared import error')
    monkeypatch.setattr(pending417, 'profile_configuration', profile)
    blocked = {}
    pending417.preflight_models(rows, tmp_path, 0, {'afdseg': None, 'transunet': None}, blocked)
    assert calls == ['afd1', 'trans1']
    assert set(blocked) == {'afdseg'}
    assert 'shared import error' in blocked['afdseg']


def test_missing_unused_sample_import(checkout):
    import torch
    donor = checkout / 'nets' / 'Transim' / 'network.py'
    donor.write_text('from nets.Transim.sample import CSDN_Tem, \\\n    CSDN_Temd, Hist_adjust\n' + donor.read_text() +
                     '\nclass LowFR(nn.Module):\n    def forward(self, x): return x\n'
                     '\nclass DF(nn.Module):\n    def forward(self, x): return x\n')
    # Both branches must import the same actual author module, not a CBA-only stub.
    tsformer = checkout / 'nets' / 'FHNet' / 'TSFormer.py'
    tsformer.write_text(tsformer.read_text() + '\nfrom nets.Transim.network import LowFR, DF\n')
    before = digest(checkout)
    mod = _import_afdseg(checkout)
    original = sys.modules['nets.Transim.network']
    assert mod.CBA is original.CBA
    assert mod.LowFR is original.LowFR and mod.DF is original.DF
    assert 'nets.Transim.sample' not in sys.modules
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    mod.CBA(3, 4)(x).mean().backward()
    assert x.grad is not None
    assert _import_afdseg(checkout) is mod
    assert digest(checkout) == before


def test_missing_sample_used_is_not_bypassed(checkout):
    donor = checkout / 'nets' / 'Transim' / 'network.py'
    donor.write_text('from nets.Transim.sample import CSDN_Tem, CSDN_Temd, Hist_adjust\n'
                     + donor.read_text() + '\ndef needs_sample(x): return Hist_adjust(x)\n')
    with pytest.raises(ImportError, match='Cannot safely omit'):
        _import_afdseg(checkout)
    assert 'nets.Transim.network' not in sys.modules
    assert 'nets.BuildRT' not in sys.modules


def test_missing_sample_with_real_buildrt(checkout):
    (checkout / 'nets' / 'BuildRT.py').write_text('class CBA: pass\n')
    donor = checkout / 'nets' / 'Transim' / 'network.py'
    donor.write_text('from nets.Transim.sample import CSDN_Tem, CSDN_Temd, Hist_adjust\n' + donor.read_text())
    tsformer = checkout / 'nets' / 'FHNet' / 'TSFormer.py'
    tsformer.write_text(tsformer.read_text() + '\nimport nets.Transim.network\n')
    mod = _import_afdseg(checkout)
    assert mod.CBA.__module__ == 'nets.BuildRT'
    assert 'nets.Transim.network' in sys.modules


def test_reconstructed_resnet_stage_contract():
    import torch
    from src.models.official.afdseg import _resnet50_stages
    stages = _resnet50_stages(None)
    assert len(stages) == 5
    x = torch.zeros(1, 3, 64, 64)
    expected = [(64,32), (256,16), (512,8), (1024,4), (2048,2)]
    with torch.no_grad():
        for layer, (c, side) in zip(stages, expected):
            x = layer.eval()(x)
            assert tuple(x.shape) == (1,c,side,side)
    with pytest.raises(ValueError, match='random initialization'):
        _resnet50_stages('nonexistent_weights.pt')


def test_legacy_cba_argument_translation(checkout):
    import torch
    from src.models.official.afdseg import _legacy_cba
    _import_afdseg(checkout)
    donor = sys.modules['nets.Transim.network'].CBA
    conv = _legacy_cba(donor)(k=3,c=5,outc=7,p=1)
    assert isinstance(conv, donor)
    x = torch.randn(2,5,8,8,requires_grad=True)
    y = conv(x)
    assert tuple(y.shape) == (2,7,8,8)
    y.mean().backward()
    assert x.grad is not None
    with pytest.raises(ValueError, match='padding'):
        _legacy_cba(donor)(k=3,c=5,outc=7,p=0)


def test_unknown_backbone_source_rejected(checkout):
    folder = checkout / 'nets' / 'FHNet'
    (folder / '_seg.py').write_text('from nets.backbone import resnet50\n')
    target = folder / 'TSFormer.py'
    target.write_text(target.read_text() + '\nfrom nets.FHNet import _seg\n')
    with pytest.raises(ImportError, match='Unknown AFD-Seg source'):
        _import_afdseg(checkout)
    assert 'nets.backbone' not in sys.modules


def test_real_backbone_module_preferred(checkout):
    (checkout / 'nets/backbone.py').write_text('def resnet50(): return 50\n')
    target = checkout / 'nets/FHNet/TSFormer.py'
    target.write_text(target.read_text()+'\nfrom nets.backbone import resnet50\n')
    mod = _import_afdseg(checkout)
    assert mod.resnet50.__module__ == 'nets.backbone'
