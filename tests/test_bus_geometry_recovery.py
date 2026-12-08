import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from scripts.kaggle import auto_acquire as a
from test_dataset_acquisition_repair import bus_rows


def test_bus_nonempty_mismatch_opt_in_and_audit(tmp_path, monkeypatch):
    rows = list(bus_rows())
    # Simulate the exact dimension discrepancy in the uploaded Kaggle log.
    buf = io.BytesIO()
    Image.new('RGB', (790, 468), (20, 30, 40)).save(buf, format='PNG')
    rows[419]['image'] = {'bytes': buf.getvalue()}
    mask = Image.new('L', (856, 606))
    mask.paste(255, (200, 100, 500, 400))
    buf = io.BytesIO(); mask.save(buf, format='PNG')
    rows[419]['mask'] = {'bytes': buf.getvalue()}
    monkeypatch.delenv(a.BUS_RESIZE_ENV, raising=False)
    with pytest.raises(ValueError, match='mask/label/dimension'):
        a.write_bus_rows(rows, tmp_path/'strict')
    monkeypatch.setenv(a.BUS_RESIZE_ENV, '1')
    source = a.write_bus_rows(rows, tmp_path/'source')
    monkeypatch.setenv('BT_ACQUIRE_BUS_UCLM_SOURCE', str(source))
    receipt = a.acquire('bus_uclm', tmp_path/'cache')
    assert receipt['pairs'] == 683
    assert receipt['bus_frame_resize_enabled'] is True
    assert len(receipt['bus_dimension_audit']) == 1
    item = receipt['bus_dimension_audit'][0]
    assert item['image_size'] == [790, 468] and item['mask_size'] == [856, 606]
    assert not item['empty_mask'] and receipt['bus_geometry_warning']
    assert a.acquire('bus_uclm', tmp_path/'cache')['bus_dimension_audit'] == [item]
    root = Path(receipt['path'])
    from scripts.prepare_kvasir_seg import _resize_pair
    sid = item['sample_id']
    _resize_pair(root/'images'/f'{sid}.png', root/'masks'/f'{sid}.png',
                 tmp_path/'image.png', tmp_path/'mask.png', 352)
    with Image.open(tmp_path/'mask.png') as out:
        assert out.size == (352, 352) and out.getextrema() == (0, 255) and len(out.getcolors(256)) == 2
    monkeypatch.delenv(a.BUS_RESIZE_ENV)
    with pytest.raises(ValueError, match='dimension mismatch'):
        a.validate(root, 'bus_uclm')


def test_acquisition_failure_preserves_first_unfinished(tmp_path, monkeypatch):
    monkeypatch.setenv('BT_KAGGLE_WORKDIR', str(tmp_path))
    monkeypatch.delenv('BT_AUTO_EXCLUDE_DATASETS', raising=False)
    monkeypatch.delenv('BT_KAGGLE_TEST_EPOCHS', raising=False)
    monkeypatch.setattr(sys, 'argv', ['runner', '--scope', 'AUTO', '--rerun-proposal',
                                   '--one-based', '--start-index', '94', '--end-experiment', '105'])
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('runner_bus_retry', root/'scripts/kaggle/multi_t4_runner.py')
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, 'install_code', lambda: None)
    monkeypatch.setattr(runner, 'baseline_gate', lambda: None)
    monkeypatch.setattr(runner, 'hard_check', lambda **kwargs: None)
    monkeypatch.setattr(runner.shutil, 'disk_usage', lambda p: SimpleNamespace(free=100*1024**3))
    def fail():
        raise RuntimeError('simulated data acquisition failure')
    monkeypatch.setattr(runner, 'setup_datasets', fail)
    with pytest.raises(SystemExit) as exc:
        runner.run_multi_session()
    assert exc.value.code == 1
    state = json.loads((tmp_path/'BT_UNET_NEXT_AUTO.json').read_text())
    assert state['next_experiment_number'] == 94
    assert state['successful_count_this_session'] == state['skipped_count_this_session'] == 0
    assert (tmp_path/'BT_UNET_PLAN_AUTO.csv').read_bytes() == (root/'BT_UNET_PLAN_AUTO_324.csv').read_bytes()
