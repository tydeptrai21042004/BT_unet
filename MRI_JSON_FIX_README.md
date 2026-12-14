# AUTO411 MRI acquisition fix

Apply this patch at the root of `tydeptrai21042004/BT_unet`, keeping the folder paths in the ZIP. Commit and push the four changed/added code files and this README. The manifest, frozen historical results, models, datasets, splits, loss, optimizer, and epoch budgets are unchanged.

## Cause and repair

NIfTI header voxel spacing may be NumPy float32. The acquisition receipt used `list(spacing[::-1])`, preserving NumPy scalar types and causing strict JSON serialization to fail before training. Acquisition now converts each spacing component to native Python float, retaining D/H/W order. The shared evidence writer also converts supported NumPy scalars/arrays and still rejects NaN, infinity and unsupported objects. Validation occurs before writing the temporary file.

## Kaggle

Enable internet and GPU T4 x2. Copy the entire updated `KAGGLE_AUTO417_CELL.py` into one notebook cell (or use the short clone/execute cell provided with the patch). Defaults: experiments 412–417, two workers, 11.5-hour session budget with 20-minute export reserve. No manual dataset, pretrained checkpoint or previous result required for fresh runs. Change `RANGES` to select other pending entries (e.g., `364-366`, `385-387`, or `364-405,412-417`). The last option schedules all 48 but is not expected to finish within one session. IDs 406–411 are excluded. Existing historical 363 rows remain frozen.

The cell auto-downloads selected datasets using the repository's existing acquisition pipeline, executes the existing AUTO411 scheduler, and exports compact numerical results and logs, plus per-run recovery ZIPs if disk and time permit. Save the metadata/result ZIP and complete experiment evidence separately between independent Kaggle sessions; the compact ZIP alone cannot be used as a full recovery archive. Optional recovery import requires the exact repository commit and manifest and compatible paths. Upstream commits can be pinned in the full cell for the 2D baseline runs. A new repository commit uses a separate workspace rather than overwriting previous results.

## Local verification

`python -m pytest -q tests/test_msd_json_regression.py tests/test_extension417.py`: 11 passed, 1 skipped (real NIfTI fixture; nibabel absent in local environment). The Kaggle cell installs nibabel and explicitly checks it before running the regression tests. The NumPy header double exercises the real acquisition function, all 32 distinct patients, deterministic 22/5/5 split, and strict JSON roundtrip. Syntax compilation and plan-only checks passed for 412–417 and all 48 new IDs. The original and patched manifest/frozen CSV are byte-identical. No live dataset download, real Kaggle GPU training or runtime benchmark was executed locally.
