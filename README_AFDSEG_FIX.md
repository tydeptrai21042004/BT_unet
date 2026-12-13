# BT U-Net AUTO411 — AFD-Seg import repair

Extract this archive into the root of the existing BT_unet repository and overwrite the adapter. Commit and push the two Python files. The experiment manifest, historical results, models other than AFD-Seg, training settings, datasets, and seeds are unchanged.

## Fix

The upstream revision `10354fb72c59717da1e520100f0412cf1b14a6f5` imports `nets.TSFormer.segformer` from `nets/FHNet/TSFormer.py`, while the original SegFormer source is under `nets/FHNet/segformer.py`. The adapter resolves that mismatch with in-memory aliases only when the old import is missing. It verifies module origins, preserves the upstream Git checkout, and propagates unrelated dependency errors. No substitute model or new trainable layers are introduced.

## Run

Use the existing Kaggle AUTO411 cell with `FIRST_EXPERIMENT = 364`, `LAST_EXPERIMENT = 366`, `PLAN_ONLY = False`, and `PREFLIGHT_ONLY = False`. Enable Internet and GPU T4 x2. For exact upstream reproducibility, replace the empty value following `--afdseg-commit` in the cell with the full SHA above. The existing runner automatically acquires Kvasir-SEG and profiles a real minibatch before training. A new BT_unet commit creates a new local working directory in that cell. Preserve any earlier result archives.

## Verification

`python -m pytest -q tests/test_afdseg_import_compat.py tests/test_extension417.py` — 13 passed in the CPU environment. The import regression tests use a synthetic package layout and verify alias resolution, repeated import, source-file integrity, a correct legacy layout, propagation of missing dependencies, and collision rejection. Actual upstream GPU training was not executed: the environment has no CUDA and cannot clone GitHub. This is a targeted import repair, not an end-to-end AFD-Seg certification.

## Baseline fidelity

The public upstream revision also contains identity implementations of `LowFR`, `DF`, and `MixFreFeature`; these are deliberately not altered. Even if the GPU profile passes, results from this public checkout do not establish faithful reproduction of the published AFD-Seg method. Obtain complete author source or explicitly distinguish the controlled public-code variant before using it as the published baseline. Other upstream dependencies may still be missing; do not fabricate replacements.
