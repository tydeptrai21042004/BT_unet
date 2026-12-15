# AUTO417 — AFD-Seg import compatibility patch

Base: BT_unet commit 0adc6200b198a5db0f5234c94d46b9f0ebda8c8f.

Extract this ZIP at the root of the existing repository, replace the four matching files, then commit/push to GitHub. Do not upload the ZIP itself as a substitute for replacing the files. The outer notebook cell from the supplied Markdown remains unchanged. It clones GitHub and executes the updated repository entrypoint KAGGLE_AUTO417_CELL.py. Keep SESSION=1 for IDs 364–384; run SESSION=2 for IDs 385–405 in a separate session as previously planned.

## Changes
- Resolve the missing nets.BuildRT.CBA import using the author's own nets.Transim.network.CBA class (no fake network, no modification of the upstream checkout). Existing real BuildRT modules are preferred. Reject unrelated missing dependencies and module collisions.
- Pin AFD-Seg to the same upstream SHA as the reported failed run: 10354fb72c59717da1e520100f0412cf1b14a6f5. Source references: https://github.com/promisedong/AFDSeg/blob/10354fb72c59717da1e520100f0412cf1b14a6f5/nets/FHNet/TSFormer.py and https://github.com/promisedong/AFDSeg/blob/10354fb72c59717da1e520100f0412cf1b14a6f5/nets/Transim/network.py.
- Run the AFD-Seg compatibility tests in addition to the existing MRI tests. Require one real GPU minibatch profile per selected 2D model before parallel scheduling. The first successful profile is reused; all other runs still profile their own data. A failed model-level profile defers its pending jobs, records blocked.json, and preserves other models. Batch-size OOM retry is unchanged; stale profiling logs are preserved separately.
- Export diagnostics before propagating nonzero exit status or incomplete selected IDs to the unchanged notebook.

## Preserved
411 active manifest entries, historical363.csv, IDs, seeds, epochs, datasets, model registry, training/evaluation code, output layout and 11.5-hour notebook guard. Neither removed CT IDs 406–411 nor excluded MRI IDs 412–417 are added to the notebook selection. No checkpoint input required.

## Local verification
20 pytest tests passed, 1 skipped (nibabel is absent in this CPU environment; Kaggle installs and requires it). Four changed Python files compile. Six exit-status cases passed. Manifest and historical CSV match the original archive byte-for-byte. The AFD-Seg compatibility tests use synthetic import fixtures, not the real upstream model. Actual upstream checkout could not be cloned in this environment (no network DNS); real 352x352 GPU forward/backward, batch-4 inference, training and timing are not locally verified. Kaggle preflight performs these runtime checks before scheduling training. No guarantee that all 21 runs fit 11.5 hours. The author public code includes identity frequency modules and this patch does not claim faithful reproduction of the published AFD-Seg method.

## Expected logs
[AFDSEG COMPAT] nets.BuildRT.CBA -> nets.Transim.network.CBA
[MODEL PREFLIGHT PASSED] afdseg 364
If the real model fails validation, inspect blocked.json and the first experiment's profile_b*.log. A nonzero outer exit code is expected for incomplete sessions; exported logs/results remain available. A success requires all selected IDs in session summary and corresponding valid completion records.
