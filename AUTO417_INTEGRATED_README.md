# AUTO-417 integrated extension (apply to the original repository)

Apply the ZIP to the root of the repository supplied as `BT_unet-main(20261213-043238).zip`. It contains only changed/new files. This replaces the earlier *additive* patch design: do not use the old `auto417/` package or its entrypoint. It is not necessary to delete historical outputs. If you already installed the additive patch, use a clean copy of the supplied original repository plus this patch; do not combine the two AUTO417 code versions or resume across them.

## Preservation

- Original AUTO-402 manifest and historical IDs 1–363 are unchanged. `configs/auto417/historical363.csv` is the frozen exact numerical snapshot from the supplied complete manuscript (363 rows; 4,284 recorded cells). Its SHA-256 and the original AUTO-402 manifest SHA-256 are checked by `extension417.plan()`.
- New manifest includes 54 new jobs; 364–384 AFD-Seg, 385–405 TransUNet, 406–417 native 3D. The old PH2 IDs must never be imported by number. AUTO417 accepts only IDs 364–417 and new outputs live in `BT_UNET_AUTO417`.
- Existing 2D model files, old fair configs, loss, train/validation/test metrics, and original manifests are unchanged. The changes to the registry, training entrypoint, exporter and runner are restricted to new model names or an explicit version switch. The existing 3D behavior is default; the new Hermitian variant is opt-in. No existing experimental files are removed.
- `master_2d_results.csv` derives a combined report from the frozen historical values and verified new runs. 3D results are separate (`new_3d_results.csv`); undefined values are not invented. Keep source identity and per-run archives when switching Kaggle sessions.

## Integration

`KAGGLE_AUTO417_CELL.py` -> `scripts/kaggle/multi_t4_runner.py --unified-417` -> `scripts/kaggle/pending417.py` (version-specific scheduling, because legacy AUTO402 assumes a different manifest and deletion/retention policy). New 2D jobs use the original `scripts/train_one.py`, native `src.models` registry, `configs/fair/afdseg.yaml` / `transunet.yaml`, original evaluator `scripts/revision/evaluate_revision.py`, and existing paper-row validation in `results_export.py`. No intermediary registration monkeypatch is required. 3D jobs call the existing `scripts/revision/run_volumetric.py --auto417`, sharing the existing loss, model module and sliding-window function. The new loader lives in `src/datasets/medical_volume_dataset.py`. Its epoch recovery protocol is explicitly scoped to AUTO417. Acquisition uses existing `auto_acquire.py` for 2D and `acquire_msd.py` for CT/MRI.

## Kaggle

Upload the patch files to GitHub. Copy `KAGGLE_AUTO417_CELL.py` into a single Python cell. Enable Internet and GPU T4 x2. Default range `382,403` runs one complete 50-epoch ETIS run per new model, with real-minibatch smoke testing before training. Use `PLAN_ONLY=True` for no-download planning. `PREFLIGHT_ONLY=True` checks source acquisition and real dataset scan but does not certify training. For direct plan testing:

```bash
python scripts/kaggle/multi_t4_runner.py --unified-417 --ranges 382,403 --workdir /tmp/auto417 --plan-only
```

Other ranges: Kvasir `364-366,385-387`; HyperKvasir `367-369,388-390`; Instrument `370-372,391-393`; ISBI `373-375,394-396`; ClinicDB `376-378,397-399`; ColonDB `379-381,400-402`; ETIS `382-384,403-405`; CT `406-411`; MRI `412-417`. First test individual runs; 11.5 hours is a budget, not a guarantee. Download checkpoint archives and metadata. Do not mix old AUTO402 archives or previous additive-patch checkpoints into this version. Set `IMPORT_RESULTS_DIR` to a directory containing extracted compatible AUTO417 archives and metadata; import rejects conflicting source identities and differing file contents.

## Normal training interface

```bash
python -m scripts.revision.install_auto417_source --model transunet
python scripts/train_one.py --model transunet --dataset kvasir_seg --config configs/fair/transunet.yaml --epochs 100
```

Requires prepared datasets and dependencies. Source locks default to `third_party/auto417`, or set `BT417_UPSTREAM_ROOT`. Provide explicit full upstream SHA for cross-session reproducibility; initial acquisition locks the fetched HEAD if no SHA specified. Normal training persists resolved source configuration. The Kaggle cell handles installation, data preparation, profiling, training, evaluation and export automatically.

## Baseline and experimental limitations

- Author repositories are `https://github.com/promisedong/AFDSeg` and `https://github.com/Beckschen/TransUNet`. AFD-Seg instantiates original TLGFormer with both branches, modifies parameter-free decoder grid sizes from 224 to 352, uses two-class logit difference for binary segmentation, and gives both heads BCE-Dice supervision. Evaluation uses CNN head. Original feature-distillation/alignment loss is NOT reproduced. This is controlled retraining, not native paper reproduction. TransUNet uses R50-ViT-B/16 with 22x22 token grid and three skip connections. Both omit requested external pretraining. No substitute model is used if the source fails. Upstream GitHub cloning was blocked in the local environment, so actual upstream execution is unverified. Runtime smoke checks shape, finite loss/gradient, optimizer update, four-image evaluation and state loading; it does not prove paper-level architectural equivalence or native performance.
- Gradient accumulation may change BatchNorm dynamics; chosen physical batch and effective batch recorded. Original evaluation batch 4 is preserved. If it cannot fit, fail instead of silently changing the loss aggregation protocol. No automatic reduction in input size or epochs.
- Historical split identity is provisional absent matching earlier fingerprints. Dataset scans verify current splits and content, not necessarily historical data. Supply matching fingerprint JSON to enforce equality.
- CT/MRI: new proposed splits (91/20/20, 22/5/5), fixed seed 42, two-channel MRI, binary label >0, patch 64^3, 50 epochs, native full-volume inference. Large MSD archives and full-volume metrics can be expensive. Real download, NIfTI execution and GPU memory/runtime not validated here. If archive cannot fit, attach the extracted verified task folder. HD95 in mm only for known mm spacing. New 3D recovery uses epoch boundaries; interrupted epoch may repeat.
- Optional analyses currently cover new 2D runs' robustness, object-size and efficiency through existing scripts. The 18 reviewer analyses are not all completed; historical checkpoint-dependent analyses still need saved evidence or explicitly separate reproduction runs. No new empirical result is claimed.

## Local verification

`python -m pytest -q tests/test_extension417.py tests/test_pending402_patch.py tests/test_extension402.py` -> 16 passed. CPU/fixture checks only, plus dry-run all 54 IDs and rejection of 363–364. No actual upstream/GPU training, real MSD acquisition, or historic split matching. See `AUTO417_INTEGRATION_REPORT.json` for byte-level change audit.
