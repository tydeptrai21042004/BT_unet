# AUTO456 — BUS-BRA appendix (45 new training runs)

This is an additive patch for BT_unet-main(20261218-120203).zip. Extract the patch at the **root** of your BT_unet GitHub clone, replacing the listed integration files. Commit/push before executing either Kaggle notebook. Do not overwrite or regenerate AUTO417 historical files.

## What runs
- Previous manifest: 411 active entries (1–405, 412–417), unchanged.
- New IDs 418–462: 15 architectures × seeds 42, 1337, 2024, 50 epochs, 352×352, effective batch 6, FP32, original BCE/Dice controlled configs. AFD-Seg uses commit 10354fb72c59717da1e520100f0412cf1b14a6f5; TransUNet uses 02ef0010b36eb8328b5e689eadaf613602edf9b8 (from earlier result config).
- Cell 1: 418–426, 430–432, 439–441, 445–447, 454–456, 460–462 (24 runs).
- Cell 2: 427–429, 433–438, 442–444, 448–453, 457–459 (21 runs).
- Each runs independently from a fresh GitHub clone. Seed 42 prioritized for all selected models; 15 standardized efficiency measurements overall. The BT proposal uses configs/fair/dapr_hermitian.yaml.
- Both use identical fixed source and split; use same GitHub commit for both notebooks. Enable Internet and GPU (prefer T4 ×2).

## Dataset
Pinned official archive https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1, MD5 1f8b2be6476d58fc97bfb5e5a1ea9bab. Official source citation Gomez-Flores et al., Medical Physics 51(4), 3110–3123 (2024), DOI 10.1002/mp.16812.
Automatic download retries the official file and same-record API endpoint. If unavailable, attach the original archive as a Kaggle dataset and set BUSBRA_ARCHIVE to the mounted ZIP. No alternative dataset substituted.
Expected 1875 pairs and 1064 numeric case-prefix groups, validated against author metadata, with all views of each group in one official fold. Fold 1 test, fold 2 validation, folds 3–5 training; not five-fold CV. The code deliberately stops if group cardinality, fold membership, pairing, binary masks, image dimensions, or exact cross-split duplicate images do not pass. The actual official ZIP was not accessible from the development environment (HTTP 403), so this guard must be confirmed on Kaggle. Do not weaken it to make a run succeed.
Optional preparation-only command:
```
python -m scripts.kaggle.busbra_acquire --base /kaggle/temp/BUSBRA_TEST
python -m scripts.kaggle.pending456 --session 1 --workdir /kaggle/temp/BUSBRA_TEST --preflight-only
```
Generic prepare_dataset.py and make_splits.py also route BUS-BRA to the validated fixed protocol, rather than generating random image-level splits. No changes to old datasets.

## Runtime
A full 45-run benchmark may exceed two 11.5 h sessions. The two cells define disjoint assignments, not a guarantee of all runs fitting into two Kaggle time quotas. Each stops before the deadline and exports only genuinely completed evidence; pending IDs are listed in status.json. Rerun the same cell (same session/commit) to resume. If the previous Kaggle VM has ended, attach its result ZIP and set IMPORT_RESULTS_ZIP. Optional SAVE_RECOVERY_ZIP=True also exports epoch-level recovery in a separate potentially multi-GB ZIP; attach only your own trusted recovery ZIP and set IMPORT_RECOVERY_ZIP in a new VM. Without it, unfinished runs retrain, but completed ones do not. Recovery is not included in the light result ZIP.
The working directory is under /kaggle/temp, so the normal output is the compact results ZIP under /kaggle/working. Disk guard and physical-batch OOM preflight; no synthetic performance figures. Do not interpret failure/pending as a completed run.

## Output
- BUS_BRA_RESULTS.csv: 24 metrics with defined-count audit in per-run summary; undefined values remain blank/---, never invented.
- BUS_BRA_MEAN_SD.csv: mean, sample SD, valid metric seed count; incomplete models explicitly marked n_runs.
- BUS_BRA_PANEL_E.csv: params, conv/linear GMACs, FFT complexity proxy, synchronized median/p95 latency, FPS, peak GPU allocated/reserved MiB (batch=1, warmup=20, repetitions=100).
- dataset_audit.json, author fold/split membership, source identity, train history, evaluation per_image.csv with group IDs, seed-42 qualitative masks for fixed lesion-size quantiles. No probability maps/weights included in compact ZIP. 100 MB hard size guard.
- Two separate ZIPs can be combined after downloading by running from patched repo:
```
python -m scripts.kaggle.merge456 CELL1_RESULTS.zip CELL2_RESULTS.zip --output merged_busbra
```
Multiple partial/resume ZIPs from the same sessions can also be supplied; conflicting evidence is rejected. The merger verifies source revision, manifest, split, and each completion receipt. It reports missing IDs and hardware/software grouping. Compare latency only when measured on compatible GPU/software conditions; Conv/Linear GMACs do not represent exact total FLOPs. Qualitative input, GT and prediction masks are saved for constructing paper figures; no figure based on fictitious images.

## Local validation
```
python -m tests.test_auto456_busbra
python -m scripts.kaggle.pending456 --session 1 --workdir /tmp/busbra_plan --plan-only
python -m scripts.kaggle.pending456 --session 2 --workdir /tmp/busbra_plan --plan-only
```
5 offline tests passed in development; Python compilation and previous manifest byte-identity checked. No actual CUDA training/benchmark or full archive schema test was possible in the development environment (PyTorch/CUDA absent; Zenodo blocked). Run Kaggle preflight and inspect real receipts before paper usage.
