# BT U-Net — AUTO-402 minimal patch

Apply these files over repository commit a69e7f7f2a861a5b432ea329768ce787d75defc0 (the supplied ZIP). Commit and push to GitHub. Existing 165/300/324/441 schedules and model files are retained unchanged. AUTO-402 is explicitly selected with `--unified-402`.

## Kaggle (one cell)

1. Enable Internet and GPU T4. Attach ALL prior `BT_UNET_SESSION_AUTO_*.zip` files via Add Input (including subsequent new 402 archives). Do not rename the archives or extract them.
2. Copy the entire `BT_UNet_KAGGLE_AUTO_402.py` into a Python cell. Optionally pin the new GitHub SHA. `FIRST_EXPERIMENT=1`, `LAST_EXPERIMENT=402`, `SESSION_HOURS=11.5` are the defaults. Start at 1 in a fresh Kaggle session with all archives attached; the verified archive importer skips completed jobs by stable ID, not by old ordinal.
3. Optional: set `CHECK_PH2_ONLY=True` for a live PH2 download, geometry/mask validation, deterministic 160/20/20 diagnosis-stratified split and loader check (no training). Then set it back to False in a fresh session. `PLAN_ONLY=True` verifies the manifest without training. The default refuses training without prior ZIPs to prevent accidental reruns; for an intentional fresh run set `REQUIRE_PRIOR_ARCHIVES=False`.
4. Save new ZIP outputs and attach them to the next fresh session together with every historical ZIP. New output files are isolated under `/kaggle/working/BT_UNET_AUTO402`. Do not use an old counter with the new plan. For PH2 only, set `FIRST_EXPERIMENT=364`, `LAST_EXPERIMENT=402`.

PH2 sources: existing attached PH2 data; Zenodo record 17498821 (PH2.zip, published MD5 a37f6a83c777ca861f055fdf49757991); public Kaggle `athina123/ph2dataset` ZIP fallback. The dataset's original site is https://www.fc.up.pt/addi/ph2%20database.html. Original clinical labels in `PH2_dataset.txt` are preferred; fallback to a public copy of the annotation text is validated against the 200 sample IDs and 80/80/40 class totals. Optional explicit folder/ZIP override: `BT_ACQUIRE_PH2_SOURCE`. Data are not distributed with this patch. The real source download has not been tested here (network/DNS unavailable); use CHECK_PH2_ONLY in Kaggle. A failed source does not generate results or count a job as completed.

## Preservation and reporting

- Remove 78 rows (39 per excluded dataset) from AUTO-441, retain 363 original job dictionaries verbatim, append 39 PH2 rows. PH2: 50 epochs, 352 resolution, batch 6, 3 seeds, 12 baselines + Hermitian-compatible BT U-Net.
- The retained jobs' row numbers may change. `BT_UNET_441_TO_402_MAP.csv` gives explicit old/new positions. Source archive plan, stable IDs, metadata and full job spec are verified during training reuse. Original archives are never modified. Known split/content hash mismatches block new comparisons; missing historical hashes remain provisional.
- The raw 24-metric export remains unchanged; main benchmark reporting requires 6 metrics for Kvasir-SEG, HyperKvasir, Kvasir-Instrument, ISBI2012 and 24 for CVC-ClinicDB, CVC-ColonDB, ETIS, PH2. Undefined/missing metrics are not invented. Existing numeric cells are not overwritten by recovery.
- Merge historical and new compact archives independently: `python scripts/kaggle/merge_paper_metrics.py --input-dir downloaded_sessions --output-dir results402 --plan402`. Keep all source ZIPs. Use the separately supplied `BT_UNet_AUTO402_corrected.tex`, which already uses the new row numbering and labels (tab:402-experiments, tab:402-experiments-boundary, tab:402-experiments-reliability), with `scripts/kaggle/fill_metric_tables.py --plan402`. The table migration preserved every existing measurement in all three panels; 276 core rows and 78 rows in each extended panel have recorded measurements. The 39 PH2 rows remain blank until measured.
- Existing historical noncompact or incompatible archives may need separate migration; no unsupported results are manufactured. No claim of historical result validity without actual archives. No claim of a completed GPU run. PH2 test data used for local tests are fixtures only, not research measurements.

## Local validation

14 targeted pytest tests passed: AUTO-402 plan, every retained spec and archived ID migration with test archives, all new model configs, PH2 fixture acquisition/preparation/loader, legacy AUTO-441, metric policy, and dataset acquisition regression. Run `python -m pytest -q tests/test_extension402.py tests/test_extension441.py tests/test_dataset_metric_policy.py tests/test_auto_all_nine_acquisition.py`.

The corrected manuscript was checked against the actual AUTO-402 table-filling function and the old/new mapping. Full LaTeX compilation was not attempted because the supplied materials lack `sn-jnl.cls` and `fig_bt_unet_overview.pdf`. Keep these original manuscript dependencies.
