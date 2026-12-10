# AUTO 441 — unified baseline benchmark (append-only)

This is a baseline-only extension of AUTO 324. The proposal, ablations, sensitivity,
low-data experiments, dataset acquisition code, training/evaluation settings and
metrics are unchanged. The original 324 IDs and full job specifications remain
unchanged; the old CSV is retained byte-for-byte as a separate historical manifest.

The new manifest adds 117 baseline runs (325–441), completing the main grid of
9 datasets × 13 architectures (12 existing baselines + BT U-Net) × 3 seeds.
The other 90 entries are the unchanged supplementary experiments. No additional
ablation, hyperparameter sweep or external spectral baseline is scheduled.
The new IDs intentionally retain the `extension477__unified_baselines__` prefix
from the previously distributed 477-entry plan, allowing any compatible results
for 325–441 to be reused. Entries 442–477 are not scheduled or imported.

| Dataset | Epochs | Added runs |
|---|---:|---:|
| Kvasir-SEG | 100 | 24 |
| Hyper-Kvasir | 30 | 21 |
| Kvasir-Instrument | 50 | 0 |
| ISBI-2012 | 50 | 24 |
| BUS-UCLM | 50 | 24 |
| CVC-ClinicDB | 100 | 6 |
| CVC-ColonDB | 50 | 6 |
| ETIS | 50 | 6 |
| ISIC2018 | 30 | 6 |

## Install and run

Extract the code-change ZIP directly into the root of the uploaded repository,
then commit/push the changes. Use `BT_UNet_KAGGLE_11H_AUTO.ipynb` (or the matching
Python cell) in a fresh Kaggle session with Internet and GPU enabled.
Attach previous `BT_UNET_SESSION_AUTO_*.zip` archives as Kaggle inputs.
Use `FIRST_EXPERIMENT=325`, `LAST_EXPERIMENT=441` for only newly added runs.
Use `FIRST_EXPERIMENT=1`, `LAST_EXPERIMENT=441` to recover earlier missing runs too;
verified archive rows are skipped. Resume subsequent sessions using the printed
next experiment index. Starting at 325 does not fill missing entries 1–324.
Do not delete old archives. The 441 runner uses separate session/bundle names.

Generate the plan offline (no training or dataset download):

```bash
python scripts/kaggle/multi_t4_runner.py --scope AUTO --unified-441 --one-based --plan-only
```

Merge old and new compact archives without training:

```bash
python scripts/kaggle/merge_paper_metrics.py --input-dir downloaded_sessions --output-dir paper_results --unified-plan
```

The merger emits a 441-row CSV and leaves pending metrics as `---`. With only
older archives attached, pass `--unified-plan` explicitly. Reuse checks plan,
ID, full job specification in the runner, and provenance; incompatible or
conflicting rows are rejected. Legacy 165/300 proposal scores are not assigned
to revised Hermitian proposal IDs. A compatible prior 477 archive contributes
only rows within the retained prefix. The separate older recovery scripts still
select the historical 324 queue; use the updated AUTO notebook for new rows.

The manuscript preserves all original measurements. Archived results themselves
are not bundled in this patch; attaching the actual old result ZIPs is necessary
for the runner to skip completed training. Split membership and evaluation
compatibility across real sessions must still be verified. Specialized models
are the existing paper-aligned reimplementations, not asserted to be official
source reproductions. No real GPU training or external data acquisition is
certified by this patch.
