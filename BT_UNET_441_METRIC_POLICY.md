# AUTO-441 dataset-level metric reporting

This is a reporting-only patch for the uploaded 441-entry repository. The
manifest, model code, training settings, evaluator, existing checkpoint selection,
experiment IDs, and existing numerical manuscript cells are unchanged.

## Fixed reporting policy

- Core (6): Kvasir-SEG, HyperKvasir, Kvasir-Instrument, ISBI-2012, BUS-UCLM.
- Extended (24): CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, ISIC2018.
- Each main benchmark dataset has 13 architectures x 3 seeds = 39 entries.
- All new evaluations still compute the full existing 24 fields where defined.
  The per-dataset exports select columns uniformly, never according to model or score.
- Panel A includes all 441 entries (main and supplementary); Panels B/C each
  include the same 156 extended-dataset main entries. Original numeric rows
  are retained. In the supplied manuscript, each extended panel has 78 populated
  rows and 78 blank rows: 21 previously completed ETIS runs need metric recovery,
  and 57 runs are pending. No metrics are inferred from reported averages.

## Use existing Kaggle runner unchanged

Extract this ZIP into the repository root, push the modified files to GitHub,
and run `BT_UNet_KAGGLE_11H_AUTO.py` / its notebook as usual, with previous
`BT_UNET_SESSION_AUTO_*.zip` files attached. No new training entries are added.
The AUTO-441 reporter writes the original all-metric CSVs plus:

- `BT_UNET_DATASET_<dataset>.csv`: 39 planned main rows and the fixed 6 or 24 metrics.
- `BT_UNET_METRIC_COVERAGE_AUTO.csv`: counts of training-complete runs and rows
  with every required metric numeric.
- `BT_UNET_METRIC_RECOVERY_AUTO.csv`: completed runs with missing or undefined
  required metrics. A legitimate undefined metric is not zero and does not
  imply failed training. Review the original summary's defined-case counts.

These files are included in new compact AUTO session ZIPs. The original raw
24-column metric exports remain available. A completed run is still eligible
for archive reuse even when some extended metrics are missing.

## Recover already calculated metrics without training

Run from the repository root (replace paths as appropriate):

```bash
python scripts/kaggle/merge_paper_metrics.py --input-dir previous_sessions --output-dir merged_441 --unified-plan
```

The archive importer checks experiment identity and preserves existing values.
It can backfill missing extended fields from a matching archived clean test
summary when checkpoint hash, sample count, evaluation settings, metric
protocol and all six core metrics agree. Older archives lacking these metadata
are not silently upgraded. Duplicate archive rows cannot erase a numeric value;
conflicting numeric values require manual review. Archive identity does not
prove cross-session test sample membership or historical evaluator equivalence.
Keep original archives and audit split manifests before comparative claims.

If a required value is absent from both the paper row and summary, examine the
archived per-image CSV / original evaluator output. If there is a saved trusted
best checkpoint, the existing evaluator can run inference only:

```bash
python scripts/revision/evaluate_revision.py --checkpoint /path/to/best.pt --dataset etis --data-root /path/to/original_data --split test --image-size 352 --batch-size 4 --threshold 0.5 --boundary-tolerance 2 --device cuda:0 --output-dir recovered_etis
```

Verify the checkpoint hash and original test sample membership, model and seed,
and compare core metrics before accepting recovered extended values. Do not
substitute a different checkpoint or split. This manual recovery is not an
automatic training step; no checkpoint or old results archive was supplied for
real recovery testing. If no trustworthy evidence exists, leave the value blank.

## Fill the manuscript safely

Use the supplied `BT_UNet_441_unified_metrics.tex` as a separate source file.
After auditing merged archive results, fill blank numeric cells only:

```bash
python scripts/kaggle/fill_metric_tables.py --tex BT_UNet_441_unified_metrics.tex --results merged_441/BT_UNET_PAPER_RESULTS_AUTO.csv --output BT_UNet_441_filled.tex
```

The tool checks each CSV row against the manifest, verifies the panel row IDs,
and never changes existing nonblank cells. If any numeric metric conflicts with
an already recorded number, that entire experiment is left unchanged across
all three panels and the command exits with a conflict report. The tool does not
update narrative summaries; revise those manually after real new results arrive.

## Tests

`pytest -q tests/test_dataset_metric_policy.py tests/test_extension441.py tests/test_extension324.py`

10 tests passed in the local environment, including fixed roster/columns,
archive summary recovery, duplicate preservation, original plan compatibility,
and blank-only LaTeX filling. The actual supplied manuscript was also checked
for exact preservation of Panel A and every populated row in Panels B/C.
Full GPU training, actual historical archive recovery, and Springer LaTeX
compilation were not performed.
