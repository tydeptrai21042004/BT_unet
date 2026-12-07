# AUTO-324 acquisition recheck

Apply these files at the repository root of commit f56da8ed5a24e9ae7a8d6f8ab35c75edbcf97820 (uploaded ZIP), replacing matching paths. Push the patch to GitHub before running the revised `KAGGLE_DATA_RECOVERY_CELL.py`. No model, seed, epoch, experiment identifier or queue was changed. The 324-entry manifest is byte-identical to the original. Existing results should be retained only when dataset content and split fingerprints match.

## Kaggle usage

Enable Internet. GPU is unnecessary for `VERIFY_ONLY=True`. Copy the entire recovery cell into a notebook. By default it validates all nine datasets; for the previously troublesome datasets use `VERIFY_DATASETS = ['bus_uclm', 'isic2018']`. The report is `/kaggle/working/BT_UNET_DATA_DOWNLOAD_VALIDATION.json`. Require PASS for each selected dataset before training. Then set `VERIFY_ONLY=False` and select `FIRST_EXPERIMENT` and `LAST_EXPERIMENT`. Training prevalidates datasets in the selected range. Attach compatible prior results to reuse them. The cache is kept in /tmp and is reused within a runtime, but is not exported or persisted across runtime restarts. ISIC original archives are large (approximately 10.4 GB for the images alone); allow 25–30 GiB of free scratch, plus training storage. Prefer a separate session for ISIC if needed.

## Changes
- Common automatic acquisition and strict pair/expected-count validation for all nine datasets, including the labeled 30-slice ISBI TIFF stack.
- Kaggle owner/dataset nested attached inputs, explicit `BT_ACQUIRE_<DATASET>_SOURCE` directory/ZIP overrides, fallback sources, ZIP safety and free-space checks, validated version-3 cache.
- Force preprocessing removes stale processed files and avoids redundant raw copies in AUTO. Split validation uses the same contiguous/random/patient-grouped strategies as the runner.
- For BUS, verify all 683 pairs, 38 patient IDs, 419 empty masks, and predefined test prefixes. Normalize genuinely empty mask dimensions only; do not resize nonempty mismatched annotations. Convert BUS masks to binary using any nonzero RGB channel.
- Updated obsolete ISBI test to check that both ISBI2012 and ISIC2018 remain registered in the current 324 plan. Added targeted tests for the new acquisition routes, TIFF extraction, source fallback, cache and BUS mask dimensions.

## Limitations
52 targeted offline tests passed. They use fixtures and simulated remote sources; no actual medical dataset archives were downloaded or GPU training performed here. External DNS/network access failed in the execution sandbox. Source pages for Simula, ImageJ, MedOtter BUS and ISIC were checked separately, not their actual full transfers. Kaggle permissions, storage, source availability, archive contents, and nonempty BUS mask mismatches can still prevent acquisition. Never treat skipped runs as complete. No substitute data are silently introduced. HTTPS certificate checking remains enabled by default in the revised recovery cell; an existing opt-in host-specific Simula TLS fallback is available but carries interception risk.
