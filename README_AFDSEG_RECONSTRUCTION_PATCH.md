# AFD-Seg public-source reconstruction, AUTO411

## Why the previous fixes cannot work
The supplied AFDSeg-main.zip contains nets/FHNet/_seg.py, TSFormer.py, segformer.py, nets/Transim/network.py, and nets/FTMNet.py. It contains neither nets/backbone.py nor a nets/backbone package, and no resnet50 factory anywhere in its Python source. _seg imports BOTH resnet50 and CBA from nets.backbone. The earlier automatic alias search therefore has no donor. The uploaded BT_unet snapshot contains the earlier sample/BuildRT/TSFormer fixes but not a backbone repair.

## Implementation and scientific status
This is **AFD-Seg reconstructed public-source variant**, not a faithful reproduction of the published method. In the missing backbone case only, the adapter uses an unpretrained torchvision ResNet-50 with five registered stages (stem, maxpool+layer1, layer2, layer3, layer4). This contract is inferred from _seg's actual skip concatenations. It is not the unavailable original author's backbone. The missing CNN CBA signature (k,c,outc,p) is adapted to the available author's Transim.network.CBA (in_planes,out_planes,kernel,stride), with matching padding. The adapter preserves the real transformer branch, CNN decoder, and prior author import aliases; it never edits the upstream checkout. The fallback is guarded by exact LF-normalized SHA-256 hashes of both supplied _seg.py and network.py. The supplied archive does not independently prove the pinned Git SHA; if source hashes differ, the adapter stops instead of interpreting unfamiliar code. The source lock is unchanged.

At 352 x 352 the CNN stages are:
  64 x 176 x 176, 256 x 88 x 88, 512 x 44 x 44,
  1024 x 22 x 22, 2048 x 11 x 11.
The four concatenations are 3072, 1536, 768, 320 channels.
Transformer grids are 88,44,22,11; decoder expansion uses 11,22,44,88.
Both raw branches produce B x 2 x 352 x 352; binary logits use foreground minus background. The evaluation path uses only the author CNN output cseg, which avoids unnecessary transformer memory. The real-source numerical smoke test checks evaluation equivalence.

Confirmed public source gaps: LowFR, DF, MixFreFeature and FeatureFusionModule are identity/forward-only placeholders. The author's native training code and the repository's common BCE+Dice protocol differ. Do not report results as a certified official AFD-Seg reproduction. Request complete author code if your paper requires a faithful baseline. The profile receipt explicitly records implementation_variant.

## Apply manually
Extract this ZIP into the root of your existing BT_unet checkout and overwrite matching paths. Do not replace the repo or upload the ZIP as a file. Upload these files to the corresponding GitHub paths yourself (commit/push if desired). No GitHub account connection or repository modification was performed here.

    git add src/models/official/afdseg.py tests/test_afdseg_import_compat.py scripts/revision/validate_auto417_baseline.py scripts/revision/smoke_afdseg_source.py tools/audit_afdseg_shapes.py README_AFDSEG_RECONSTRUCTION_PATCH.md
    git commit -m "Repair incomplete AFD-Seg public source integration"
    git push origin main

The old single-cell Kaggle launcher remains compatible: the files it patches for compact storage are byte-identical. Keep SMOKE_ONLY=True on a new session first. Existing real minibatch preflight tests training and evaluation; if memory fails, it already retries batches 6,3,2,1 with accumulation. Do not assume 11.5 hours is sufficient until observed. Only after successful preflight set SMOKE_ONLY=False. Experiment IDs 364–384; seeds, epochs, datasets, manifest, historical363.csv, optimizer, common loss and storage code were not changed. Keep previous results separate.

## Optional offline numerical validation
With installed PyTorch/torchvision/einops, from BT_unet root:
    python -m pytest -q tests/test_afdseg_import_compat.py tests/test_extension417.py
    python -m scripts.revision.smoke_afdseg_source --source /path/to/extracted/AFDSeg --device cuda:0 --batch 3 --output afdseg_smoke.json

The smoke script uses existing local source, never clones, never downloads, and emits no experimental results. It checks training branch forward/backward, finite gradients, optimizer step, batch-4 CNN evaluation, equality with native cseg, strict state reload and source integrity. Try batch 6 if desired. Production real-data preflight remains mandatory. The symbolic audit (numpy only) is reproducible:
    python tools/audit_afdseg_shapes.py --source /path/to/extracted/AFDSeg

## Evidence from this delivery
- Inspected both user ZIPs and actual upstream dependency graph and call signatures.
- Ran the symbolic audit on the actual source code from the supplied archive: batches 1,3,6 dual forward, batch 4 evaluation all passed. Tensor operations and torchvision stage shapes are simulated; no arithmetic/gradient or real VRAM tests.
- All five Python patch files compile.
- Manifest and frozen history match the latest BT_unet input byte for byte. All old compact-storage patch target files also match byte for byte.
- PyTorch, torchvision, pytest and CUDA are not installed/available in this execution environment. The numerical smoke and pytest suite could not be executed here. No full training, benchmark results, or guarantee of runtime completion.
