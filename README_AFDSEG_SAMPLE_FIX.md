# AFD-Seg missing sample import repair (AUTO411)

Extract the ZIP into the root of your existing BT_unet checkout. Replace the two Python files at their existing paths. Do not replace the repository with this ZIP. The manifest and historical results are unchanged.

## Root cause and scope
Pinned upstream: https://github.com/promisedong/AFDSeg/tree/10354fb72c59717da1e520100f0412cf1b14a6f5
`nets/Transim/network.py` imports CSDN_Tem, CSDN_Temd and Hist_adjust from absent `nets.Transim.sample`, but the file never references those symbols. Both `nets/FHNet/_seg.py` and `nets/FTMNet.py` also import that network module. Merely extracting CBA would not fix both branches. The adapter first attempts the normal import. Only on this specific missing module does it parse the author file, verify the exact unused import and remove it in memory. Other errors propagate; no dummy module or replacement layer is created. It then reuses the original CBA, LowFR and DF classes and the existing TSFormer aliases. The author checkout remains unchanged. Existing real BuildRT/sample modules are preferred.

## Upload
From the root of your local Git checkout:
```
git add src/models/official/afdseg.py tests/test_afdseg_import_compat.py
git commit -m "Fix AFD-Seg unused upstream sample import"
git push origin main
```
If the branch is not main, push your actual branch. Check `git status` first. The companion Kaggle cell clones your GitHub repository, applies the previously supplied storage-only patch to its disposable clone and records the execution commit. Start with SMOKE_ONLY=True. The real-data GPU preflight must pass before full training. Then set SMOKE_ONLY=False and SESSION=1,2,3,4 in separate Kaggle notebooks. No TransUNet rerun or input checkpoint required. Preserve all earlier result ZIPs; the new workspace CSV is not a complete historical merged result.

## Verification and limitations
21 CPU regression tests passed (adapter and extension tests). After applying the previous storage patch in a temporary copy, 24 CPU tests passed. The manifest SHA-256 is unchanged: 81028005538bc99c911ddad0299194baee4b6f27651d706116e0f222d3865237. The upstream source was inspected through its pinned public GitHub files, but the execution container cannot clone GitHub (DNS unavailable) and has CPU-only PyTorch. Real model construction, 352x352 forward/backward, memory, full training and evaluation remain unverified. The real GPU preflight verifies minibatch optimization and inference, not full training. No runtime guarantee. Public upstream LowFR, DF and MixFreFeature are identity implementations and the controlled adapter omits native feature distillation. Label resulting measurements as a controlled public-source variant unless faithful published reproduction is independently established.
