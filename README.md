# BT U-Net: Bottleneck Fourier Filtering for Medical Image Segmentation

Research code accompanying **BT U-Net: Bottleneck Fourier Filtering for Medical Image Segmentation** by Tran Kim Huong and Dang Ba Ty.

**Paper:** [Manuscript (LaTeX source)](BT_UNet_Final_Manuscript.tex)  
**Venue:** *Biomedical Signal Processing and Control* (manuscript)  
**License:** [Apache-2.0](LICENSE)

BT U-Net replaces the deepest U-Net feature with a Fourier-domain reconstruction. The Bottleneck Transform combines a learnable bounded amplitude and phase response, Hermitian-compatible spectral filtering, and shared real channel mixing. The encoder, decoder, and skip connections are retained. The repository contains 2D and 3D implementations, controlled baseline benchmarks, ablations, and analysis utilities.

The manuscript link is repository-relative: place the accompanying manuscript source at the repository root alongside this README. The source uses the figures and LaTeX class from the manuscript project; use that project to compile the paper. No publication DOI or acceptance status is assumed.

## 1. Repository layout

| Path | Purpose |
| --- | --- |
| [`src/models/proposal/`](src/models/proposal/) | BT U-Net and its reconstruction controls; 3D extension |
| [`src/models/baselines/`](src/models/baselines/) | Baseline model implementations |
| [`configs/fair/`](configs/fair/) | Controlled 2D training configurations |
| [`configs/revision/`](configs/revision/) | Component and reconstruction ablations |
| [`configs/dapr_hyperparameters/`](configs/dapr_hyperparameters/) | Hyperparameter sensitivity configurations |
| [`scripts/`](scripts/) | Data preparation, training, evaluation and aggregation |
| [`scripts/revision/`](scripts/revision/) | Spectral analysis, qualitative analysis, statistics and volumetric evaluation |
| [`scripts/kaggle/`](scripts/kaggle/) | Versioned experiment orchestration and recovery |
| [`tests/`](tests/) | Model, data, protocol and export tests |

The public method name is **BT U-Net**. For backward compatibility with existing configurations and checkpoints, its registered model identifier remains `dapr_unet`. The Hermitian-compatible 2D configuration is [`configs/fair/dapr_hermitian.yaml`](configs/fair/dapr_hermitian.yaml). Residual variants, identity controls and earlier configurations are separate experimental controls rather than additional proposed methods.

## 2. Installation

From the extracted repository root, use a compatible Python environment (preferably with a CUDA-enabled PyTorch installation for GPU training):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements/revision.txt
```

For an initial implementation check:

```bash
python -m pytest -q tests/test_dapr_unet.py tests/test_revision_extensions.py
```

Requirements specify supported package ranges. The resolved software and hardware metadata recorded for each completed run should be retained when reproducing a published benchmark. Datasets, trained checkpoints and complete measured benchmark outputs are not distributed in this source snapshot.

## 3. Datasets and evaluation protocol

The paper evaluates eight 2D dataset configurations and one native 3D MRI task. Each dataset is trained and evaluated independently using the same partition across methods.

| Dataset | Dataset key | Train / val / test | Partition | Epochs |
| --- | --- | ---: | --- | ---: |
| Kvasir-SEG | `kvasir_seg` | 800 / 100 / 100 | Random | 100 |
| HyperKvasir (segmentation subset) | `hyper_kvasir_seg` | 800 / 100 / 100 | Random | 30 |
| Kvasir-Instrument | `kvasir_instrument` | 472 / 59 / 59 | Random | 50 |
| ISBI-2012 | `isbi2012` | 24 / 3 / 3 | Sorted contiguous | 50 |
| CVC-ClinicDB | `cvc_clinicdb` | 490 / 61 / 61 | Sorted contiguous | 100 |
| CVC-ColonDB | `cvc_colondb` | 304 / 38 / 38 | Sorted contiguous | 50 |
| ETIS-LaribPolypDB | `etis` | 157 / 20 / 19 | Sorted contiguous | 50 |
| BUS-BRA | `bus_bra` | 1114 / 385 / 376 | Official patient-level folds | 50 |
| MSD Prostate MRI | `msd_prostate` | 22 / 5 / 5 volumes | Patient-disjoint | 50 |

The random 2D partitions use split seed **42**, independent of the training seed. The contiguous datasets preserve sorted sample order. Patient/video separation is not guaranteed for image-level partitions; no cross-dataset or external-test generalization claim follows from these within-dataset results.

BUS-BRA uses the [official dataset](https://zenodo.org/records/8231412), containing 1,875 images from 1,064 patients. Fold 1 is testing, fold 2 validation, and folds 3–5 training (639/213/212 patients); this is a fixed split, not five-fold cross-validation. The acquisition code validates patient grouping and split membership. The original archive and dataset-specific licenses must be respected.

Dataset sources, attribution and original publications are given in the manuscript and acquisition documentation. Preserve the original split manifests and dataset fingerprints for comparisons with historical results.

### Prepare a dataset

For example, prepare Kvasir-SEG and generate the corresponding fixed split:

```bash
python scripts/prepare_dataset.py --dataset kvasir_seg --data-root data --image-size 352
python scripts/make_splits.py --dataset kvasir_seg --data-root data --image-size 352 --seed 42 --strategy random
```

For the contiguous datasets, use the same split command with their dataset key and `--strategy contiguous`. BUS-BRA uses its dedicated official-fold acquisition path; do not replace it with image-level random splitting. See [BUS-BRA acquisition and validation](AUTO456_BUS_BRA_README.md) and [MRI acquisition and training](AUTO417_INTEGRATED_README.md).

## 4. Reproduce BT U-Net and baseline runs

### Common 2D configuration

The following records the experimental settings that are summarized in the manuscript. Use the saved per-run resolved configuration when reproducing an existing result; the YAML defaults alone do not establish the settings of historical checkpoints.

| Setting | Value |
| --- | --- |
| Spatial input | 352 × 352 |
| Effective training batch size | 6 |
| Training seeds | 42, 1337, 2024 |
| Optimizer | AdamW |
| Initial learning rate / weight decay | 3e-4 / 1e-4 |
| Learning-rate schedule | Cosine annealing, minimum 1e-6, T_max equal to the run's epoch budget |
| Gradient clipping | Global gradient norm 1 |
| Precision | FP32; mixed precision disabled in the controlled YAML |
| Augmentation | Strong: flips, rotations, brightness/contrast adjustment, Gaussian blur |
| Loss | 0.5 BCE + 0.5 soft Dice |
| Validation selection | Maximum validation Dice |
| Binary test threshold | 0.5 |
| Default train data workers | 4 |

The strong augmentation preset applies horizontal flip (p = 0.5), vertical flip (p = 0.2), 90-degree rotation (p = 0.4), random rotation up to 15 degrees (p = 0.35), brightness/contrast adjustment (magnitude 0.2 each, p = 0.6), and Gaussian blur (radius setting 1.5, p = 0.2), followed by tensor conversion. The default normalization uses RGB means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The exact augmentation recipe is implemented in [`src/datasets/transforms.py`](src/datasets/transforms.py). The 2D loss uses BCE with logits, soft foreground probabilities, Dice smoothing 1 and epsilon 1e-7; see [`src/losses/bce_dice_loss.py`](src/losses/bce_dice_loss.py) and [`src/losses/dice_loss.py`](src/losses/dice_loss.py). In notation, for each image with probabilities p and binary mask g, soft Dice is (2 sum(p g) + 1) / (sum(p) + sum(g) + 1 + 1e-7); the Dice loss is one minus the batch mean. BCE is evaluated over all batch pixels. The native 3D implementation uses the same equal-weight objective and Dice smoothing 1, without the additional 1e-7 in its denominator.

Train the BT U-Net configuration on all three seeds for the 100-epoch Kvasir-SEG experiment:

```bash
for seed in 42 1337 2024; do
  python scripts/train_one.py --model dapr_unet --dataset kvasir_seg \
    --config configs/fair/dapr_hermitian.yaml --data-root data \
    --image-size 352 --batch-size 6 --epochs 100 --seed "$seed" \
    --device cuda --output-root "outputs/kvasir_seg/seed_${seed}"
  python scripts/eval_one.py --model dapr_unet --dataset kvasir_seg \
    --config configs/fair/dapr_hermitian.yaml --data-root data \
    --image-size 352 --split test --device cuda \
    --output-root "outputs/kvasir_seg/seed_${seed}"
done
```

The baseline command uses the same interface, replacing the model key and config with its baseline counterpart. For example, U-Net uses `unet` and `configs/fair/unet.yaml`. Use the dataset-specific training budgets in Section 3.

### Model registry

| Paper name | Registered key |
| --- | --- |
| U-Net | `unet` |
| U-Net++ | `unetpp` |
| Attention U-Net | `attention_unet` |
| ResUNet++ | `resunetpp` |
| LinkNet | `linknet` |
| PraNet | `pranet` |
| ACSNet | `acsnet` |
| HarDNet-MSEG | `hardnet_mseg` |
| CaraNet | `caranet` |
| HSNet | `hsnet` |
| CFA-Net | `cfanet` |
| Polyp-PVT | `polyp_pvt` |
| TransUNet | `transunet` |
| AFD-Seg | `afdseg` |
| BT U-Net | `dapr_unet` |

The baseline publications and architecture descriptions are listed in the paper. The polyp-specific networks are architectural reimplementations; Polyp-PVT uses PVTv2-B0. TransUNet and AFD-Seg use author-provided source adapted to the controlled binary segmentation protocol without external pretrained weights. The source revisions documented for the benchmark are:

- TransUNet: `02ef0010b36eb8328b5e689eadaf613602edf9b8`
- AFD-Seg: `10354fb72c59717da1e520100f0412cf1b14a6f5`

Their external sources must be provided separately. The optional acquisition utility is [`scripts/revision/install_auto417_source.py`](scripts/revision/install_auto417_source.py). AFD-Seg uses effective batch matching through gradient accumulation when needed, with common BCE–Dice supervision on both prediction heads rather than its original distillation/alignment objective. The protocol compares architectures under common training conditions, not the originally published pretrained scores. See [the integration guide](AUTO417_INTEGRATED_README.md) for architecture adaptations and source-lock instructions.

## 5. Bottleneck Transform configuration

The model is defined in [`src/models/proposal/fourier_unet.py`](src/models/proposal/fourier_unet.py) and [`src/models/proposal/dapr_unet.py`](src/models/proposal/dapr_unet.py).

| Setting | 2D default | Native 3D extension |
| --- | --- | --- |
| Encoder channel widths | 32, 64, 128, 256, 512 | 16, 32, 64, 128 |
| Hidden channel expansion | 1.5 | 1.5 |
| Fourier parameter base grid (spatial) | 22 × 22 | 8 × 8 × 8 |
| Stored real-FFT parameter grid | 22 × 12 | 8 × 8 × 5 |
| Parameter interpolation | Bilinear | Trilinear |
| Interpolation alignment | align_corners=False | align_corners=False |
| Amplitude scale | 1 | 1 |
| Maximum phase magnitude | π | π |
| FFT normalization | Orthonormal | Orthonormal |
| Bottleneck training dropout | 0.1 (channel-wise 2D) | 0.1 (channel-wise 3D) |
| Reconstruction | Direct replacement | Direct replacement |

Amplitude and phase parameter logits are initialized near zero (normal standard deviation 1e-3). The 2D projected feature uses GroupNorm and GELU. The Hermitian configuration pairs frequencies on the DC and, for even lengths, Nyquist boundaries; log-amplitude averaging and phase antisymmetrization preserve real-valued reconstruction. The 3D version pairs both uncompressed frequency axes on those planes. The shared mixer is real and independent of frequency. These choices are described mathematically in the paper.

For native MRI experiments, the paper protocol uses two-channel prostate MRI, binary foreground (label > 0), 64 × 64 × 64 patches, batch size one, 50 epochs, the three main training seeds, and full-volume sliding-window inference with overlap 0.25. Use the patient-disjoint 22/5/5 split, generated by sorting unique patient IDs and shuffling them with seed 42. HD95 is reported in millimeters only when physical spacing units are known. The native Hermitian-compatible experiment runner is documented in [the AUTO-411 MRI guide](AUTO417_INTEGRATED_README.md) and implemented in [`scripts/revision/run_volumetric.py`](scripts/revision/run_volumetric.py).

## 6. Ablation, analysis and computational efficiency

The manuscript reports component and reconstruction ablations on Kvasir-SEG for 50 epochs; hyperparameter sensitivity on HyperKvasir for 30 epochs; and Kvasir-SEG low-data fractions of 10%, 25%, 50% and 100% for 50 epochs. Preserve the same prescribed seeds and benchmark splits.

| Analysis | Protocol or implementation |
| --- | --- |
| Component and reconstruction ablation | `configs/revision/`, `scripts/run_dapr_ablation.py`; amplitude, phase, channel mixing, identity, additive/difference residual, zero initialization and mixer-location controls |
| Hyperparameter sensitivity | `configs/dapr_hyperparameters/`, `scripts/run_dapr_hyperparameters.py` |
| Low-data evaluation | `scripts/revision/make_low_data_splits.py` |
| Learned filter visualization | `scripts/revision/analyze_spectrum.py`; checkpoints from seed 42 on CVC-ClinicDB, ETIS-LaribPolypDB and CVC-ColonDB |
| Qualitative mask comparison | `scripts/revision/evaluate_revision.py`, `scripts/revision/plot_qualitative.py`; seed 42, fixed case selection criteria (CVC-ClinicDB image 71 is the lowest-Dice BT case; images 76 and 78 show reflections; ETIS image 95 is the additional lowest-Dice BT case) |
| Lesion-size analysis | `scripts/revision/analyze_object_size.py`; seed 42, paired per-image comparisons |
| Artifact and band interventions | `scripts/revision/run_artifact_frequency_matrix.py`, `scripts/revision/run_frequency_interventions.py`; additional seed 7 on 19 ETIS test images |
| Seed-matched statistics | `scripts/revision/statistical_comparison.py` |
| Inference efficiency | `scripts/revision/benchmark_inference.py`, `scripts/revision/profile_busbra.py` |

For the artifact study, compare unmodified images, simulated glare and motion blur. The frequency intervention removes one band without retraining, immediately before the spectral channel mixer. Radial frequency thresholds are low [0, 0.18), middle [0.18, 0.35) and high [0.35, 0.71] cycles per bottleneck pixel, as defined in [`src/analysis/frequency_interventions.py`](src/analysis/frequency_interventions.py). Identity-filter intervention sets amplitude to 1 and phase to 0. Preserve the actual corruption severity and checkpoint metadata from the original analysis; the source defaults are not evidence of the exact severity used in the manuscript.

The efficiency table uses BUS-BRA checkpoints trained with seed 42. Benchmark on a Tesla T4 with 352 × 352 inputs, batch size one, 20 warm-up iterations and 100 timed iterations. Report synchronized median and 95th-percentile latency, FPS calculated from mean latency, and peak allocated/reserved GPU memory in MiB. GMACs cover convolution and linear layers; the separately reported FFT complexity proxy is not a full-model FLOP count.

Main results are mean ± sample standard deviation over three matched training seeds. Single-run qualitative, efficiency and spectral analyses are not estimates of training-seed variability. Boundary distances must be accompanied by valid-case counts and failure rates. Undefined distances and uncompleted experiments are not replaced by fabricated values.

## 7. Versioned experiment schedule and evidence

The supplied repository preserves historical configurations and experiment identifiers. [`BT_UNET_PLAN_AUTO_456.csv`](BT_UNET_PLAN_AUTO_456.csv) is the integrated schedule with 456 active entries; IDs 406–411 are retired, so the highest ID is 462. It incorporates the earlier AUTO-402 results, additional TransUNet/AFD-Seg training, native MRI experiments and 45 BUS-BRA jobs. These are planned or historical entries, not proof that every run completed.

| Schedule | Documentation |
| --- | --- |
| Historical controlled benchmark | [AUTO-402](AUTO402_README.md) |
| MRI-only extension and external-source baselines | [AUTO-411](AUTO417_INTEGRATED_README.md) (legacy AUTO417 filenames) |
| BUS-BRA extension | [AUTO-456](AUTO456_BUS_BRA_README.md) |

The BUS-BRA schedule can be inspected locally without starting training:

```bash
python -m scripts.kaggle.pending456 --session 1 --workdir ./work/busbra --plan-only
python -m scripts.kaggle.pending456 --session 2 --workdir ./work/busbra --plan-only
```

Use the documented runners only when source revisions, data and dependencies are available. Preserve run identifiers, resolved configurations, source revisions, split fingerprints, per-image metrics, validation-selected checkpoints, and actual completion receipts. Combine only compatible archives. Historical values, resumed runs, and newly trained checkpoints should remain distinguishable.

## 8. Citation

Please cite the accompanying manuscript:

> Tran Kim Huong and Dang Ba Ty. *BT U-Net: Bottleneck Fourier Filtering for Medical Image Segmentation*. Biomedical Signal Processing and Control (manuscript).

The [manuscript source](BT_UNet_Final_Manuscript.tex) contains the complete reference list, including the original dataset and baseline publications. Cite those publications when using their respective resources. The repository's source-code license is provided in [LICENSE](LICENSE); third-party sources and datasets retain their own licenses.
