# November 2026 experiments: from Exp-25 to the presented model

These notebooks take the project from **Exp-25** (U-Net + DAG on SRAD + CLAHE input, 82.76% Dice) to the model we presented: **ENS_R5_aug_x3**, a 3-seed U-Net++ ensemble with an ImageNet ResNet-34 encoder on raw scans, **89.36% Dice** on the same 266 held-out test scans. They also cover the app model trained from the same recipe (**ENS_FINAL_x3**, 89.06%).

All notebooks run on Kaggle (GPU T4 x2, internet on). Each one writes its own copy of the training code (`g17core.py`) in its first code cell, so it runs exactly as it did at the time. The title cell of R3 onwards still says "U-Net + DAG, 200 epochs"; that header is left over from the template. The real configuration is the `PLAN` cell.

## What each round did

| Notebook | Question | Outcome (internal test Dice, flip TTA) |
| --- | --- | --- |
| `00_loss_variations_U-Net_DAG` | Focal Tversky and boundary-aware losses on U-Net + DAG | First loss screen |
| `01_round_R1` | Which loss for U-Net + DAG? (8 runs, 200 epochs) | Focal Tversky α0.5/β0.5 best, 85.90 |
| `02_round_R2` | Is the gain real? (3 seeds per loss) | FT beats BCE+Dice by ~0.6; 9-model ensemble 87.09 |
| `03_round_R3` | Remove stray islands; try a pretrained encoder | **U-Net++ with ImageNet ResNet-34: 88.90** single model (+3.0) |
| `04_round_R4` | Consolidate the new backbone (3 seeds) | FT 0.5/0.5: 88.63 ± 0.16; ensemble 89.27 |
| `05_round_R5` | Close the gap on a new hospital (strong scanner-appearance augmentation) | **89.36 internal, 79.66 on BrEaST** → paper model |
| `06_round_R6` | How stable is the recipe? (5-fold patient-level CV) | 86.38 ± 0.82 CV Dice |
| `07_round_R7` | More resolution or capacity? (384 px, EfficientNet-B4, ResNeXt-50) | No gain; best 88.93 |
| `08_round_FINAL_app_model` | Production weights: R5 recipe on all labelled data incl. BrEaST, 3 seeds | 89.06; deployed in the app |
| `09_export_app_model_to_huggingface` | Export both ensembles, calibrate the Check flag, publish | `aee4/G17-BUS-Segmentation` (`r5_paper/`, `final/`) |

The **paper model** is the average of `R5_aug_s42`, `R5_aug_s1` and `R5_aug_s2` from `05_round_R5`. Each member averages the scan and its mirror image (flip TTA).

## After the presentation: R8 to R16

Every comparison is paired per scan against the paper model on the same 266 test scans and on BrEaST, with 95% bootstrap confidence intervals. Choices are made on validation; test is checked once.

| Notebook | Question | Outcome |
| --- | --- | --- |
| `10_round_R8`, `11_round_R9_*` | RadImageNet encoder, FDA, combinations | No internal gain. **Note:** `fda=True` never took effect in R8/R9 (a global-variable bug, fixed in R16), so those FDA rows are not real FDA results |
| `12_round_R10` | EMA weights, MiT-B2 and ConvNeXt-T encoders, first crop-and-refine | Encoders/EMA: no gain alone. **Crop-and-refine works** |
| `13_round_R11_crop_refine`, `14_round_R12_crop_refine` | Second-stage refiners on the lesion crop (ResNet-34, ConvNeXt-T, MiT-B2; 768 px; sweeps) | Paper model + refiner mean: **test 89.78 (+0.41), BrEaST 80.58 (+0.90)**; 768 px and sweeps add nothing |
| `15_round_R13_app_refiners` | Refiners for the app model; second MiT-B2 seed | App: **89.06 → 89.51 (+0.45, CI +0.09 to +0.75)**, shipped in the app. Paper model + 2× MiT-B2: **89.80 / 80.59** (best) |
| `16_export_refiners_to_huggingface` | Publish refiners | `aee4/G17-BUS-Segmentation` `final_refine/`, `r5_paper_refine/` (rev 37888c7) |
| `17_round_R14_amfu_modules` | AMFU-Net DAG / MFEF modules on U-Net++ R34 | All lower on test (−0.5 to −1.5); dropped |
| `18_round_R15_mit_refiners` | Stronger MiT refiners (MiT-B3, SegFormer, 3rd seed) | Each +0.36 to +0.39 alone; combined they plateau at 89.8 |
| `19_round_R16_shadow_fda` | Dark-shadow augmentation (3 seeds); first real FDA run | Shadow ensemble 88.71 (−0.65); FDA −0.9 internal / +1.0 BrEaST; neither adopted |
| `20_round_R17_distill` | Distil the presented 3-seed ensemble into one network (kd 0.5): U-Net++ R34 seeds 42 and 1; R18 with and without KD | Seed 42 + MiT-B2: 89.33 test / 80.13 BrEaST at 53.5M (recommended 89.82 / 80.58 at 105.7M). Seed 1 + MiT-B2: 88.76 / 79.07 (−1.06 / −1.51 vs recommended, CIs exclude 0). Validation did not separate the seeds; not adopted |
| `21_round_R18_multibox` | Multi-candidate boxes: refiner on up to 3 stage-1 blobs (threshold 0.5 or 0.3), a rule picks (inference only) | Null: best on validation ties the recommended model (87.13); test −0.01. Stage 1 gives ~1.04 blobs per scan, so there is rarely anything to pick. Oracle ceiling: test 90.25, BrEaST 82.71 |
| `22_round_R19_distill_seeds` | KD seed spread (kd 0.5, seeds 2 and 3) and stronger KD (kd 0.9, flip-TTA teacher, seeds 42 and 1); fp16 storage check of the recommended model | **fp16:** recommended model 403 → 202 MB, test 89.82 / BrEaST 80.58, Δ 0.00. **KD + MiT-B2 (2 networks, 53.5M):** kd 0.5 over 4 seeds test 89.28 ± 0.43, BrEaST 79.89 ± 0.71; kd 0.9 over 2 seeds test 89.66 / 89.68, BrEaST 79.90 / 80.41. Chosen on validation: kd 0.9 seed 1 + MiT-B2 (val 87.13, = recommended): test 89.68 (−0.15, CI −0.64 to +0.36), BrEaST 80.41 (−0.17, CI −1.22 to +0.91) at half the parameters; fp16 ≈ 102 MB |
| `23_round_R20_app_distill` | App small model: distil the app ensemble (`final/`) into one network (kd 0.9, flip-TTA teacher) on train + val + BrEaST ×2; test-only evaluation with the app MiT-B2 refiner | Pre-registered seed 1 + app MiT-B2: test 89.40 vs current app 89.51 (−0.11, 95% CI −0.74 to +0.58); fp16 102 MB vs 634 MB. Seed 42: 89.17. Check flag for one network = scan vs mirrored-scan agreement < 0.9514: 12.0% flagged, 6/8 failures caught (AUROC 0.90). Published as `final_small_kd/` + `final_small_kd_refine/` (HF `47acb8c`); deployed in G17-Model PR #10 |
| `24_export_fp16_and_small_to_huggingface` | Publish `r5_paper_fp16/` (recommended model, fp16, 202 MB) and `small_kd/` (distilled student + MiT-B2, fp16, 102 MB) | `aee4/G17-BUS-Segmentation` commit `6df00c7` |

Analysis notebooks added in this round:

| Notebook | What it shows |
| --- | --- |
| `analysis/image_quality_and_enhancement` | Poorly segmented scans are darker at the low end. 31 enhancement methods (CLAHE, AGCWD, Retinex, Lee/Kuan, SRAD, BM3D, …), frame crop and test-time BN adaptation, all or gated: none helps on held-out scans (0.00 test) |
| `analysis/medsam_zero_shot_and_label_check` | MedSAM prompted with the stage-1 box: +0.05 test (no effect). Label check flags 7 val/test scans whose masks disagree with all models; test #28 and #41 include the acoustic shadow. Those 5 test masks may cost ≈0.9 Dice |
| `analysis/train_label_check_and_mixed_stage1` | Only 4 of 2,102 training masks flagged. Mixing R10 models into the R5 ensemble wins on validation but loses on test (−0.43) |
| `analysis/multiscale_tta` | Multi-scale TTA: no gain |
| `analysis/paper_statistics` | Paired bootstrap / Wilcoxon statistics used in the report |

**Current best:** paper ensemble + two MiT-B2 crop refiners, test 89.80, BrEaST 80.59. App: 89.51 (refiners in `final_refine/`). Next candidate: fine-tuning MedSAM's mask decoder as a refiner.

## Analysis notebooks (`analysis/`)

| Notebook | What it shows |
| --- | --- |
| `R1_boundary_audit`, `R2_boundary_audit` | Contours on the hardest test scans (boundary audit) |
| `R3_gallery` | Ground truth vs prediction on 30 test scans |
| `BrEaST_external_validation` | Zero-shot test on BrEaST (Poland, 4 scanners, never seen in training) |
| `BrEaST_intensity_diagnosis` | Whether the BrEaST drop comes from brightness/contrast, plus test-time intensity fixes |
| `BrEaST_failure_breakdown` | BrEaST Dice by scanner, pathology, BI-RADS, shape and margin |

## Final recipe (paper model)

- **Input:** raw grayscale scan resized to 256 × 256. No SRAD or CLAHE.
- **Model:** U-Net++ (`segmentation_models_pytorch`), ImageNet ResNet-34 encoder, 1 input channel.
- **Loss:** BCE + Focal Tversky (α 0.5, β 0.5, γ 1.33).
- **Augmentation:** flip, rotation ±15°, scale 0.9–1.1, translation ±10%. Strong scanner-appearance augmentation: brightness/contrast, gamma, speckle, noise, blur and fan-shaped crops.
- **Training:** 100 epochs, Adam lr 1e-3, cosine schedule, batch 4 × 3 accumulation. The checkpoint is chosen on validation Dice.
- **Inference:** flip TTA per model, then the mean of 3 seeds; mask at 0.5.

## How to rerun

1. Import a notebook into Kaggle (File → Import Notebook), set GPU T4 x2 and turn internet on.
2. Attach the inputs it names:
   - R5–FINAL: the **Breast-Lesions-USG** dataset (`rabeasaleh2/breast-lesions-usg`).
   - BrEaST analyses: the R4 output, plus the BrEaST dataset or the `BrEaST_external_validation` output.
   - Export: the FINAL and R5 outputs, plus a write-scoped `HF_TOKEN` Kaggle secret.
3. Save & Run All.

The splits come from `Ahorts/G17-preprocessed-dataset`. The test set is pinned to the same 266 scans as Exp-16 to Exp-25, so every number above compares directly with Exp-25.
