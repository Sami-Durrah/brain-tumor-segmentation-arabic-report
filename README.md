# Brain Tumor Segmentation + Arabic Radiology Report Generation

Graduation project (Informatics Engineering, AI track — Arab International University, 2026–2027).
**My role:** the entire AI part — segmentation, tumor measurements, language-model fine-tuning, evaluation, and every experiment in this repository. The web app and backend were built by a teammate and are not included here.

![Ground truth vs prediction](screenshots/segmentation_ground_truth_vs_prediction.png)

## Pipeline
1. **Segmentation** — 3D MRI (T1, T1ce, T2, FLAIR) from **BraTS 2023 GLI** with a fine-tuned **SwinUNETR**, predicting whole tumor (WT), tumor core (TC) and enhancing tumor (ET).
2. **Inference-time improvements (no retraining)** — test-time augmentation (4 flips), per-region thresholds tuned on validation only, enforced nesting ET ⊂ TC ⊂ WT, and small-component removal.
3. **Measurements** — volume, dimensions, laterality, anatomical regions (atlas-based), enhancement pattern, midline shift and ventricles.
4. **Report generation** — measurements are fed to **Qwen3-4B fine-tuned with LoRA**, which writes a radiology report **in Arabic**.
5. **Consistency checker** — compares the report against the measurements and removes any contradicting or unsupported sentence.

## Results
### Segmentation — 188 held-out test cases
| Region | Dice | IoU | HD95 |
|---|---|---|---|
| Tumor core (TC) | 0.861 | 0.794 | 6.94 mm |
| Whole tumor (WT) | 0.914 | 0.852 | 9.48 mm |
| Enhancing tumor (ET) | 0.826 | 0.748 | 5.27 mm |
| Mean | 0.867 | 0.798 | 7.23 mm |
| **Mean with TTA + thresholds** | **0.871** | | |

TTA and thresholds raised mean Dice from 0.8668 to **0.8710** without retraining; the gain is statistically significant (Wilcoxon p = 1.7e-6, bootstrap 95% CI [+0.0016, +0.0083]).

### Measurements — predicted masks vs. expert masks (test set)
| | Accuracy |
|---|---|
| Laterality (left / right / bilateral) | 96.6% |
| Main anatomical region | 93.1% |
| Dimension error | 5.7 mm |

### Arabic report — 29 test cases vs. the radiologist's report
| Method | BLEU | ROUGE-L | BERTScore | Laterality | Regions | Contradictions |
|---|---|---|---|---|---|---|
| Fixed templates (baseline) | 11.9 | 0.365 | 0.806 | 0.897 | 0.687 | |
| **Qwen3-4B + LoRA + checker (final)** | **28.4** | **0.524** | **0.853** | 0.897 | **0.761** | **1 / 29** |

### Two approaches compared
- **Measurement-based** (above): segment → measure → the language model writes from the measurements.
- **Vision-language** (Qwen3-VL-4B + LoRA, AutoRG-Brain style): writes the report directly from the tumor image.
- The measurement-based approach was more accurate, especially for anatomical regions (difference 0.32 in its favor, CI entirely below zero), so it was adopted.

## Data
- **BraTS 2023 GLI** — 1,251 cases, split 878 / 185 / 188 (train / val / test).
- **RadGenome-Brain MRI** — 230 expert-written reports for gliomas, translated to Arabic with a fixed terminology glossary and automatic number checks.
- Data and model weights are not included (tens of GB). Training ran on Google Colab (L4 and A100).

## Repository
| Path | Contents |
|---|---|
| `notebooks/final/exp1_segmentation_measurements_reports.ipynb` | SwinUNETR segmentation, measurements, first report model |
| `notebooks/final/exp2_improved_measurements_reports.ipynb` | Improved measurements and reports |
| `notebooks/final/exp3_final_pipeline_tta_lora.ipynb` | **Final pipeline:** TTA + thresholds, full measurements, Qwen3-4B + LoRA, checker |
| `notebooks/final/vlm1_*`, `vlm2_*` | Vision-language approach (Qwen3-VL) |
| `notebooks/earlier_experiments/` | Earlier attempts (SegResNet, first fine-tuning) |
| `docs/` | Experiment summaries and code walkthroughs (Arabic, PDF) |

Notebooks read their tokens from Colab secrets (`userdata.get(...)`); no keys are stored in the code.

## Tech
PyTorch · MONAI · SwinUNETR · Hugging Face Transformers · PEFT (LoRA) · Qwen3-4B · Qwen3-VL · scikit-learn · Google Colab

---
**Sami Durrah AlOmari** · [Portfolio](https://sami-durrah.github.io)
