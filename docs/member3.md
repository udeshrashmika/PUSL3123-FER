# Member 3 - Model Optimization and Final Evaluation

Contributor: Hashintha Nawod
Module: PUSL3123 - AI and Machine Learning
Branch: feature/model-optimization

## 1. Contribution Overview

Implemented training augmentation, class-weighted loss,
controlled optimization experiments, final model selection,
test evaluation and regression testing.

## 2. Development Environment

Python 3.14.11, PyTorch 2.14.1+cu130, Torchvision
0.29.1+cu130 and NVIDIA RTX 3050 Laptop GPU.

## 3. Dataset Preparation

All 35,887 original image files were verified.

| Partition | Images |
|---|---:|
| Original development | 28709 |
| Conflicting-label exclusions | 107 |
| Same-label duplicate exclusions | 1168 |
| Eligible development | 27434 |
| Training | 21947 |
| Validation | 5487 |
| Reserved test | 7178 |

All three development manifest fingerprints matched
Member 1 and Member 2 records.

## 4. Checkpoint Restoration

The baseline, deeper and dropout checkpoints were downloaded
from the Member 2 release and verified using SHA-256.
All 24 existing regression tests passed.

## 5. Data Augmentation

Training-only augmentation was implemented in
src/data/augmentation.py.

| Transformation | Setting |
|---|---|
| Horizontal flip | 0.5 probability |
| Rotation | 10 degrees |
| Translation | 10 percent |
| Scale | 0.95 to 1.05 |
| Brightness | 0.1 |
| Contrast | 0.1 |

Validation and test preprocessing remained deterministic.

## 6. Class-Weighted Loss

Implemented in src/training/class_weights.py.

Weights were calculated from training counts only:

    weight_i = N / (K * n_i)

Validation and test loss remained unweighted.

## 7. Controlled Experiments

| Experiment | Augmentation | Weighted loss |
|---|---|---|
| Deeper | No | No |
| Augmentation | Yes | No |
| Class-weighted | No | Yes |
| Combined | Yes | Yes |

The four experiments used the same reference architecture,
dataset partitions and 40-epoch training budget.

An interrupted 35-epoch combined run was archived outside
the repository. The combined experiment was restarted and
completed for 40 epochs.

## 8. Validation Results

| Model | Epoch | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Baseline | 6 | 51.59% | 0.455944 |
| Deeper | 12 | 53.80% | 0.484404 |
| Dropout | 21 | 52.01% | 0.449754 |
| Augmentation | 31 | 62.69% | 0.579815 |
| Class-weighted | 12 | 51.98% | 0.478370 |
| Combined | 37 | 59.39% | 0.548947 |

Augmentation achieved the highest validation Macro F1.
It improved accuracy by 11.10 percentage points and
Macro F1 by 12.39 percentage points over the baseline.

Class weighting improved minority-class recall in some cases
but did not improve overall Macro F1 over the deeper reference.

A total of 240 completed epochs were included in the comparison.

## 9. Frozen Model Selection

Selected model: augmentation.
Architecture: Deeper CNN.
Selected epoch: 31.
Trainable parameters: 877287.

The model was selected using validation Macro F1 before
test inference.

Selection record: results/selection/final_model.json

Checkpoint: checkpoints/augmentation/best_model.pth

## 10. Test Dataset Leakage Audit

The frozen model was evaluated after auditing all reserved
test images.

| Finding | Images |
|---|---:|
| Original test dataset | 7178 |
| Exact training-content overlap | 435 |
| Exact validation-content overlap | 121 |
| Total development-content overlap | 556 |
| Exact non-overlap test subset | 6622 |
| Internal test surplus duplicates | 86 |

Approximately 7.75 percent of test images matched retained
development content.

The original test partition was preserved and a secondary
exact non-overlap evaluation was reported.

## 11. Final Test Results

| Metric | Validation | Full test | Exact non-overlap |
|---|---:|---:|---:|
| Samples | 5487 | 7178 | 6622 |
| Accuracy | 62.69% | 62.66% | 61.51% |
| Macro precision | 0.616307 | 0.609023 | 0.576647 |
| Macro recall | 0.565653 | 0.568130 | 0.546063 |
| Macro F1 | 0.579815 | 0.580102 | 0.554639 |
| Weighted F1 | 0.621041 | 0.622571 | 0.610333 |

Full test correct predictions: 4498.
Exact non-overlap correct predictions: 4073.

Both evaluations used one prediction pass of the frozen model.
No test-based retraining or model selection was performed.

## 12. Per-Class Performance

| Expression | Full test F1 | Exact non-overlap F1 |
|---|---:|---:|
| Angry | 0.5390 | 0.5276 |
| Disgust | 0.4192 | 0.3306 |
| Fear | 0.4118 | 0.3929 |
| Happy | 0.8518 | 0.8506 |
| Neutral | 0.6016 | 0.5963 |
| Sad | 0.4882 | 0.4869 |
| Surprise | 0.7491 | 0.6977 |

Happy was the strongest class. Disgust and fear remained
difficult classes.

## 13. Automated Regression Tests

Member 1: 12 passed.
Member 2: 12 passed.
Member 3: 10 passed.

Total: 34 passed, zero failures and zero errors.

Saved metrics and checkpoints were verified without
repeating final test inference.

## 14. Contribution Files

- src/data/augmentation.py
- src/data/test_dataset.py
- src/training/class_weights.py
- src/training/experiments.py
- src/training/train.py
- src/training/select_best_model.py
- src/training/evaluate_test.py
- tests/test_member3.py
- results/experiments/augmentation/
- results/experiments/class_weighted/
- results/experiments/combined/
- results/comparison/final/
- results/selection/final_model.json
- results/test/

## 15. Member 4 Handover

Restore checkpoints/augmentation/best_model.pth from the
verified handover package.

Use results/selection/final_model.json as the authoritative
model configuration.

Inference requires 48 x 48 grayscale images, one input
channel, bilinear resizing, normalization mean 0.5 and
standard deviation 0.5.

Use the original seven-class mapping. Disable augmentation
during inference and load the model in evaluation mode.

Member 4 is responsible for face detection, webcam
integration, prediction display and application testing.

## 16. Experimental Limitations

The experiments used a single random seed. Statistical
significance has not been established.

Original test data overlaps development content. The secondary
subset retains internal duplicates and is not guaranteed to
be independent at the subject level.

Near-duplicate independence was not established. The original
test partition was also used in an earlier project.

Dataset results do not guarantee equivalent webcam accuracy.
Classifier scores do not establish a person's internal emotions.

## 17. Completion Status

Model optimization, controlled comparison, final model
selection, test evaluation and regression testing are complete.

Checkpoint distribution and repository integration remain
separate handover tasks.

Real-time application development is assigned to Member 4.
