# Member 2 - Model Training and Controlled Experiments

## 1. Contribution Overview

Member: Udesh

Module: PUSL3123 - Artificial Intelligence and Machine Learning

Project: Real-Time Facial Expression Recognition

Development branch: feature/model-training

This contribution implements the reusable model training and
evaluation pipeline, baseline CNN training, deeper CNN architecture
experiment and dropout regularization experiment.

## 2. Development Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.14.0 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA runtime | 13.0 |
| GPU | NVIDIA GeForce RTX 2050 |
| VRAM | 4 GB |
| RAM | 15.71 GB |

An existing verified Python virtual environment was reused.

The following non-critical dependency differences were recorded:

| Package | Required | Installed |
|---|---|---|
| filelock | 4.6.1 | 4.2.4 |
| pyparsing | 3.3.4 | 3.3.3 |

The training configuration files record the actual installed
dependency versions and source Git commits for each experiment.

Critical model-training dependency versions matched the project
requirements.

## 3. Dataset Compatibility

The coursework FER2013 dataset was copied and verified using
SHA-256 fingerprints.

The development dataset was regenerated using Member 1's
duplicate filtering and stratified partitioning implementation.

| Partition | Images |
|---|---:|
| Training | 21,947 |
| Validation | 5,487 |
| Eligible development images | 27,434 |
| Reserved test dataset | 7,178 |

All three development manifest fingerprints matched Member 1's
recorded fingerprints.

Original dataset files and Member 1's research records were preserved.

No held-out test predictions were generated.

## 4. Shared Experimental Configuration

| Hyperparameter | Configuration |
|---|---|
| Epochs | 40 |
| Batch size | 64 |
| Random seed | 42 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Scheduler | CosineAnnealingLR |
| Minimum learning rate | 0.00001 |
| Training loss | Cross-entropy |
| Validation loss | Unweighted cross-entropy |
| Selection metric | Validation Macro F1 |
| Tie-breaking rule | Earliest epoch |
| DataLoader workers | 0 |

The same development partitions, preprocessing, training budget
and selection metric were used across the three experiments.

Seed initialization and deterministic cuDNN settings were used
to improve reproducibility.

Exact reproducibility across different hardware and software
environments is not guaranteed.

## 5. Training Pipeline Implementation

The reusable training implementation includes:

- Shared experimental configuration.
- Reproducible seed initialization.
- AdamW optimizer construction.
- Cosine learning-rate scheduling.
- Training and validation epoch loops.
- Fixed seven-class classification metrics.
- Class-weighted training loss compatibility.
- Unweighted validation loss enforcement.
- Epoch-level training history.
- Validation-based checkpoint selection.
- Strict checkpoint restoration and metric verification.

The saved checkpoints contain model weights and experimental
metadata rather than optimizer and scheduler resume state.

Interrupted runs cannot be resumed exactly from the checkpoint.

## 6. Baseline CNN

The baseline architecture was supplied by Member 1.

It contains two convolutional layers, two max-pooling layers,
a 128-unit hidden classifier and seven output logits.

Trainable parameters: 1,199,495.

Completed epochs: 40.

Selected epoch: 6.

| Metric | Validation result |
|---|---:|
| Loss | 1.352654 |
| Accuracy | 51.5947% |
| Macro precision | 48.5238% |
| Macro recall | 44.6074% |
| Macro F1 | 45.5944% |
| Weighted F1 | 50.8770% |

Training duration was approximately 566.30 seconds.

Peak allocated GPU memory was 93.93 MiB.

## 7. Deeper CNN Experiment

The deeper architecture contains three convolutional blocks,
with two convolutional layers per block.

The feature channel sizes are 32, 64 and 128.

Each block uses ReLU activations and max pooling.

Trainable parameters: 877,287.

Completed epochs: 40.

Selected epoch: 12.

| Metric | Validation result |
|---|---:|
| Loss | 1.990327 |
| Accuracy | 53.7999% |
| Macro precision | 50.3274% |
| Macro recall | 47.5085% |
| Macro F1 | 48.4404% |
| Weighted F1 | 53.6621% |

Training duration was approximately 1038.39 seconds.

Peak allocated GPU memory was 130.30 MiB.

Compared with the baseline, the deeper architecture increased
validation accuracy by 2.2052 percentage points and Macro F1
by 2.8460 percentage points.

The architecture also reduced the number of trainable parameters
by approximately 26.86 percent.

This experiment changes the convolutional depth, feature channels
and spatial dimensions as an architecture-level intervention.
It does not isolate depth independently of every other
architectural choice.

The selected checkpoint exhibited a substantial gap between
training and validation accuracy, indicating overfitting.

## 8. Dropout CNN Experiment

The original baseline model was extended with a dropout layer
after the hidden classifier activation.

Dropout probability: 0.5.

Trainable parameters: 1,199,495.

Completed epochs: 40.

Selected epoch: 21.

| Metric | Validation result |
|---|---:|
| Loss | 1.677563 |
| Accuracy | 52.0139% |
| Macro precision | 54.1274% |
| Macro recall | 43.9075% |
| Macro F1 | 44.9754% |
| Weighted F1 | 51.5887% |

Training duration was approximately 635.24 seconds.

Peak allocated GPU memory was 93.93 MiB.

The dropout model retained the baseline parameter count and
matching initial trainable weights under the same seed.

Accuracy increased by 0.4192 percentage points relative to the
baseline, while Macro F1 decreased by 0.6190 percentage points.

Dropout did not improve the primary selection metric in this run.

## 9. Consolidated Model Comparison

| Model | Epoch | Accuracy | Macro F1 | Parameters |
|---|---:|---:|---:|---:|
| Baseline | 6 | 51.5947% | 45.5944% | 1199495 |
| Deeper | 12 | 53.7999% | 48.4404% | 877287 |
| Dropout | 21 | 52.0139% | 44.9754% | 1199495 |

The deeper architecture currently achieves the highest validation
accuracy and Macro F1 among the three completed experiments.

This ranking is provisional. The final group model must be
selected only after Member 3's remaining experiments.

## 10. Per-Class F1 Comparison

| Expression | Baseline | Deeper | Dropout |
|---|---:|---:|---:|
| Angry | 0.4162 | 0.4355 | 0.4144 |
| Disgust | 0.2264 | 0.2783 | 0.1429 |
| Fear | 0.3420 | 0.3831 | 0.3615 |
| Happy | 0.7201 | 0.7730 | 0.7351 |
| Neutral | 0.4894 | 0.4888 | 0.4950 |
| Sad | 0.3917 | 0.4144 | 0.4012 |
| Surprise | 0.6058 | 0.6177 | 0.5982 |

Disgust remains a difficult minority class.

The dropout model achieved high disgust precision but very
low recall, showing that accuracy alone is insufficient
for balanced model selection.

## 11. Saved Checkpoint Fingerprints

The following validation-selected checkpoints were verified.

| Model | SHA-256 |
|---|---|
| Baseline | 54fc54f08d0665e2fc9275d99332c3d1a6ae61ef72c721a7cbaa432ba22f210a |
| Deeper | bdd81d676cdfb22ad4fe79d485e06325af6b6fc2121f95b4cd1f4dda42220876 |
| Dropout | faacc0bb48bcff449c060bdb7bfaf7f74ec15922627c8e68d7a88657ebc8c0be |

Checkpoint identities, selected epochs, model state and restored
validation metrics were verified for all three experiments.

## 12. Evaluation and Comparison Outputs

Each completed model has an independent result directory
under `results/experiments/`.

The outputs include:

- Training configuration.
- Epoch history.
- Training summary.
- Classification report.
- Confusion matrix.
- Loss curves.
- Accuracy curves.
- Macro F1 curves.
- Evaluation summary.

The consolidated comparison directory is:

`results/comparison/member2/`

It contains eight output files, including model and per-class
comparison tables and comparative graphs.

## 13. Automated Regression Testing

Member 1 regression tests: 12 passed.

Member 2 regression tests: 12 passed.

Combined tests: 24 passed.

Failures: 0.

Errors: 0.

Observed combined runtime: 1.574 seconds.

The saved experiment integrity tests require the original
baseline, deeper and dropout checkpoints to be available locally.

Run all tests from the repository root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## 14. Contribution Files

```text
src/
    models/
        deeper_cnn.py
        dropout_cnn.py
    training/
        config.py
        metrics.py
        engine.py
        experiments.py
        train.py
        evaluate.py
        compare_models.py

tests/
    test_member2.py

results/
    experiments/
        baseline/
        deeper/
        dropout/
    comparison/
        member2/

docs/
    member2.md
```

The trained model checkpoints are distributed separately using
a verified handover archive.

Dataset files and virtual environments remain excluded from Git.

## 15. Member 3 Handover Instructions

Member 3 should update the repository after this contribution
has been merged into main.

Create a new development branch for data augmentation,
class imbalance experiments and final model selection.

Prepare the same coursework dataset locally and regenerate
the development manifests using Member 1's implementation.

The generated manifest fingerprints must match the recorded
fingerprints in `results/splits/split_config.json`.

Restore all three trained checkpoints to their original paths:

```text
checkpoints/baseline/best_model.pth
checkpoints/deeper/best_model.pth
checkpoints/dropout/best_model.pth
```

Verify the checkpoint SHA-256 fingerprints before loading.

Run the combined regression tests before implementing new
experiments.

Extend `src/training/experiments.py` with new experiment
registrations while preserving the baseline, deeper and
dropout registrations.

Training-only augmentation can be supplied through
`train_transform_factory`.

Class-weighted loss can be supplied through
`training_criterion_factory`, using class counts calculated
only from the verified training partition.

Record the actual augmentation configuration and class weights
in the corresponding experimental metadata.

Keep shared training settings and validation preprocessing
consistent for the controlled experiments.

Example commands:

```powershell
python -m src.training.train --model augmentation --run-type smoke

python -m src.training.train --model augmentation --run-type full

python -m src.training.evaluate --model augmentation
```

These commands become available after Member 3 registers the
corresponding experiment.

The final model must be selected using validation Macro F1.
The selected checkpoint must be frozen before held-out test
evaluation.

## 16. Experimental Limitations

All three experiments were performed using a single random seed.
Statistical significance has not been established.

The deeper architecture showed improved validation performance
but also evidence of substantial overfitting.

Dropout did not improve the primary selection metric in the
observed experimental run.

Class imbalance and low minority-class recall remain unresolved.

The original test partition was used during an earlier separate
project implementation and is therefore not historically unseen
by all group members.

For the current project, no held-out test predictions or test-based
model selection were performed during this contribution.

Results from the earlier project should not be interpreted as
controlled comparisons with the current filtered development dataset.

## 17. Completion Status

- Reusable training pipeline: Completed.
- Reusable evaluation pipeline: Completed.
- Baseline CNN experiment: Completed.
- Deeper CNN experiment: Completed.
- Dropout CNN experiment: Completed.
- Consolidated comparison: Completed.
- Combined regression testing: Completed.
- Trained checkpoint verification: Completed.

Total completed training epochs: 120.

Final group model selection and held-out evaluation are
reserved for Member 3.
