# Member 1 - Data Pipeline and Baseline CNN

## 1. Contribution Overview

**Module:** PUSL3123 - Artificial Intelligence and Machine Learning

**Project:** Real-Time Facial Expression Recognition

**Member:** Rehan Kahawita

**Development branch:** feature/data-pipeline

This contribution establishes the dataset preparation pipeline,
reproducible development partitions, shared image preprocessing,
PyTorch DataLoaders and baseline CNN architecture.

The baseline is intended to provide a consistent reference for
controlled model improvement experiments.

## 2. Development Environment

The implementation was verified using the following environment.

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.14.6 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA runtime | 13.0 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 6 GB |
| Virtual environment | .venv |

Dependency imports, CUDA availability and actual GPU computation
were verified before implementing the data pipeline.

## 3. Dataset Organisation

The project uses the FER2013 dataset provided for the coursework.

The original dataset contains 35,887 grayscale facial images,
distributed across seven expression categories.

| Partition | Images |
|---|---:|
| Original training dataset | 28,709 |
| Original test dataset | 7,178 |
| Total | 35,887 |

The original dataset is preserved locally using the following layout.

```text
data/
    train/
        angry/
        disgust/
        fear/
        happy/
        neutral/
        sad/
        surprise/
    test/
        angry/
        disgust/
        fear/
        happy/
        neutral/
        sad/
        surprise/
```

The dataset and virtual environment are excluded from Git version
control.

## 4. Dataset Integrity Audit

Implemented in `src/data/data_analysis.py`.

All 28,709 development images were decoded and verified.

| Audit measurement | Result |
|---|---:|
| Valid training images | 28,709 |
| Invalid images | 0 |
| Image dimensions | 48 x 48 |
| Image mode | Grayscale |
| Unique file hashes | 27,473 |
| Unique pixel hashes | 27,473 |
| Exact duplicate groups | 1,035 |
| Surplus duplicate images | 1,236 |
| Conflicting-label groups | 39 |
| Images in conflicting-label groups | 107 |

SHA-256 hashes were calculated for both the original file content
and decoded image pixels.

For groups containing identical pixels and the same class label,
the lexicographically first image path was retained.

For groups containing identical pixels with conflicting labels,
all images in the group were excluded from development.

No original images were deleted or modified.

## 5. Development Dataset Filtering

| Measurement | Images |
|---|---:|
| Original development images | 28,709 |
| Conflicting-label exclusions | 107 |
| Same-label duplicate exclusions | 1,168 |
| Total exclusions | 1,275 |
| Eligible development images | 27,434 |

The filtering policy prevents exact duplicate content from appearing
in both development partitions.

This does not establish subject-level independence or eliminate all
possible near-duplicate images.

The original class imbalance ratio was approximately 16.55:1.
After filtering, the ratio increased to approximately 18.69:1.

Class imbalance remains an important limitation and is addressed
through subsequent controlled experiments.

## 6. Stratified Dataset Partitioning

Implemented in `src/data/split_dataset.py`.

The eligible development dataset was divided using an 80:20
stratified split with random seed 42.

| Class | Label | Training | Validation | Total |
|---|---:|---:|---:|---:|
| Angry | 0 | 3066 | 767 | 3833 |
| Disgust | 1 | 303 | 76 | 379 |
| Fear | 2 | 3108 | 777 | 3885 |
| Happy | 3 | 5668 | 1417 | 7085 |
| Neutral | 4 | 3894 | 973 | 4867 |
| Sad | 5 | 3773 | 943 | 4716 |
| Surprise | 6 | 2135 | 534 | 2669 |
| Total | | 21947 | 5487 | 27434 |

Verification confirmed:

- Zero shared image paths between partitions.
- Zero shared file hashes between partitions.
- Zero shared pixel hashes between partitions.
- All seven expression classes are represented.
- All eligible images are assigned to a partition.
- Repeated splitting with the same seed produces identical results.

The original test dataset remains reserved for final evaluation.

## 7. Manifest Fingerprints

Image-level manifests are generated locally under `data/_splits/`.

Expected SHA-256 fingerprints:

| Manifest | SHA-256 |
|---|---|
| train_manifest.csv | 1bea86511f231bc55567ac6728595453cfa4f2a971e337c713bbaa4b47ecf4cf |
| validation_manifest.csv | 6aea969da91ccde1281c3fef91928736be75948988a86da184777fa08fd226d4 |
| split_manifest.csv | c81d07e90f9ea013425f72ba042256ad94a20ef3acdf0ac1b4d6ad2a3e19793c |

The tracked `results/splits/split_config.json` records the
partition configuration and expected manifest fingerprints.

All subsequent experiments must use these development partitions.

## 8. Image Preprocessing

Implemented in `src/data/preprocessing.py`.

| Setting | Value |
|---|---|
| Colour mode | Grayscale |
| Image dimensions | 48 x 48 |
| Input channels | 1 |
| Resize interpolation | Bilinear |
| Tensor datatype | Float32 |
| Normalization mean | 0.5 |
| Normalization standard deviation | 0.5 |
| Normalized range | -1 to 1 |

Fixed normalization is used for consistency across model training,
validation and later real-time inference.

Random augmentation is not part of the baseline preprocessing.

## 9. PyTorch Dataset and DataLoaders

Implemented in `src/data/dataset.py`.

The dataset implementation loads images from the verified
development manifests and checks their recorded SHA-256 identities.

| DataLoader setting | Training | Validation |
|---|---|---|
| Images | 21947 | 5487 |
| Batch size | 64 | 64 |
| Batches | 343 | 86 |
| Shuffle | Enabled | Disabled |
| Workers | 0 | 0 |
| Drop last batch | False | False |

The default worker count is zero for Windows compatibility.

The DataLoader interface accepts an optional training transform
for later augmentation experiments.

Validation preprocessing remains deterministic and cannot be
replaced through the development dataset interface.

The reserved test partition is rejected by this interface.

## 10. Baseline CNN Architecture

Implemented in `src/models/baseline_cnn.py`.

| Layer | Output |
|---|---|
| Input | 1 x 48 x 48 |
| Convolution and ReLU | 32 x 48 x 48 |
| Max pooling | 32 x 24 x 24 |
| Convolution and ReLU | 64 x 24 x 24 |
| Max pooling | 64 x 12 x 12 |
| Flatten | 9216 |
| Fully connected and ReLU | 128 |
| Classification output | 7 logits |

Total parameters: 1,199,495.

Trainable parameters: 1,199,495.

The baseline deliberately excludes batch normalization and dropout
to provide a controlled reference for subsequent improvements.

The final layer produces raw classification logits for use with
cross-entropy loss.

## 11. Model Integration Verification

The baseline architecture was verified using synthetic inputs
and actual FER2013 development batches.

All ten model integration smoke tests passed.

The tests verified:

- Model parameter count.
- Controlled baseline architecture.
- Convolutional feature dimensions.
- Classification output dimensions.
- Actual dataset forward pass.
- Cross-entropy loss.
- Finite gradients.
- Actual optimizer parameter updates.
- Validation inference.
- CPU and GPU inference compatibility.

Recorded peak allocated GPU memory: 158.74 MiB.

The observed single-batch smoke loss was 1.934678.

These measurements establish implementation functionality,
not trained model classification performance.

No permanent model checkpoint was saved.

## 12. Automated Regression Tests

Implemented in `tests/test_member1.py`.

| Test | Result |
|---|---|
| Image preprocessing | Passed |
| Dataset sizes | Passed |
| Partition integrity | Passed |
| Class mapping | Passed |
| Validation determinism | Passed |
| DataLoader configuration | Passed |
| Actual image batches | Passed |
| Batch reproducibility | Passed |
| Baseline architecture | Passed |
| Forward and backward pass | Passed |
| CPU and GPU compatibility | Passed |
| Audit and test partition protection | Passed |

Total tests: 12.

Failures: 0.

Errors: 0.

Observed runtime: 1.648 seconds on the development laptop.

The GPU comparison test is skipped when CUDA is unavailable.

Run the regression suite from the repository root:

```powershell
python -m unittest discover -s tests -p "test_member1.py" -v
```

## 13. Contribution Files

```text
src/
    data/
        data_analysis.py
        split_dataset.py
        preprocessing.py
        dataset.py
    models/
        baseline_cnn.py
tests/
    test_member1.py
results/
    data_analysis/
        class_distribution.csv
        class_distribution.png
        integrity_summary.json
    splits/
        class_mapping.csv
        split_config.json
        split_summary.csv
docs/
    member1.md
```

The image-level audit and split manifests are generated locally,
rather than committed to the repository.

## 14. Member 2 Handover

After the data-pipeline branch has been merged into main,
Member 2 should update the repository and prepare the same
coursework dataset in the local `data/` directory.

Use the project training environment and dependencies specified
in `requirements-training.txt`.

Run the following commands from the repository root:

```powershell
python -m src.data.data_analysis
python -m src.data.split_dataset
python -m src.models.baseline_cnn
python -m unittest discover -s tests -p "test_member1.py" -v
```

The generated manifest fingerprints must match the recorded
fingerprints in Section 7.

The training pipeline can import the existing components:

```python
from src.data.dataset import build_dataloaders
from src.models.baseline_cnn import build_baseline_model

train_loader, validation_loader = build_dataloaders(
    batch_size=64,
    seed=42,
)

model = build_baseline_model()
```

Member 2 is responsible for implementing the reusable training and
evaluation pipeline, full baseline training, checkpoint selection
and assigned model improvement experiments.

All subsequent experiments should retain the same development
partitions, class ordering and validation preprocessing.

## 15. Experimental Limitations

The baseline model has not undergone full training.

No classification accuracy, validation Macro F1 or held-out
test performance is claimed by this contribution.

The class distribution remains imbalanced.

Exact duplicate filtering does not guarantee the absence of
near-duplicate images or shared subject identities.

The previous project used the original reserved test partition.
Consequently, that partition is not historically unseen by the
group. For this new implementation, it must remain excluded
from model development, tuning and selection.

Results from the previous project and this new filtered
development split should not be treated as controlled comparisons.

## 16. Completion Status

- Repository initialization: Completed.
- Environment verification: Completed.
- Dataset preparation: Completed.
- Dataset integrity audit: Completed.
- Duplicate filtering: Completed.
- Stratified dataset partitioning: Completed.
- Image preprocessing: Completed.
- PyTorch DataLoaders: Completed.
- Baseline CNN architecture: Completed.
- Integration testing: Completed.
- Automated regression testing: Completed.

Full model training and final classification evaluation are
not included in the Member 1 implementation.
