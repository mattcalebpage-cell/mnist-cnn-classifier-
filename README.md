# MNIST CNN Classifier

A PyTorch convolutional neural network for handwritten digit classification. Developed through a staged, AI-assisted workflow with explicit review of machine learning design decisions.

## Results

The final model (L2 regularisation on weights only) achieved the following recorded results on the held-out 10,000-image MNIST test set:

| Metric | Result |
| --- | ---: |
| Test accuracy | 99.15% |
| Test cross-entropy loss | 0.0281 |
| Epochs | 5 |
| Training images | 54,000 |
| Validation images | 6,000 |

## Model architecture

| Layer | Output shape (excluding batch dimension) |
| --- | --- |
| Input | 1 × 28 × 28 |
| Conv 1 (16 filters), ReLU, MaxPool | 16 × 14 × 14 |
| Conv 2 (32 filters), ReLU, MaxPool | 32 × 7 × 7 |
| Conv 3 (64 filters), ReLU | 64 × 7 × 7 |
| Flatten | 3,136 |
| Fully connected, ReLU | 128 |
| Fully connected | 10 logits |

All convolutional layers use 3 × 3 kernels with padding of 1. The first two pooling layers use 2 × 2 windows.

## Training configuration

- Framework: PyTorch and torchvision
- Optimiser: Adam, learning rate 0.001
- Loss: cross-entropy
- Batch size: 64; seed: 42
- Input normalisation: MNIST mean 0.1307 and standard deviation 0.3081
- Final weight decay: 0.0001 on weights, zero on biases
- CPU or CUDA device selection

## Design decisions

**Dataset splitting.** I considered stratified sampling instead of a seeded random split, then checked the actual class proportions. The largest absolute difference between a digit's proportion in the original training pool and the validation set was 0.4917 percentage points (digit 7), so I retained the random split.

**Regularisation.** I reviewed the optimiser's original assumption that weight decay should apply to all parameters. I compared a baseline with no decay, all-parameter decay and weights-only decay. Separate optimiser parameter groups implement the final choice without penalising biases.

| Configuration | Final validation accuracy | Final validation loss |
| --- | ---: | ---: |
| No weight decay | 99.00% | 0.0339 |
| Weights and biases | 99.03% | 0.0348 |
| Weights only | 98.93% | 0.0353 |

These single-run differences are small. The experiments do not establish a statistically significant advantage for any configuration, and initialisation and random-state handling were not identical across every run.

## Run locally

Python 3 and a compatible PyTorch/torchvision installation are required. From the repository directory:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux (instead):
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter notebook mnist_cnn.ipynb
```

Run the cells from top to bottom. MNIST downloads automatically on the first run; an internet connection is required. The notebook trains three separate five-epoch models, then evaluates the final model on the test set.

The saved results are from the original CPU run; exact results may vary by environment. For GPU-specific installation, consult the PyTorch installation instructions for your platform.

## Development approach

Developed using an AI coding assistant, with staged approval of implementation choices, verification of tensor shapes and empirical checks of dataset balance. The portfolio notebook preserves the original experimental code and recorded outputs while presenting the workflow in a clearer structure.
