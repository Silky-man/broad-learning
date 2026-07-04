# Broad Learning System (BLS) - Agent Guide

## Project Overview
Python implementation of Broad Learning System (BLS) for pattern recognition. Research/academic codebase with no formal testing or build infrastructure.

## Core Files
- `BroadLearningSystem.py` - Main BLS implementation with all variants
- `Demo4BLS.py` - Demo script with MNIST dataset (canonical usage example)
- `v1BroadLearningSystem.py` - Variant without sparse input processing
- `v2BroadLearningSystem.py` - Variant with unified sparse output
- `res34.py` - ResNet34 feature extraction + BLS
- `minist_test.py` - Convolutional autoencoder + BLS (requires Keras/TF)
- `vggFeatureExtract.py` - VGGFace feature extraction + BLS

## Dependencies
Core (for `BroadLearningSystem.py` and `Demo4BLS.py`):
- numpy
- scipy
- scikit-learn

Additional (for feature extraction files):
- keras, tensorflow, opencv-python

**No requirements.txt or package manager config exists.**

## Running
```bash
# Main demo (requires MNIST dataset at ./bls_python/dataset/mnist.mat)
python Demo4BLS.py

# Other scripts
python res34.py
python minist_test.py
```

## Data Requirements
- `Demo4BLS.py` expects MNIST at `./bls_python/dataset/mnist.mat`
- `res34.py` expects image directories at `/home/xgd/图片/carkeras/{train,val,test}`
- `minist_test.py` downloads MNIST via Keras, writes CSV to `/home/xgd/lijiawei/`

**Hardcoded paths in `res34.py`, `minist_test.py`, and `writeCSV.py` will fail on different systems.**

## Key Functions (BroadLearningSystem.py)
| Function | Purpose |
|----------|---------|
| `BLS()` | Basic broad learning |
| `BLS_AddEnhanceNodes()` | Incremental enhancement nodes |
| `BLS_AddFeatureEnhanceNodes()` | Incremental feature + enhancement nodes |
| `bls_train_input()` | Incremental input patterns |
| `bls_train_inputenhance()` | Incremental input + enhancement nodes |

## Code Conventions
- Chinese comments throughout (author: HAN_RUIZHI)
- No type hints, no docstrings beyond headers
- All functions return `(test_acc, test_time, train_acc, train_time)` as numpy arrays
- Parameters: `s` (shrinkage), `C` (regularization), `N1` (nodes/window), `N2` (windows), `N3` (enhancement nodes)

## Common Pitfalls
1. **No importable package structure** - Files import each other directly by filename
2. **Hardcoded absolute paths** - `res34.py`, `minist_test.py`, `writeCSV.py` won't run elsewhere
3. **Binary files** - `vggFeatureExtract.py` and `writeCSV.py` appear to be binary/corrupted
4. **No tests** - No test suite exists
5. **No linting/formatting** - No config files for any code quality tools
