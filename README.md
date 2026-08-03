# RoES-Fusion

Official source code for **“RoES: Rotational Equivariant Selective-frequency Fusion for Multimodal Images.”**

This repository contains the model implementation, CUDA selective-scan kernels, training pipeline, loss functions, evaluation metrics, and configuration files used by RoES-Fusion. Datasets and trained checkpoints are not included.

## Repository structure

```text
config/       Model, training, validation, and loss configuration
models/       RoES-Fusion architecture and supporting modules
utils/        Dataset loading, metrics, and configuration utilities
train.py      Training and validation entry point
environment.yml
```

## Environment

The supplied Conda environment targets Python 3.12, PyTorch with CUDA, and an NVIDIA GPU.

```bash
conda env create -f environment.yml
conda activate RoES
```

Build the bundled selective-scan CUDA extensions after activating the environment:

```bash
cd models/modules/spectral_vmamba_module/kernels/selective_scan
pip install .
cd ../../../../..
```

Ensure that the installed NVIDIA driver, CUDA toolkit, and PyTorch build are mutually compatible.

## Data preparation

Prepare paired infrared and visible-light images with matching filenames, then set these fields in `config/Common.yaml`:

```yaml
Data:
  train_ir_path: "/path/to/train/infrared"
  train_vis_path: "/path/to/train/visible"
  val_ir_path: "/path/to/validation/infrared"
  val_vis_path: "/path/to/validation/visible"
```

The loader converts infrared images to grayscale and visible images to YCbCr. Only filenames present in both input directories are used.

## Training

Review the model and optimization settings in `config/`, then run from the repository root:

```bash
python train.py
```

Checkpoints are written under `checkpoints/` by default. Set `Training.Main.Resume` and `Training.Main.Resume_Checkpoint` in `config/Common.yaml` to resume an interrupted run.

## License and third-party components

This repository is distributed under the Mozilla Public License 2.0; see [LICENSE](LICENSE). Some bundled components retain separate upstream copyright and license terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the notices embedded in the relevant source files.

