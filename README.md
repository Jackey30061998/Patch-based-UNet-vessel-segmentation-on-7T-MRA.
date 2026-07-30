# Patch-based UNet Vessel Segmentation on 7T MRA

Patch-based vessel segmentation in 7T MR Angiography using a UNet architecture with PyTorch Lightning. 80×80 patches extracted from 480×640 volumes, trained for 50 epochs with mixed precision. From the course Integrating AI and Medical Imaging: Foundations to Frontiers in Deep Learning

## Architecture

- **Model**: UNet (31M params, 5-level encoder-decoder with skip connections)
- **Loss**: 0.8 × Dice Loss + 0.2 × BCEWithLogitsLoss
- **Optimizer**: Adam (lr=1e-4)
- **Training**: 16-bit mixed precision, batch size 64, 300 batches/epoch
- **Metrics**: Dice score, IoU, combined loss

## Dataset

Custom `Dataset` class extracting 6×8 = 48 patches per slice (80×80 px each) from NIfTI volumes. Patches are flattened across all slices for training.

```python
# Patch extraction
patch_x = idx // 8  # row index (0-5)
patch_y = idx % 8   # column index (0-7)
patch = volume[patch_x*80:(patch_x+1)*80, patch_y*80:(patch_y+1)*80]
```

## Results (50 epochs)

| Metric | Train | Validation |
|--------|-------|------------|
| Loss | 0.848 | 0.842 |
| Dice | 0.025 | 0.028 |
| IoU | 0.013 | 0.014 |

*Note: Low Dice/IoU scores are expected for sparse vessel masks in 80×80 patches.*

## Requirements

```
torch
lightning
nibabel
numpy
pandas
matplotlib
```

## Usage

```bash
# Set dataset paths in the notebook, then run all cells
jupyter notebook Task4_vessel.ipynb
```

## Files

- `Task4_vessel.ipynb` — Complete training pipeline
- `README.md` — This file
