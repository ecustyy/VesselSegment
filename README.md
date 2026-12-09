# Direction-Aware Hybrid Architecture for Retinal Vessel Segmentation

Official code for the paper
"Direction-Aware Hybrid Architecture for Retinal Vessel Segmentation".

## Directory structure

- `train_cross_scan.py` — main training script (final model, with Cross-Scan Mamba bottleneck)
- `test.py` / `test_model.py` — evaluation scripts
- `eval_per_image.py` — per-image evaluation
- `config.py` / `config_updated.py` — configuration
- `function.py` — data loading and training utilities
- `networks/` — model definitions
  - `vit_seg_modeling.py`, `vit_seg_modeling_resnet_skip.py`, `vit_seg_configs.py` — Vision Transformer (R50-ViT-B/16)
  - `direction_aware_attention.py` — Transformer/Convolution Direction Attention
  - `direction_aware_hybrid.py` — hybrid CNN-Mamba-Transformer bottleneck
  - `cross_scan_mamba.py` — four-direction cross-scan Mamba
  - `mamba_block.py` — S6 block
  - `transunet_modeling.py`, `transunet_configs.py` — TransUNet baseline
- `lib/` — utilities (dataset, patch extraction, preprocessing, metrics, post-processing)
- `lib/losses/` — loss functions (cross-entropy, direction consistency loss)
- `models/` — baseline models (U-Net family, LadderNet, DenseUNet)
- `prepare_dataset/` — data path lists (DRIVE / STARE)

## Requirements

- Python 3.7+
- PyTorch 1.13+ with CUDA
- numpy, Pillow, scikit-image, tqdm, tensorboardX

## Training

Train the final model (Ours Full + dynamic direction consistency loss) on DRIVE:

```bash
python train_cross_scan.py \
    --save ablation_Phase1/ours_full_crossscan_dir_loss \
    --train_data_path_list ./prepare_dataset/data_path_list/DRIVE/train.txt \
    --test_data_path_list ./prepare_dataset/data_path_list/DRIVE/test.txt \
    --N_epochs 50 --batch_size 8 \
    --use_hybrid --use_direction_attention --use_direction_loss \
    --direction_loss_weight 0.1
```

Note: the data path lists under `prepare_dataset/data_path_list/` contain
absolute paths; please update them to match your local dataset location
before training.

## Evaluation

```bash
python test_model.py ours_full_crossscan_dir_loss dir_loss
```

## Pretrained models

The pretrained model checkpoints (`.pth` files) are not included in this
repository because of their large file size. If you need the trained model
weights (DRIVE / STARE), please contact the corresponding author
(yuyang@sdju.edu.cn), and they will be sent to you by email.

## Citation

If you use this code, please cite our paper.
