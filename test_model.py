"""Test any model on DRIVE test set — raw predictions + per-image metrics.

Usage:
    python test_model.py transunet baseline
    python test_model.py ours_full full
    python test_model.py ours_full_dir_loss dir_loss
    python test_model.py ours_full_crossscan crossscan
"""
import sys, os, argparse
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np, torch, csv
from torch.utils.data import DataLoader
from PIL import Image
from lib.extract_patches import extract_ordered_overlap, recompone_overlap, load_data
from lib.pre_processing import my_PreProc
from lib.metrics import Evaluate

# ── Model factory ──
MODELS = {
    'transunet': {
        'save': 'ablation_Phase1/transunet_baseline',
        'builder': lambda: _build_vitseg(),
    },
    'ours_full': {
        'save': 'ablation_Phase1/ours_full',
        'builder': lambda: _build_hybrid('gated'),
    },
    'ours_full_dir_loss': {
        'save': 'ablation_Phase1/ours_full_dir_loss',
        'builder': lambda: _build_hybrid('gated'),
    },
    'ours_full_crossscan': {
        'save': 'ablation_Phase1/ours_full_crossscan',
        'builder': lambda: _build_crossscan(),
    },
}

def _build_vitseg():
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg, CONFIGS as CONFIGS_ViT_seg
    config = CONFIGS_ViT_seg['R50-ViT-B_16']
    config.n_classes = 2; config.n_skip = 3; config.patches.grid = (14, 14)
    return ViT_seg(config, img_size=224, num_classes=2).cuda()

def _build_hybrid(fusion_type):
    from train_updated import create_model
    class A:
        vit_name='R50-ViT-B_16'; img_size=224; vit_patches_size=16
        n_skip=3; use_hybrid=True; use_direction_attention=True
        attention_type='channel'; attention_reduction=16; num_directions=4
        hybrid_d_state=16; hybrid_d_model=256; hybrid_num_layers=2
        hybrid_num_heads=8; hybrid_fusion_type=fusion_type
        use_direction_loss=False; classes=2; n_classes=2
    return create_model(A, torch.device('cuda'))

def _build_crossscan():
    from train_cross_scan import create_model
    class A:
        vit_name='R50-ViT-B_16'; img_size=224; vit_patches_size=16
        n_skip=3; use_hybrid=True; use_direction_attention=True
        attention_type='channel'; attention_reduction=16; num_directions=4
        hybrid_d_state=16; hybrid_d_model=256; hybrid_num_layers=2
        use_direction_loss=False; classes=2; n_classes=2
    return create_model(A, torch.device('cuda'))

# ── Main ──
parser = argparse.ArgumentParser()
parser.add_argument('model', choices=list(MODELS.keys()))
parser.add_argument('name', help='output subfolder name (e.g. baseline, dir_loss)')
args = parser.parse_args()

cfg = MODELS[args.model]
SAVE = f'./experiments/{cfg["save"]}'
OUT_DIR = f'{SAVE}/eval/{args.name}'
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 32
STRIDE = 16
PATCH_SIZE = 224

# ── Model ──
print(f"Loading {args.model}...", flush=True)
net = cfg['builder']()
ckpt = torch.load(f'{SAVE}/epoch_020_model.pth', map_location='cuda')
net.load_state_dict(ckpt['net'], strict=False)
net = net.cuda().eval()
torch.backends.cudnn.benchmark = True
print(f"  epoch {ckpt['epoch']}, {sum(p.numel() for p in net.parameters()):,} params", flush=True)

# ── Data ──
imgs_ori, gts_ori, fovs_ori = load_data('./prepare_dataset/data_path_list/DRIVE/test.txt')
imgs = my_PreProc(imgs_ori)
gts = gts_ori / 255.0
fovs = fovs_ori // 255
N, H, W = imgs.shape[0], imgs.shape[2], imgs.shape[3]

# ── Inference + Save raw predictions ──
print("Inference...", flush=True)
for i in range(N):
    img = imgs[i:i+1]
    pad_h = (STRIDE - (H - PATCH_SIZE) % STRIDE) % STRIDE
    pad_w = (STRIDE - (W - PATCH_SIZE) % STRIDE) % STRIDE
    if pad_h > 0 or pad_w > 0:
        img = np.pad(img, ((0,0),(0,0),(0,pad_h),(0,pad_w)), mode='reflect')

    patches = extract_ordered_overlap(img, PATCH_SIZE, PATCH_SIZE, STRIDE, STRIDE)
    preds = []
    for (batch,) in DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(patches).float()),
                                batch_size=BATCH_SIZE, shuffle=False):
        with torch.no_grad():
            out = net(batch.cuda())
        preds.append(out[:, 1].detach().cpu().numpy())

    pred = recompone_overlap(np.expand_dims(np.concatenate(preds), 1),
                              H + pad_h, W + pad_w, STRIDE, STRIDE)[0, 0, :H, :W]
    Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8)).save(f'{OUT_DIR}/Raw_{i+1:02d}.png')
    print(f"  [{i+1}/{N}]", flush=True)

# ── Per-image metrics ──
print("Evaluating...", flush=True)
results = []
for i in range(N):
    raw = np.array(Image.open(f'{OUT_DIR}/Raw_{i+1:02d}.png')).astype(np.float32) / 255.0
    fov_mask = fovs[i, 0].astype(bool)
    gt_vals = gts[i, 0][fov_mask].astype(int)

    e_auc = Evaluate()
    e_auc.add_batch(gt_vals, raw[fov_mask])
    auc = e_auc.auc_roc()

    pred_bin = (raw > 0.5).astype(np.float32)[fov_mask]
    e_bin = Evaluate()
    e_bin.add_batch(gt_vals, pred_bin)
    _, acc, sp, se, prec = e_bin.confusion_matrix()
    f1 = e_bin.f1_score()

    results.append({
        'image': f'{i+1:02d}',
        'AUC': f'{auc:.4f}', 'F1': f'{f1:.4f}', 'Acc': f'{acc:.4f}',
        'SE': f'{se:.4f}', 'SP': f'{sp:.4f}', 'Precision': f'{prec:.4f}'
    })

# ── Save CSV ──
metrics_fields = ['image','AUC','F1','Acc','SE','SP','Precision']
avg_row = {'image': 'AVG'}
for m in metrics_fields[1:]:
    avg_row[m] = f"{np.mean([float(r[m]) for r in results]):.4f}"

csv_path = f'{OUT_DIR}/metrics.csv'
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=metrics_fields)
    w.writeheader()
    w.writerows(results)
    w.writerow(avg_row)

# ── Print ──
aucs = [float(r['AUC']) for r in results]
f1s  = [float(r['F1'])  for r in results]
print(f'\n=== {args.name} ===')
print(f'  AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}')
print(f'  F1:  {np.mean(f1s):.4f} ± {np.std(f1s):.4f}')
print(f'Saved: {csv_path} (含 AVG 平均行)')
print(f'Images: {OUT_DIR}/Raw_*.png')
