"""Per-image evaluation for TransUNet baseline on DRIVE test set."""
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np, csv
from PIL import Image
from lib.extract_patches import load_data
from lib.metrics import Evaluate

SAVE = './experiments/ablation_Phase1/transunet_baseline'
RDIR = f'{SAVE}/result_img'
OUT_CSV = f'{SAVE}/per_image_metrics.csv'

# ── Load ground truth ──
imgs_ori, gts_ori, fovs_ori = load_data('./prepare_dataset/data_path_list/DRIVE/test.txt')
gts = gts_ori / 255.0
fovs = fovs_ori // 255
N = imgs_ori.shape[0]

results = []
for i in range(N):
    # Load raw prediction
    raw = np.array(Image.open(f'{RDIR}/Raw_{i+1:02d}.png')).astype(np.float32) / 255.0
    fov_mask = fovs[i, 0].astype(bool)
    gt_vals = gts[i, 0][fov_mask].astype(int)

    # AUC with soft probabilities
    e_auc = Evaluate()
    e_auc.add_batch(gt_vals, raw[fov_mask])
    auc = e_auc.auc_roc()

    # Binary metrics at threshold 0.5
    pred_bin = (raw > 0.5).astype(np.float32)[fov_mask]
    e_bin = Evaluate()
    e_bin.add_batch(gt_vals, pred_bin)
    _, acc, sp, se, prec = e_bin.confusion_matrix()
    f1 = e_bin.f1_score()

    results.append({
        'image': f'{i+1:02d}',
        'AUC': f'{auc:.4f}',
        'F1': f'{f1:.4f}',
        'Acc': f'{acc:.4f}',
        'SE': f'{se:.4f}',
        'SP': f'{sp:.4f}',
        'Precision': f'{prec:.4f}'
    })

# ── Save CSV ──
with open(OUT_CSV, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['image', 'AUC', 'F1', 'Acc', 'SE', 'SP', 'Precision'])
    writer.writeheader()
    writer.writerows(results)

# Print summary
aucs = [float(r['AUC']) for r in results]
f1s  = [float(r['F1']) for r in results]
accs = [float(r['Acc']) for r in results]
ses  = [float(r['SE']) for r in results]
sps  = [float(r['SP']) for r in results]
precs= [float(r['Precision']) for r in results]

print(f'{"Img":>5s}  {"AUC":>8s}  {"F1":>8s}  {"Acc":>8s}  {"SE":>8s}  {"SP":>8s}  {"Prec":>8s}')
print('-' * 64)
for r in results:
    print(f'  {r["image"]}   {r["AUC"]}  {r["F1"]}  {r["Acc"]}  {r["SE"]}  {r["SP"]}  {r["Precision"]}')
print('-' * 64)
print(f'  AVG   {np.mean(aucs):.4f}  {np.mean(f1s):.4f}  {np.mean(accs):.4f}  {np.mean(ses):.4f}  {np.mean(sps):.4f}  {np.mean(precs):.4f}')
print(f'  STD   {np.std(aucs):.4f}  {np.std(f1s):.4f}  {np.std(accs):.4f}  {np.std(ses):.4f}  {np.std(sps):.4f}  {np.std(precs):.4f}')
print(f'\nSaved: {OUT_CSV}')
