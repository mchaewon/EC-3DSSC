"""
Boundary-region SSC metrics and surface F-score from saved predictions (thesis Section 5.1, Eqs. 42-49).

  pred : {pred_root}/sequences/{seq}/predictions/{frame}.label  (tools/test.py --save-pred, original SemanticKITTI ids)
         or {frame}.npz (key 'pred', uint8 learning labels 0-19; tools/vis/infer_save.py)
  gt   : {gt_root}/{seq}/{frame}_1_1.npy  (255 = invalid)

Metrics (tools/eval/boundary_metrics.py):
  - boundary voxel : a valid GT voxel with at least one valid 6-neighbour of a different label
                     (class-to-empty and class-to-class transitions both count). Boundary / inner regions
                     come from the GT only, so they are the same for every evaluated model.
  - mIoU / mIoU_boundary / mIoU_inner : per-class IoU over all valid / GT-boundary / non-boundary voxels,
                     averaged over the 19 semantic classes, plus the dynamic (car ... motorcyclist, 8 classes)
                     and static (11 classes) groups.
  - F@tau          : class-wise surface F-score with an L1 voxel tolerance tau (0 or 1), averaged over classes.
Counts are summed over the whole split before any ratio is taken.

Every GT frame must have a prediction (no frame is skipped). The mIoU over all valid voxels equals the one
of dataset.evaluate; pass --compare-miou to check it against a value printed by tools/test.py.

Usage (from the repository root):
  python tools/test.py projects/configs/ecssc/ecssc.py <ckpt> --eval ssc --save-pred outputs/ecssc/labels
  python tools/eval/eval_boundary.py --pred outputs/ecssc/labels --out outputs/ecssc/boundary [--compare-miou 14.29]
  # under test-time motion blur: save the predictions with --blur-severity {1,2,3}, then evaluate them the same way
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'vis'))
import boundary_metrics as BM  # noqa: E402
import pred_io  # noqa: E402


def learning_lut(yaml_path):
    y = yaml.safe_load(open(yaml_path))
    lut = np.full(65536, -1, np.int64)
    for k, v in y['learning_map'].items():
        lut[k] = v
    return lut


def evaluate(pred_root, gt_dir, seq, lut, shape=(256, 256, 32)):
    gt_files = sorted(glob.glob(os.path.join(gt_dir, '*_1_1.npy')))
    if not gt_files:
        raise FileNotFoundError(f'no GT files in {gt_dir}')
    frames = [os.path.basename(f)[:-len('_1_1.npy')] for f in gt_files]
    missing = [f for f in frames if pred_io.pred_file(pred_root, seq, f) is None]
    if missing:
        raise RuntimeError(f'{len(missing)} GT frames have no prediction (first: {missing[:5]})')
    metrics = BM.BoundaryMetrics()
    t0 = time.time()
    for k, (fid, gf) in enumerate(zip(frames, gt_files)):
        pred = pred_io.load_pred(pred_root, seq, fid, lut)
        gt = BM.load_gt(gf)
        if gt.shape != tuple(shape) or pred.shape != tuple(shape):
            raise ValueError(f'{fid}: pred {pred.shape}, gt {gt.shape}, expected {shape}')
        metrics.add(pred, gt)
        if (k + 1) % 100 == 0:
            print(f'{k + 1}/{len(frames)} {time.time() - t0:.0f}s', flush=True)
    return metrics, frames


def summary_rows(res):
    rows = []
    for g in ('all', 'dynamic', 'static'):
        s = res['groups'][g]
        rows.append({'group': g,
                     'mIoU': 100 * s['miou_all'], 'mIoU_boundary': 100 * s['miou_boundary'],
                     'mIoU_inner': 100 * s['miou_inner'],
                     'F@0': 100 * s['mean_fscore@0'], 'F@1': 100 * s['mean_fscore@1']})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', required=True, help='prediction root ({pred}/sequences/{seq}/predictions/)')
    ap.add_argument('--out', required=True, help='output directory (boundary_metrics.json, boundary_per_class.csv)')
    ap.add_argument('--seq', default='08')
    ap.add_argument('--gt-root', default='dataset/semantickitti/labels')
    ap.add_argument('--label-yaml', default='preprocess/label/semantic-kitti.yaml')
    ap.add_argument('--compare-miou', type=float, default=None, help='mIoU (%%) printed by tools/test.py for the same predictions')
    a = ap.parse_args()
    os.chdir(ROOT)

    out_json = os.path.join(a.out, 'boundary_metrics.json')
    out_csv = os.path.join(a.out, 'boundary_per_class.csv')
    for p in (out_json, out_csv):
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; refusing to overwrite')

    metrics, frames = evaluate(a.pred, os.path.join(a.gt_root, a.seq), a.seq, learning_lut(a.label_yaml))
    res = metrics.stats()
    check = {'mIoU_all_valid_voxels': 100 * res['groups']['all']['miou_all']}
    if a.compare_miou is not None:
        check.update(compare_mIoU=a.compare_miou, abs_diff=abs(check['mIoU_all_valid_voxels'] - a.compare_miou))
    res = {'pred': a.pred, 'seq': a.seq, 'gt_dir': os.path.join(a.gt_root, a.seq), 'n_frames': len(frames),
           'evaluator_md5': BM._md5(BM.__file__), **res, 'check': check}

    os.makedirs(a.out, exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(BM._clean(res), f, indent=2)
    cols = ['class_id', 'class', 'group', 'gt_voxels', 'gt_boundary_voxels', 'boundary_ratio', 'pred_boundary_voxels',
            'iou_all', 'iou_boundary', 'iou_inner'] + [f'{m}@{t}' for t in BM.TAUS for m in ('precision', 'recall', 'fscore')]
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for name, row in res['per_class'].items():
            c = row['class_id']
            group = 'empty' if c == 0 else ('dynamic' if c in BM.GROUPS['dynamic'] else 'static')
            vals = {'class': name, 'group': group, **row}
            w.writerow(['' if (isinstance(vals[k], float) and not np.isfinite(vals[k])) else
                        (f'{vals[k]:.6f}' if isinstance(vals[k], float) else vals[k]) for k in cols])

    print(f'\n{len(frames)} frames, seq {a.seq}  (0-100 scale)')
    print(f"{'group':8s} {'mIoU':>7s} {'bnd':>7s} {'inner':>7s} {'F@0':>7s} {'F@1':>7s}")
    for r in summary_rows(res):
        print(f"{r['group']:8s} {r['mIoU']:7.2f} {r['mIoU_boundary']:7.2f} {r['mIoU_inner']:7.2f} {r['F@0']:7.2f} {r['F@1']:7.2f}")
    if a.compare_miou is not None:
        print(f"mIoU check: {check['mIoU_all_valid_voxels']:.4f} vs {a.compare_miou:.4f} (|diff| {check['abs_diff']:.4f})")
    print(f'saved {out_json}, {out_csv}')


if __name__ == '__main__':
    main()
