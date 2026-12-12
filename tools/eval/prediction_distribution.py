"""
Distribution of the predicted classes at the ground-truth voxels of given classes (thesis Table 5.6).

For each model and each GT class c, over all frames of the split: the percentage of GT voxels of class c
(GT 255 = invalid excluded) that are predicted as each class. Only GT voxels are counted, so false positives
are not reflected (they are part of the IoU).

  pred : {pred_root}/sequences/{seq}/predictions/{frame}.label or .npz (tools/test.py --save-pred, tools/vis/infer_save.py)
  gt   : {gt_root}/{seq}/{frame}_1_1.npy

Usage (from the repository root):
  python tools/eval/prediction_distribution.py --pred voxformer=outputs/voxformer_t/labels ecssc=outputs/ecssc/labels \
      [--gt-classes bicyclist person] [--out outputs/prediction_distribution.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'vis'))
import pred_io  # noqa: E402

CLASS_NAMES = ['empty', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle', 'person', 'bicyclist', 'motorcyclist',
               'road', 'parking', 'sidewalk', 'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
               'pole', 'traffic-sign']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', nargs='+', required=True, help='name=prediction_root ...')
    ap.add_argument('--gt-classes', nargs='+', default=['bicyclist', 'person'])
    ap.add_argument('--show-classes', nargs='+', default=['bicyclist', 'person', 'motorcyclist', 'bicycle', 'empty', 'road'],
                    help='predicted classes listed in the printed table (all 20 are saved)')
    ap.add_argument('--seq', default='08')
    ap.add_argument('--gt-root', default='dataset/semantickitti/labels')
    ap.add_argument('--label-yaml', default='preprocess/label/semantic-kitti.yaml')
    ap.add_argument('--out', default=None, help='JSON output')
    a = ap.parse_args()
    os.chdir(ROOT)

    y = yaml.safe_load(open(a.label_yaml))
    lut = np.full(65536, -1, np.int64)
    for k, v in y['learning_map'].items():
        lut[k] = v
    models = dict(p.split('=', 1) for p in a.pred)
    gt_ids = [CLASS_NAMES.index(c) for c in a.gt_classes]
    gt_files = sorted(glob.glob(os.path.join(a.gt_root, a.seq, '*_1_1.npy')))
    frames = [os.path.basename(f)[:-len('_1_1.npy')] for f in gt_files]
    for name, root in models.items():
        missing = [f for f in frames if pred_io.pred_file(root, a.seq, f) is None]
        if missing:
            raise RuntimeError(f'{name}: {len(missing)} GT frames have no prediction (first: {missing[:5]})')

    counts = {m: np.zeros((len(gt_ids), 20), np.int64) for m in models}
    for k, (fid, gf) in enumerate(zip(frames, gt_files)):
        gt = np.load(gf).reshape(256, 256, 32)
        sel = [gt == c for c in gt_ids]                      # GT 255 never equals a class id
        if not any(s.any() for s in sel):
            continue
        for m, root in models.items():
            p = pred_io.load_pred(root, a.seq, fid, lut)
            for i, s in enumerate(sel):
                if s.any():
                    counts[m][i] += np.bincount(p[s], minlength=20)
        if (k + 1) % 100 == 0:
            print(f'{k + 1}/{len(frames)}', flush=True)

    res = {'seq': a.seq, 'n_frames': len(frames), 'models': models, 'gt': {}}
    for i, c in enumerate(a.gt_classes):
        n = int(counts[next(iter(models))][i].sum())
        res['gt'][c] = {'n_gt_voxels': n,
                        'percent': {m: {CLASS_NAMES[j]: 100.0 * counts[m][i][j] / max(n, 1) for j in range(20)} for m in models}}
    for c in a.gt_classes:
        r = res['gt'][c]
        print(f"\nGT = {c} ({r['n_gt_voxels']:,} voxels): % predicted as")
        print(f"{'prediction':14s}" + ''.join(f'{m:>14s}' for m in models))
        for cls in a.show_classes:
            print(f'{cls:14s}' + ''.join(f"{r['percent'][m][cls]:14.2f}" for m in models))
        other = {m: 100.0 - sum(r['percent'][m][cls] for cls in a.show_classes) for m in models}
        print(f"{'other':14s}" + ''.join(f'{other[m]:14.2f}' for m in models))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
        print(f'saved {a.out}')


if __name__ == '__main__':
    main()
