"""Boundary-restricted SSC IoU and 3D surface precision / recall / F-score.

Definitions (thesis Section 5.1, Eqs. 42-49):

- valid voxel      : GT label != 255. Invalid voxels are excluded everywhere and
                     never create a boundary, in GT or in the prediction.
- neighbourhood    : 6-connected face neighbours inside the grid (the grid edge
                     does not create a boundary).
- boundary voxel   : a valid voxel with >= 1 valid 6-neighbour whose label differs.
                     Class-to-empty (label 0) and class-to-class transitions both count.
                     GT boundary uses GT labels; prediction boundary uses predicted
                     labels on the same valid mask.
- IoU@boundary     : ordinary per-class SSC IoU over GT-boundary voxels.
- IoU@inner        : ordinary per-class SSC IoU over valid non-boundary GT voxels.
- surface of c     : boundary voxels labelled c (class c vs all other valid labels).
- surface P/R/F@t  : P = |S_P matched within t of S_G| / |S_P|, R = |S_G matched within t
                     of S_P| / |S_G|, F = 2PR / (P + R). t = 0: same voxel; t = 1: same
                     voxel or a 6-neighbour (Euclidean distance <= 1 voxel = 0.2 m).
- aggregation      : all counts are summed over the whole split before any ratio.

Undefined values: IoU with an empty union, P with |S_P| = 0 and R with |S_G| = 0 are
NaN (null in JSON). F is NaN if both surfaces are empty, and 0 if exactly one is empty.
Macro averages are taken over the classes whose value is defined, and the number of
contributing classes is reported next to each average.
"""
import hashlib

import numpy as np

IGNORE = 255
NUM_CLASSES = 20
CLASS_NAMES = [
    'unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle',
    'person', 'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
    'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
    'pole', 'traffic-sign'
]
GROUPS = {
    'all': list(range(1, 20)),
    'dynamic': list(range(1, 9)),   # car, bicycle, motorcycle, truck, other-vehicle, person, bicyclist, motorcyclist
    'static': list(range(9, 20)),
}
TAUS = (0, 1)


def _axis_pairs(ndim=3):
    """Yield (lo, hi) slice tuples selecting each pair of face-adjacent voxels once."""
    for ax in range(ndim):
        lo = [slice(None)] * ndim
        hi = [slice(None)] * ndim
        lo[ax] = slice(0, -1)
        hi[ax] = slice(1, None)
        yield tuple(lo), tuple(hi)


def boundary_mask(labels, valid):
    """Valid voxels with at least one valid 6-neighbour carrying a different label."""
    b = np.zeros(labels.shape, dtype=bool)
    for lo, hi in _axis_pairs(labels.ndim):
        diff = valid[lo] & valid[hi] & (labels[lo] != labels[hi])
        b[lo] |= diff
        b[hi] |= diff
    return b


def _match_within_one(src_lab, src_b, ref_lab, ref_b):
    """src boundary voxels whose own voxel or a 6-neighbour is a ref boundary voxel of the same class."""
    m = src_b & ref_b & (src_lab == ref_lab)
    for lo, hi in _axis_pairs(src_lab.ndim):
        m[lo] |= src_b[lo] & ref_b[hi] & (src_lab[lo] == ref_lab[hi])
        m[hi] |= src_b[hi] & ref_b[lo] & (src_lab[hi] == ref_lab[lo])
    return m


def _bincount(x, n=NUM_CLASSES):
    return np.bincount(x.ravel(), minlength=n)[:n].astype(np.int64)


class BoundaryMetrics:
    def __init__(self, n_classes=NUM_CLASSES):
        self.n = n_classes
        self.hist = {k: np.zeros((n_classes, n_classes), dtype=np.int64) for k in ('all', 'boundary', 'inner')}
        self.n_sg = np.zeros(n_classes, dtype=np.int64)
        self.n_sp = np.zeros(n_classes, dtype=np.int64)
        self.m_p = {t: np.zeros(n_classes, dtype=np.int64) for t in TAUS}
        self.m_g = {t: np.zeros(n_classes, dtype=np.int64) for t in TAUS}
        self.gt_voxels = np.zeros(n_classes, dtype=np.int64)
        self.n_frames = 0
        self.n_valid = 0

    def add(self, pred, gt):
        """pred: int array (X, Y, Z) with labels 0..n-1. gt: same shape, labels 0..n-1 or 255."""
        if pred.shape != gt.shape or pred.ndim != 3:
            raise ValueError(f'shape mismatch: pred {pred.shape} gt {gt.shape}')
        pred = pred.astype(np.int64)
        gt = gt.astype(np.int64)
        valid = gt != IGNORE
        if pred.min() < 0 or pred.max() >= self.n:
            raise ValueError(f'prediction label out of range [{pred.min()}, {pred.max()}]')
        if gt[valid].size and (gt[valid].min() < 0 or gt[valid].max() >= self.n):
            raise ValueError('GT label out of range')

        b_gt = boundary_mask(gt, valid)
        b_pr = boundary_mask(pred, valid)

        for key, mask in (('all', valid), ('boundary', b_gt), ('inner', valid & ~b_gt)):
            self.hist[key] += _bincount(gt[mask] * self.n + pred[mask], self.n * self.n).reshape(self.n, self.n)

        self.n_sg += _bincount(gt[b_gt])
        self.n_sp += _bincount(pred[b_pr])
        exact = b_gt & b_pr & (gt == pred)
        self.m_p[0] += _bincount(pred[exact])
        self.m_g[0] += _bincount(gt[exact])
        self.m_p[1] += _bincount(pred[_match_within_one(pred, b_pr, gt, b_gt)])
        self.m_g[1] += _bincount(gt[_match_within_one(gt, b_gt, pred, b_pr)])

        self.gt_voxels += _bincount(gt[valid])
        self.n_frames += 1
        self.n_valid += int(valid.sum())

    @staticmethod
    def _iou(hist):
        tp = np.diag(hist).astype(np.float64)
        fp = hist.sum(0) - tp
        fn = hist.sum(1) - tp
        union = tp + fp + fn
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = np.where(union > 0, tp / union, np.nan)
        return iou, tp.astype(np.int64), fp.astype(np.int64), fn.astype(np.int64)

    def surface_prf(self, tau):
        n_sp, n_sg = self.n_sp.astype(np.float64), self.n_sg.astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            p = np.where(n_sp > 0, self.m_p[tau] / n_sp, np.nan)
            r = np.where(n_sg > 0, self.m_g[tau] / n_sg, np.nan)
            p0, r0 = np.nan_to_num(p), np.nan_to_num(r)
            f = np.where(p0 + r0 > 0, 2 * p0 * r0 / (p0 + r0), 0.0)
        f = np.where((n_sp == 0) & (n_sg == 0), np.nan, f)
        return p, r, f

    def stats(self):
        out = {'per_class': {}, 'groups': {}}
        iou = {}
        for key in self.hist:
            iou[key], tp, fp, fn = self._iou(self.hist[key])
            iou[key + '_counts'] = (tp, fp, fn)
        prf = {t: self.surface_prf(t) for t in TAUS}

        for c in range(self.n):
            row = {
                'class_id': c,
                'iou_all': iou['all'][c],
                'iou_boundary': iou['boundary'][c],
                'iou_inner': iou['inner'][c],
                'gt_voxels': int(self.gt_voxels[c]),
                'gt_boundary_voxels': int(self.n_sg[c]),
                'boundary_ratio': (self.n_sg[c] / self.gt_voxels[c]) if self.gt_voxels[c] else np.nan,
                'pred_boundary_voxels': int(self.n_sp[c]),
            }
            for key in ('boundary', 'inner'):
                tp, fp, fn = iou[key + '_counts']
                row[f'{key}_tp'], row[f'{key}_fp'], row[f'{key}_fn'] = int(tp[c]), int(fp[c]), int(fn[c])
            for t in TAUS:
                p, r, f = prf[t]
                row[f'precision@{t}'], row[f'recall@{t}'], row[f'fscore@{t}'] = p[c], r[c], f[c]
                row[f'matched_pred@{t}'], row[f'matched_gt@{t}'] = int(self.m_p[t][c]), int(self.m_g[t][c])
            out['per_class'][CLASS_NAMES[c] if self.n == NUM_CLASSES else str(c)] = row

        metric_keys = ['iou_all', 'iou_boundary', 'iou_inner'] + [f'{m}@{t}' for t in TAUS for m in ('precision', 'recall', 'fscore')]
        rows = list(out['per_class'].values())
        for g, ids in GROUPS.items():
            ids = [i for i in ids if i < self.n]
            gstat = {}
            for k in metric_keys:
                vals = np.array([rows[i][k] for i in ids], dtype=np.float64)
                gstat['m' + k if k.startswith('iou') else 'mean_' + k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
                gstat['n_defined_' + k] = int(np.isfinite(vals).sum())
            gstat['n_classes'] = len(ids)
            out['groups'][g] = gstat

        tot_b = int(self.n_sg.sum())
        out['counts'] = {'n_frames': self.n_frames, 'n_valid_voxels': self.n_valid,
                         'n_gt_boundary_voxels': tot_b,
                         'gt_boundary_fraction': tot_b / self.n_valid if self.n_valid else np.nan}
        return out


def _clean(o):
    """JSON-safe copy: numpy scalars -> python, NaN -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def load_gt(path):
    gt = np.load(path)
    if not np.all(gt == np.round(gt)):
        raise ValueError(f'non-integer GT labels in {path}')
    return gt.astype(np.int64)


def _md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()
