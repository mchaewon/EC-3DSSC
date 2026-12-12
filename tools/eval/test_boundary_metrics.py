"""Synthetic tests for tools/eval/boundary_metrics.py.

Run:  python tools/eval/test_boundary_metrics.py [--report out.json]
(also collectable by pytest). Each test states the hand-derived expected values and
compares them with the observed values; the runner prints both.

Common fixture: 12x12x12 grid of empty (0) with a class-1 cube at [4:8]^3 (64 voxels):
  class-1 surface = 64 - 2^3 = 56 voxels, adjacent empty voxels = 6 faces x 16 = 96,
  so the GT boundary has 152 voxels and the cube interior has 8.
"""
import os
import sys
import json
import itertools

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary_metrics import BoundaryMetrics, boundary_mask, IGNORE  # noqa: E402

N = 12
RESULTS = []


def cube_scene():
    gt = np.zeros((N, N, N), dtype=np.int64)
    gt[4:8, 4:8, 4:8] = 1
    return gt


def run(pred, gt):
    m = BoundaryMetrics()
    m.add(pred, gt)
    return m, m.stats()['per_class']


def check(test, expected, observed, tol=1e-9):
    ok = True
    for k, e in expected.items():
        o = observed[k]
        if e is None or (isinstance(e, float) and np.isnan(e)):
            good = o is None or (isinstance(o, float) and np.isnan(o))
        else:
            good = o is not None and np.isfinite(o) and abs(o - e) <= tol
        ok &= bool(good)
    RESULTS.append({'test': test, 'expected': expected, 'observed': observed, 'pass': ok})
    assert ok, f'{test}: expected {expected}, observed {observed}'


def pick(pc, cls, keys):
    return {f'{cls}.{k}': pc[cls][k] for k in keys}


IOU = ['iou_boundary', 'iou_inner']
PRF = ['precision@0', 'recall@0', 'fscore@0', 'precision@1', 'recall@1', 'fscore@1']


def test_01_perfect_prediction():
    gt = cube_scene()
    m, pc = run(gt.copy(), gt)
    exp = {f'car.{k}': 1.0 for k in IOU + PRF}
    exp.update({f'unlabeled.{k}': 1.0 for k in IOU + PRF})
    check('01 perfect prediction', exp, {**pick(pc, 'car', IOU + PRF), **pick(pc, 'unlabeled', IOU + PRF)})


def test_02_one_voxel_shift():
    # pred cube shifted +1 along axis 0: [5:9, 4:8, 4:8]
    gt = cube_scene()
    pred = np.zeros_like(gt)
    pred[5:9, 4:8, 4:8] = 1
    m, pc = run(pred, gt)
    # boundary, class 1: TP 40 (GT surface at x=5..7), FN 16 (x=4 face), FP 16 (empty x=8 face) -> 40/72
    # boundary, class 0: TP 80, FN 16, FP 16 -> 80/112 ; inner voxels all correct -> 1
    # surface tau=0: shared ring voxels 3 slices x 12 = 36 of 56 -> 36/56 ; tau=1: every surface voxel within 1 -> 1
    exp = {'car.iou_boundary': 40 / 72, 'car.iou_inner': 1.0, 'unlabeled.iou_boundary': 80 / 112, 'unlabeled.iou_inner': 1.0,
           'car.precision@0': 36 / 56, 'car.recall@0': 36 / 56, 'car.fscore@0': 36 / 56,
           'car.precision@1': 1.0, 'car.recall@1': 1.0, 'car.fscore@1': 1.0}
    obs = {**pick(pc, 'car', IOU + PRF), **pick(pc, 'unlabeled', IOU)}
    check('02 one-voxel boundary shift', exp, obs)


def test_03_correct_interior_wrong_boundary():
    # GT cube surface (56 voxels) predicted as class 2, the 2^3 core stays class 1
    gt = cube_scene()
    pred = gt.copy()
    shell = boundary_mask(gt, gt != IGNORE) & (gt == 1)
    pred[shell] = 2
    m, pc = run(pred, gt)
    # class 1: boundary IoU 0, inner IoU 8/8 ; pred class-1 surface = the 8 core voxels
    # tau=0 no common surface voxel -> P=R=F=0 ; tau=1 each core voxel touches the GT shell -> P=1,
    #   GT shell voxels face-adjacent to the core = 6 faces x 4 = 24 -> R=24/56, F=2*1*R/(1+R)=0.6
    # class 2 (absent in GT): IoU 0 (union 56), P=0, R undefined, F=0
    r1 = 24 / 56
    exp = {'car.iou_boundary': 0.0, 'car.iou_inner': 1.0,
           'car.precision@0': 0.0, 'car.recall@0': 0.0, 'car.fscore@0': 0.0,
           'car.precision@1': 1.0, 'car.recall@1': r1, 'car.fscore@1': 2 * r1 / (1 + r1),
           'bicycle.iou_boundary': 0.0, 'bicycle.precision@0': 0.0, 'bicycle.recall@0': None, 'bicycle.fscore@0': 0.0}
    obs = {**pick(pc, 'car', IOU + PRF), **pick(pc, 'bicycle', ['iou_boundary', 'precision@0', 'recall@0', 'fscore@0'])}
    check('03 correct interior, incorrect boundary', exp, obs)


def test_04_spurious_predicted_boundary():
    # extra isolated class-1 voxel far from the cube, inside the GT inner (empty) region
    gt = cube_scene()
    pred = gt.copy()
    pred[1, 1, 1] = 1
    m, pc = run(pred, gt)
    # IoU@boundary is blind to it (the voxel is not a GT boundary voxel) -> stays 1 (known limitation)
    # IoU@inner class 1: TP 8, FP 1 -> 8/9
    # surface: |S_P| = 57, |S_G| = 56, matched 56 at both taus -> P = 56/57, R = 1
    p = 56 / 57
    exp = {'car.iou_boundary': 1.0, 'car.iou_inner': 8 / 9,
           'car.precision@0': p, 'car.recall@0': 1.0, 'car.fscore@0': 2 * p / (1 + p),
           'car.precision@1': p, 'car.recall@1': 1.0, 'car.fscore@1': 2 * p / (1 + p)}
    check('04 spurious predicted boundary', exp, pick(pc, 'car', IOU + PRF))


def test_05_empty_prediction():
    gt = cube_scene()
    pred = np.zeros_like(gt)
    m, pc = run(pred, gt)
    # class 1 never predicted: IoU 0 on both subsets; P undefined, R = 0, F = 0
    # an all-empty prediction has no boundary at all: empty-class P undefined, R 0, F 0
    # class 0 on the boundary: TP 96, FP 56 -> 96/152
    exp = {'car.iou_boundary': 0.0, 'car.iou_inner': 0.0,
           'car.precision@0': None, 'car.recall@0': 0.0, 'car.fscore@0': 0.0,
           'car.precision@1': None, 'car.recall@1': 0.0, 'car.fscore@1': 0.0,
           'unlabeled.iou_boundary': 96 / 152, 'unlabeled.precision@0': None, 'unlabeled.recall@0': 0.0}
    obs = {**pick(pc, 'car', IOU + PRF), **pick(pc, 'unlabeled', ['iou_boundary', 'precision@0', 'recall@0'])}
    check('05 empty prediction', exp, obs)


def test_06_empty_gt_class():
    # (a) class absent in GT and prediction -> undefined and excluded from macro averages
    gt = cube_scene()
    m = BoundaryMetrics()
    m.add(gt.copy(), gt)
    s = m.stats()
    pc, g = s['per_class'], s['groups']
    obs = {**pick(pc, 'truck', IOU + ['precision@0', 'recall@0', 'fscore@0']),
           'all.miou_boundary': g['all']['miou_boundary'], 'all.n_defined_iou_boundary': g['all']['n_defined_iou_boundary'],
           'dynamic.mean_fscore@1': g['dynamic']['mean_fscore@1'], 'static.miou_boundary': g['static']['miou_boundary']}
    exp = {'truck.iou_boundary': None, 'truck.iou_inner': None, 'truck.precision@0': None, 'truck.recall@0': None,
           'truck.fscore@0': None, 'all.miou_boundary': 1.0, 'all.n_defined_iou_boundary': 1,
           'dynamic.mean_fscore@1': 1.0, 'static.miou_boundary': None}
    check('06a empty GT class, not predicted', exp, obs)
    # (b) class absent in GT but predicted -> counted as a failure (IoU 0, P 0, F 0), R undefined
    pred = gt.copy()
    pred[0:2, 0:2, 0:2] = 4
    m, pc = run(pred, gt)
    exp = {'truck.iou_inner': 0.0, 'truck.precision@0': 0.0, 'truck.recall@0': None, 'truck.fscore@0': 0.0,
           'truck.precision@1': 0.0, 'truck.fscore@1': 0.0}
    check('06b empty GT class, predicted', exp, pick(pc, 'truck', ['iou_inner', 'precision@0', 'recall@0', 'fscore@0', 'precision@1', 'fscore@1']))


def test_07_ignored_gt_region():
    # 255 slab at x in [8:10] touching the cube's x=7 face; prediction inside the slab is arbitrary
    gt = cube_scene()
    gt[8:10] = IGNORE
    valid = gt != IGNORE
    b = boundary_mask(gt, valid)
    # the 4 centre voxels of the x=7 face lose their only differing neighbour -> class-1 boundary 56-4 = 52;
    # empty boundary: x=3 face 16 + 4 side faces x 16 = 80 (the x=8 face is now ignored) -> 132
    pred_a = np.where(valid, gt, 0)
    pred_b = np.where(valid, gt, 3)
    _, pa = run(pred_a, gt)
    _, pb = run(pred_b, gt)
    same = all((pa[c][k] == pb[c][k]) or (np.isnan(pa[c][k]) and np.isnan(pb[c][k]))
               for c in pa for k in pa[c] if isinstance(pa[c][k], float))
    exp = {'gt_boundary_voxels': 132, 'class1_boundary_voxels': 52, 'no_boundary_in_ignored_region': 1,
           'metrics_independent_of_pred_in_ignored_region': 1, 'car.iou_boundary': 1.0, 'car.fscore@0': 1.0,
           'motorcycle.iou_inner': None}
    obs = {'gt_boundary_voxels': int(b.sum()), 'class1_boundary_voxels': int((b & (gt == 1)).sum()),
           'no_boundary_in_ignored_region': int(not b[~valid].any()),
           'metrics_independent_of_pred_in_ignored_region': int(same),
           'car.iou_boundary': pa['car']['iou_boundary'], 'car.fscore@0': pa['car']['fscore@0'],
           'motorcycle.iou_inner': pb['motorcycle']['iou_inner']}
    check('07 ignored GT=255 region', exp, obs)


def test_08_semantic_to_empty_boundary():
    gt = cube_scene()
    b = boundary_mask(gt, gt != IGNORE)
    single = np.zeros((N, N, N), dtype=np.int64)
    single[6, 6, 6] = 1
    bs = boundary_mask(single, single != IGNORE)
    exp = {'cube_boundary_total': 152, 'cube_boundary_class1': 56, 'cube_boundary_empty': 96,
           'single_voxel_boundary_total': 7}
    obs = {'cube_boundary_total': int(b.sum()), 'cube_boundary_class1': int((b & (gt == 1)).sum()),
           'cube_boundary_empty': int((b & (gt == 0)).sum()), 'single_voxel_boundary_total': int(bs.sum())}
    check('08 semantic-to-empty boundary', exp, obs)


def test_09_semantic_to_semantic_boundary():
    # road (9) for x < 6, building (13) for x >= 6, no empty voxels; grid edges must not create boundaries
    gt = np.full((N, N, N), 13, dtype=np.int64)
    gt[:6] = 9
    b = boundary_mask(gt, gt != IGNORE)
    _, pc = run(gt.copy(), gt)
    exp = {'boundary_total': 2 * N * N, 'boundary_road': N * N, 'boundary_building': N * N,
           'only_interface_layers': 1, 'road.iou_boundary': 1.0, 'building.fscore@0': 1.0}
    obs = {'boundary_total': int(b.sum()), 'boundary_road': int((b & (gt == 9)).sum()),
           'boundary_building': int((b & (gt == 13)).sum()),
           'only_interface_layers': int(b[5].all() and b[6].all() and not b[:5].any() and not b[7:].any()),
           'road.iou_boundary': pc['road']['iou_boundary'], 'building.fscore@0': pc['building']['fscore@0']}
    check('09 semantic-to-semantic boundary', exp, obs)


# ---------------------------------------------------------------- cross-checks
OFFSETS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def _ref_boundary(lab, valid):
    b = np.zeros(lab.shape, dtype=bool)
    for idx in itertools.product(*map(range, lab.shape)):
        if not valid[idx]:
            continue
        for o in OFFSETS:
            j = tuple(np.add(idx, o))
            if all(0 <= j[a] < lab.shape[a] for a in range(3)) and valid[j] and lab[j] != lab[idx]:
                b[idx] = True
                break
    return b


def _ref_counts(pred, gt, n=20):
    """Independent loop implementation; tau matching via scipy's Euclidean distance transform."""
    from scipy.ndimage import distance_transform_edt
    valid = gt != IGNORE
    bg, bp = _ref_boundary(gt, valid), _ref_boundary(pred, valid)
    out = {'n_sg': np.zeros(n, int), 'n_sp': np.zeros(n, int), 'm_p0': np.zeros(n, int), 'm_g0': np.zeros(n, int),
           'm_p1': np.zeros(n, int), 'm_g1': np.zeros(n, int), 'h_b': np.zeros((n, n), int), 'h_i': np.zeros((n, n), int)}
    for idx in itertools.product(*map(range, gt.shape)):
        if not valid[idx]:
            continue
        key = 'h_b' if bg[idx] else 'h_i'
        out[key][gt[idx], pred[idx]] += 1
    for c in range(n):
        sg, sp = bg & (gt == c), bp & (pred == c)
        out['n_sg'][c], out['n_sp'][c] = sg.sum(), sp.sum()
        out['m_p0'][c] = (sp & sg).sum()
        out['m_g0'][c] = (sp & sg).sum()
        if sg.any():
            out['m_p1'][c] = (sp & (distance_transform_edt(~sg) <= 1.0)).sum()
        if sp.any():
            out['m_g1'][c] = (sg & (distance_transform_edt(~sp) <= 1.0)).sum()
    return out


def test_10_random_vs_reference():
    rng = np.random.RandomState(0)
    for trial in range(5):
        shape = (7, 6, 5)
        gt = rng.choice([0, 0, 1, 2, 3, IGNORE], size=shape)
        pred = rng.choice([0, 1, 2, 3], size=shape)
        m = BoundaryMetrics()
        m.add(pred, gt)
        ref = _ref_counts(pred, gt)
        ok = (np.array_equal(m.n_sg, ref['n_sg']) and np.array_equal(m.n_sp, ref['n_sp'])
              and np.array_equal(m.m_p[0], ref['m_p0']) and np.array_equal(m.m_g[0], ref['m_g0'])
              and np.array_equal(m.m_p[1], ref['m_p1']) and np.array_equal(m.m_g[1], ref['m_g1'])
              and np.array_equal(m.hist['boundary'], ref['h_b']) and np.array_equal(m.hist['inner'], ref['h_i']))
        check(f'10 random grid {trial} vs brute-force reference (all counts)', {'all_counts_equal': 1}, {'all_counts_equal': int(ok)})


def test_11_all_voxel_iou_matches_sscmetrics():
    # the SSC metric used by dataset.evaluate (loaded by file path, no mmdet3d import needed)
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                        'projects', 'ecssc_plugin', 'ecssc', 'utils', 'ssc_metric.py')
    spec = importlib.util.spec_from_file_location('ecssc_ssc_metric', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    SSCMetrics = mod.SSCMetrics
    rng = np.random.RandomState(1)
    ssc, m = SSCMetrics(20), BoundaryMetrics()
    for _ in range(3):
        gt = rng.choice(list(range(20)) + [IGNORE], size=(10, 9, 8))
        pred = rng.randint(0, 20, size=(10, 9, 8))
        ssc.add_batch(pred[None], gt[None])
        m.add(pred, gt)
    ours = np.array([m.stats()['per_class'][k]['iou_all'] for k in m.stats()['per_class']])
    theirs = ssc.get_stats()['iou_ssc']
    check('11 all-voxel IoU equals SSCMetrics', {'max_abs_diff_below_1e-5': 1},
          {'max_abs_diff_below_1e-5': int(np.nanmax(np.abs(ours - theirs)) < 1e-5)})


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print('FAIL', e)
    clean = lambda v: None if (isinstance(v, float) and np.isnan(v)) else (float(v) if isinstance(v, (float, np.floating)) else v)
    for r in RESULTS:
        print(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['test']}")
        for k in r['expected']:
            print(f"      {k:48s} expected={clean(r['expected'][k])!s:22s} observed={clean(r['observed'][k])}")
    print(f'\n{len(RESULTS) - sum(not r["pass"] for r in RESULTS)}/{len(RESULTS)} checks passed')
    if '--report' in sys.argv:
        path = sys.argv[sys.argv.index('--report') + 1]
        with open(path, 'w') as f:
            json.dump([{**r, 'expected': {k: clean(v) for k, v in r['expected'].items()},
                        'observed': {k: clean(v) for k, v in r['observed'].items()}} for r in RESULTS], f, indent=2)
    sys.exit(1 if failed or not all(r['pass'] for r in RESULTS) else 0)


if __name__ == '__main__':
    main()
