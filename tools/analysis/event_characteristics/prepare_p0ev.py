"""
Inputs of the event analyses on the cam0 event grid (352 x 1216), for the frames used by the
SSC datasets (frames with a stage-1 query proposal):

  depth_p0ev/sequences/{seq}/{fid}.npy   float32  stereo depth (depth/sequences, image_2 plane) forward-warped
                                                  to the event grid (z-buffer, nearest wins; 0 = no depth)
  moving_masks_v1_p0ev/{seq}/{fid}.npy   int8     LiDAR points projected with P0 to the event grid:
                                                  -1 no point / 0 static / 1 moving (SemanticKITTI 252-259 except 256;
                                                  a pixel with any moving point is 1, no z-buffer)

Usage (from the repository root):
  python tools/analysis/event_characteristics/prepare_p0ev.py --dataset_root dataset/semantickitti --workers 8
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G  # noqa: E402

SEQS = ['00', '01', '02', '03', '04', '05', '06', '07', '08', '09', '10']


def frames_for(root, seq, query_tag):
    q = glob.glob(f'{root}/sequences_msnet3d_sweep10/{seq}/queries/*.{query_tag}')
    return sorted(int(os.path.basename(p).split('.')[0]) for p in q)


def job(a):
    root, seq, fid, overwrite = a
    G.set_root(root)
    P0, P2, Tr = G.read_P(seq)
    stat = []
    # depth
    op = f'{root}/depth_p0ev/sequences/{seq}/{fid:06d}.npy'
    src = f'{root}/depth/sequences/{seq}/{fid:06d}.npy'
    if os.path.exists(op) and not overwrite:
        stat.append('depth_skipped')
    elif not os.path.exists(src):
        stat.append('depth_nosrc')
    else:
        d2 = np.load(src).astype(np.float32)
        H0, W0 = d2.shape
        d0, _ = G.warp_cam2_to_cam0_event(d2, P2, H0, W0)
        np.save(op, d0)
        stat.append('depth_ok')
    # moving mask
    op = f'{root}/moving_masks_v1_p0ev/{seq}/{fid:06d}.npy'
    if os.path.exists(op) and not overwrite:
        stat.append('mask_skipped')
    else:
        H0, W0 = G.orig_shape(seq)
        cam, sem, _ = G.lidar_points(seq, fid, Tr)
        u, v, _ = G.project(P0, cam)
        ye, xe, ok = G.to_event_index(u, v, H0, W0)
        np.save(op, G.splat_v1(ye[ok], xe[ok], np.isin(sem, G.MOVING_IDS)[ok]))
        stat.append('mask_ok')
    return stat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset_root', default='dataset/semantickitti')
    ap.add_argument('--seqs', nargs='+', default=SEQS)
    ap.add_argument('--query_tag', default='query_iou5203_pre7712_rec6153')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    root = os.path.abspath(a.dataset_root)
    tasks = []
    for s in a.seqs:
        os.makedirs(f'{root}/depth_p0ev/sequences/{s}', exist_ok=True)
        os.makedirs(f'{root}/moving_masks_v1_p0ev/{s}', exist_ok=True)
        tasks += [(root, s, f, a.overwrite) for f in frames_for(root, s, a.query_tag)]
    print(f'{len(tasks)} frames', flush=True)
    stat = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, tasks, chunksize=8)):
            for k in r:
                stat[k] = stat.get(k, 0) + 1
            if (i + 1) % 500 == 0:
                print(f'  {i + 1}/{len(tasks)} {stat}', flush=True)
    print('done', stat, flush=True)


if __name__ == '__main__':
    main()
