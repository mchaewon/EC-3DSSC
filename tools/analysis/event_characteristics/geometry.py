"""
Shared geometry for the event analyses (thesis Section III): the cam0 (image_0) plane and the
352 x 1216 event grid of SemanticKITTI-E.

  - Rectified KITTI: P0 = K[I|0], P2 = K[I|t2]. The raw events live on the image_0 plane.
  - Event grid = the whole original image (H0, W0) resized to 352 x 1216:
      integer pixel index  = floor((u + 0.5) * 1216 / W0)      (u: original pixel coordinate)
  - Stereo depth (VoxFormer preprocessing) is on the image_2 plane; warp_cam2_to_cam0_event moves it
    to the event grid (back-projection with P2, cam2 -> cam0, projection with P0, z-buffer: nearest wins).

The dataset root is set with set_root() (default: dataset/semantickitti relative to the repository root).
"""
import os

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'dataset', 'semantickitti')
EV_H, EV_W = 352, 1216
# moving classes of the moving-object masks (SemanticKITTI ids 252-259 except 256)
MOVING_IDS = (252, 253, 254, 255, 257, 258, 259)
_seq_cache = {}


def set_root(root):
    global ROOT
    ROOT = root
    _seq_cache.clear()


def read_P(seq):
    c = {}
    with open(f'{ROOT}/sequences/{seq}/calib.txt') as f:
        for line in f:
            if ':' in line:
                k, v = line.split(':', 1)
                c[k.strip()] = np.array(v.split(), dtype=np.float64)
    P0 = c['P0'].reshape(3, 4)
    P2 = c['P2'].reshape(3, 4)
    Tr = np.eye(4)
    Tr[:3, :] = c['Tr'].reshape(3, 4)
    return P0, P2, Tr


def orig_shape(seq):
    w, h = Image.open(f'{ROOT}/sequences/{seq}/image_2/000000.png').size
    return h, w


def label_path(seq, fid):
    for p in (f'{ROOT}/lidarseg/{seq}/labels/{fid:06d}.label',
              f'{ROOT}/sequences/{seq}/labels/{fid:06d}.label'):
        if os.path.exists(p):
            return p
    return None


def lidar_points(seq, fid, Tr, max_z=80.0):
    """LiDAR points with x_lidar > 0 and 0 < z_cam0 < max_z. Returns cam0 coordinates (N, 3), sem (uint16), inst (uint16)."""
    pts = np.fromfile(f'{ROOT}/sequences/{seq}/velodyne/{fid:06d}.bin', np.float32).reshape(-1, 4)
    lp = label_path(seq, fid)
    lab = np.fromfile(lp, np.uint32) if lp else np.zeros(len(pts), np.uint32)
    xyz = pts[:, :3].astype(np.float64)
    keep = xyz[:, 0] > 0
    xyz, lab = xyz[keep], lab[keep]
    cam = (Tr @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]
    keep = (cam[:, 2] > 0) & (cam[:, 2] < max_z)
    return cam[keep], (lab[keep] & 0xFFFF).astype(np.uint16), (lab[keep] >> 16).astype(np.uint16)


def project(P, cam):
    uvw = (P @ np.c_[cam, np.ones(len(cam))].T).T
    return uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2], uvw[:, 2]


def to_event_index(u, v, H0, W0):
    """Original pixel coordinates -> integer event-grid index (valid=False outside the grid)."""
    xe = np.floor((u + 0.5) * EV_W / W0).astype(np.int64)
    ye = np.floor((v + 0.5) * EV_H / H0).astype(np.int64)
    ok = (xe >= 0) & (xe < EV_W) & (ye >= 0) & (ye < EV_H)
    return ye, xe, ok


def splat_v1(ye, xe, is_moving, H=EV_H, W=EV_W):
    """-1: no LiDAR point, 1: at least one moving point in the pixel, 0: otherwise (no z-buffer)."""
    m = np.full((H, W), -1, np.int8)
    m[ye, xe] = 0
    m[ye[is_moving], xe[is_moving]] = 1
    return m


def warp_cam2_to_cam0_event(depth2, P2, H0, W0, values=None):
    """Forward-warp a dense image_2 depth map (H0, W0) to the cam0 event grid (z-buffer, nearest wins).
    If values are given they are moved with the same warp. Empty pixels: depth 0 / value nan."""
    K = P2[:, :3]
    t = np.linalg.solve(K, P2[:, 3])                     # cam2 = cam0 + t
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vv, uu = np.mgrid[0:H0, 0:W0].astype(np.float64)
    Z2 = depth2.astype(np.float64)
    ok = Z2 > 0
    X2 = (uu - cx) * Z2 / fx
    Y2 = (vv - cy) * Z2 / fy
    X0, Y0, Z0 = X2 - t[0], Y2 - t[1], Z2 - t[2]
    u0 = fx * X0 / Z0 + cx
    v0 = fy * Y0 / Z0 + cy
    ye, xe, inb = to_event_index(u0, v0, H0, W0)
    sel = ok & inb & (Z0 > 0)
    ye, xe, z = ye[sel], xe[sel], Z0[sel]
    order = np.argsort(-z)                               # far points first, near points overwrite
    lin = ye[order] * EV_W + xe[order]
    out = np.zeros(EV_H * EV_W, np.float32)
    out[lin] = z[order]
    val = None
    if values is not None:
        val = np.full(EV_H * EV_W, np.nan, np.float32)
        val[lin] = values[sel][order]
        val = val.reshape(EV_H, EV_W)
    return out.reshape(EV_H, EV_W), val


def seq_info(seq):
    """Camera poses (4x4, cam0 -> world), frame times and calibration of a sequence (cached)."""
    if seq not in _seq_cache:
        P = np.loadtxt(f'{ROOT}/sequences/{seq}/poses.txt').reshape(-1, 3, 4)
        P = np.concatenate([P, np.tile([0, 0, 0, 1.], (len(P), 1, 1))], 1)
        P0, P2, Tr = read_P(seq)
        _seq_cache[seq] = dict(poses=P, times=np.loadtxt(f'{ROOT}/sequences/{seq}/times.txt'), P0=P0, P2=P2, Tr=Tr)
    return _seq_cache[seq]


def log_gray(seq, f):
    """log intensity of image_0 on the event grid (INTER_AREA resize). Returns L, original (H0, W0)."""
    g0 = cv2.imread(f'{ROOT}/sequences/{seq}/image_0/{f:06d}.png', cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g0, (EV_W, EV_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.log((g + 1.0) / 256.0), g0.shape


def flows(D, K, Tp, Tn):
    """Ego-motion image-plane displacement under the static-scene assumption.

    D: (H, W) depth on the event grid. Tp / Tn: cam_t -> cam_{t-1} / cam_{t+1} transforms.
    Returns ux, uy (central difference, px/frame) and the rotation-only magnitude; nan where there is no depth."""
    H, W = D.shape
    vv, uu = np.divmod(np.arange(H * W), W)
    d = D.reshape(-1).astype(np.float64)
    ok = d > 0.5
    X = np.linalg.solve(K, np.stack([uu[ok] * d[ok], vv[ok] * d[ok], d[ok]]))

    def proj(T, trans=True):
        q = K @ (T[:3, :3] @ X + (T[:3, 3:4] if trans else 0))
        return q[0] / q[2], q[1] / q[2]
    (un, vn), (up, vp) = proj(Tn), proj(Tp)
    (unr, vnr), (upr, vpr) = proj(Tn, False), proj(Tp, False)
    ux = np.full(H * W, np.nan); uy = np.full(H * W, np.nan); ur = np.full(H * W, np.nan)
    ux[ok] = (un - up) / 2; uy[ok] = (vn - vp) / 2
    ur[ok] = np.hypot((unr - upr) / 2, (vnr - vpr) / 2)
    return ux.reshape(H, W), uy.reshape(H, W), ur.reshape(H, W)
