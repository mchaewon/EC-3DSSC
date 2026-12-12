"""
Event activity at moving-object locations (thesis Section 3.4, Figure 3.3).

Per frame (cam0 event grid, 352 x 1216):
  M(u, v) = sum_b |V_b(u, v)|                       event magnitude of the 5-bin event voxel (Eq. 10)
  Y(u, v) = log(1 + M(u, v))                        observed response (Eq. 11)
  G       = |grad L|                                log-intensity gradient of image_0 (Sobel / 8)
  Phi     = |grad L . u_ego|                        u_ego: image-plane displacement of the static scene from the
                                                    stereo depth and the poses of the neighbouring frames (Eq. 12)
  Y_hat   = beta^T [r16, c64, log(G + eps), log(Phi + eps), -log Z]     (Eq. 13, eps = 1e-3)
            r16 / c64: 16-px row-band / 64-px column-band indicators; least squares within the frame on pixels
            with 1 < Z < 80 m, excluding a 25 x 25 dilation of the projected moving-object LiDAR pixels
  R       = Y - Y_hat                               signed residual (Eq. 14)

Statistics over the frames of --seq (default: validation sequence 08, all frames of depth_p0ev):
  - frame-level difference median(R | moving LiDAR pixels) - median(R | static LiDAR pixels), for frames with
    at least 20 moving LiDAR pixels; its median over frames with a 95% CI from a block bootstrap
    (blocks of 10 consecutive frames, 2,000 resamples) -> stats.json 'excess_med', 'n_frames_excess'
  - mean event magnitude M at static / moving LiDAR pixels per stereo-depth interval (Figure 3.3(c), with
    bootstrap CIs) -> stats.json 'curve', figure_3_3c_magnitude_by_depth.{png,pdf}
  - supplementary: depth x image-row stratified ratio / AUC, object-level ratios (stats.json, objects.csv)
Panels of Figure 3.3(a)(b) for --vis_frames: reference response Y_hat and signed residual R over [-2, 2]
(red above, blue below the reference, black contours = 9 x 9 dilation of the moving-object LiDAR pixels).

Inputs: events_voxel/, sequences/{seq}/{image_0, poses.txt, calib.txt}, depth_p0ev/, moving_masks_v1_p0ev/
(prepare_p0ev.py).

Usage (from the repository root):
  python tools/analysis/event_characteristics/static_residual.py --dataset_root dataset/semantickitti \\
      --out outputs/event_characteristics/static_residual [--vis_frames 000035 001200] [--save_all_panels]
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as G  # noqa: E402

H, W = G.EV_H, G.EV_W
EPS = 1e-3
ZB = np.array([1, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 55, 80.])      # depth intervals (m)
NZ, NR = len(ZB) - 1, H // 16
STATIC_COLOR, MOVING_COLOR = '#8a919c', '#ffb000'


# ------------------------------------------------------------------ per-frame maps and reference model
def frame_maps(fid, seq):
    """image_0 (event grid), M = sum_b |V_b|, G = |grad L|, Phi = |grad L . u_ego|, stereo depth Z, moving mask.
    At the first / last frame of a sequence the missing neighbour transform is the inverse of the other one."""
    info = G.seq_info(seq)
    f = int(fid); P = info['poses']; inv = np.linalg.inv
    Vx = np.load(f'{G.ROOT}/events_voxel/{seq}/image_0/{fid}.npy').astype(np.float32)
    ev = np.abs(Vx).sum(0)
    L0, (H0, W0) = G.log_gray(seq, f)
    gx, gy = cv2.Sobel(L0, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(L0, cv2.CV_32F, 0, 1) / 8
    D = np.load(f'{G.ROOT}/depth_p0ev/sequences/{seq}/{fid}.npy')
    K = np.diag([W / W0, H / H0, 1.0]) @ info['P0'][:, :3]
    Tp = inv(P[f - 1]) @ P[f] if f > 0 else None
    Tn = inv(P[f + 1]) @ P[f] if f + 1 < len(P) else None
    Tp = inv(Tn) if Tp is None else Tp
    Tn = inv(Tp) if Tn is None else Tn
    ux, uy, _ = G.flows(D, K, Tp, Tn)
    mv = np.load(f'{G.ROOT}/moving_masks_v1_p0ev/{seq}/{fid}.npy')
    img = cv2.resize(cv2.imread(f'{G.ROOT}/sequences/{seq}/image_0/{fid}.png', cv2.IMREAD_GRAYSCALE), (W, H),
                     interpolation=cv2.INTER_AREA)
    return img, ev, np.hypot(gx, gy), np.abs(gx * ux + gy * uy), D, mv


def reference_model(ev, g, gproj, D, mv):
    """Static-scene reference (Eq. 13) fitted in this frame. Returns Y_hat, R = Y - Y_hat, valid mask, last 3 coefficients."""
    ok = (D > 1) & (D < 80) & np.isfinite(gproj)
    near_mv = cv2.dilate((mv == 1).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    rr, cc = np.mgrid[0:H, 0:W]

    def design(m):
        rb, cb = rr[m] // 16, cc[m] // 64
        cols = [(rb == u).astype(float) for u in range(H // 16)] + [(cb == u).astype(float) for u in range(1, W // 64)]
        cols += [np.log(g[m] + EPS), np.log(gproj[m] + EPS), -np.log(D[m])]
        return np.stack(cols, 1)
    tr = ok & ~near_mv
    beta = np.linalg.lstsq(design(tr), np.log1p(ev[tr]), rcond=None)[0]
    pred = np.full((H, W), np.nan); pred[ok] = design(ok) @ beta
    res = np.full((H, W), np.nan); res[ok] = np.log1p(ev[ok]) - pred[ok]
    return pred, res, ok, beta[-3:]


# ------------------------------------------------------------------ statistics
def stratum(D, ok):
    rr = np.repeat(np.arange(H)[:, None] // 16, W, 1)
    zb = np.digitize(D, ZB) - 1
    s = np.where(ok & (zb >= 0) & (zb < NZ), rr * NZ + zb, -1)
    return s, zb


def frame_stats(fid, ev, D, mv, res, okm):
    """Moving vs static LiDAR pixels. Returns the frame row, object rows and the per-depth sums."""
    ok = (D > 1) & (D < 80)
    s, zb = stratum(D, ok)
    M1, M0 = (mv == 1) & (s >= 0), (mv == 0) & (s >= 0)
    n1, n0 = int(M1.sum()), int(M0.sum())
    curve = np.zeros((4, NZ))                                   # moving sum / count, static sum / count per depth
    np.add.at(curve[0], zb[M1], ev[M1]); np.add.at(curve[1], zb[M1], 1)
    np.add.at(curve[2], zb[M0], ev[M0]); np.add.at(curve[3], zb[M0], 1)
    row = dict(fid=fid, n_mv=n1, n_st=n0, mv_sum=float(ev[M1].sum()), st_sum=float(ev[M0].sum()),
               mv_hit=int((ev[M1] > 0).sum()), st_hit=int((ev[M0] > 0).sum()))
    objs = []
    if n1 < 20:
        row.update(strat_num=0., strat_den=0., n_matched=0, auc_U=0., auc_pairs=0., excess_med_diff=np.nan)
        return row, objs, curve
    # static mean per (row band, depth) stratum (>= 5 static pixels)
    cnt0 = np.bincount(s[M0], minlength=NR * NZ); sum0 = np.bincount(s[M0], ev[M0], minlength=NR * NZ)
    mean0 = np.where(cnt0 >= 5, sum0 / np.maximum(cnt0, 1), np.nan)
    m_ref = mean0[s[M1]]; good = np.isfinite(m_ref)
    row.update(strat_num=float(ev[M1][good].sum()), strat_den=float(m_ref[good].sum()), n_matched=int(good.sum()))
    # stratified AUC (pairs within the same stratum only, Mann-Whitney U)
    y = np.log1p(ev); U = P = 0.
    for k in np.unique(s[M1]):
        a, b = y[M1 & (s == k)], y[M0 & (s == k)]
        if len(b) == 0:
            continue
        r = rankdata(np.r_[a, b])
        U += r[:len(a)].sum() - len(a) * (len(a) + 1) / 2; P += len(a) * len(b)
    row.update(auc_U=U, auc_pairs=P)
    # residual difference (moving - static medians)
    e1, e0 = okm & (mv == 1), okm & (mv == 0)
    row['excess_med_diff'] = float(np.median(res[e1]) - np.median(res[e0])) if e1.sum() >= 20 else np.nan
    # objects
    nl, lab = cv2.connectedComponents(cv2.dilate((mv == 1).astype(np.uint8), np.ones((5, 5), np.uint8)))
    for j in range(1, nl):
        o = M1 & (lab == j)
        if o.sum() < 15:
            continue
        ref = mean0[s[o]]; g = np.isfinite(ref)
        if g.sum() < 15 or g.mean() < 0.5:
            continue
        objs.append(dict(fid=fid, obj=j, n_px=int(o.sum()), n_matched=int(g.sum()), dist_m=float(np.median(D[o])),
                         row_c=float(np.mean(np.nonzero(o)[0])), ev_mean=float(ev[o][g].mean()), ref_mean=float(ref[g].mean()),
                         r_obj=float(ev[o][g].sum() / max(ref[g].sum(), 1e-9)), hit=float((ev[o] > 0).mean())))
    return row, objs, curve


def boot_blocks(n, B=2000, L=10, seed=0):
    """Block bootstrap over frames in file order (blocks of L consecutive frames)."""
    rng = np.random.default_rng(seed)
    blocks = [np.arange(i, min(i + L, n)) for i in range(0, n, L)]
    for _ in range(B):
        yield np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])


def ci(vals):
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def summarize(rows, objs, curves, resample=None):
    resample = resample or boot_blocks
    fr = {k: np.array([r[k] for r in rows], float) for k in rows[0] if k != 'fid'}
    n = len(rows)
    f_strat = lambda i: fr['strat_num'][i].sum() / fr['strat_den'][i].sum()
    f_auc = lambda i: fr['auc_U'][i].sum() / fr['auc_pairs'][i].sum()
    f_raw = lambda i: (fr['mv_sum'][i].sum() / fr['n_mv'][i].sum()) / (fr['st_sum'][i].sum() / fr['n_st'][i].sum())
    f_hit = lambda i: (fr['mv_hit'][i].sum() / fr['n_mv'][i].sum(), fr['st_hit'][i].sum() / fr['n_st'][i].sum())
    f_exc = lambda i: np.nanmedian(fr['excess_med_diff'][i])
    fid_idx = {r['fid']: k for k, r in enumerate(rows)}
    oi = np.array([fid_idx[o['fid']] for o in objs]); rob = np.array([o['r_obj'] for o in objs])
    by_frame = [np.where(oi == k)[0] for k in range(n)]

    def obj_stats(i):
        sel = np.concatenate([by_frame[k] for k in i]) if len(i) else np.array([], int)
        return (rob[sel] > 1).mean(), np.median(rob[sel])
    idx = np.arange(n)
    est = dict(strat_ratio=f_strat(idx), strat_auc=f_auc(idx), raw_ratio=f_raw(idx), hit_mv=f_hit(idx)[0], hit_st=f_hit(idx)[1],
               excess_med=f_exc(idx), obj_frac_gt1=obj_stats(idx)[0], obj_med_r=obj_stats(idx)[1])
    bs = {k: [] for k in est}
    for i in resample(n):
        bs['strat_ratio'].append(f_strat(i)); bs['strat_auc'].append(f_auc(i)); bs['raw_ratio'].append(f_raw(i))
        h = f_hit(i); bs['hit_mv'].append(h[0]); bs['hit_st'].append(h[1]); bs['excess_med'].append(f_exc(i))
        o = obj_stats(i); bs['obj_frac_gt1'].append(o[0]); bs['obj_med_r'].append(o[1])
    out = {k: dict(est=float(est[k]), ci=ci(bs[k])) for k in est}
    out['n_frames_excess'] = int(np.isfinite(fr['excess_med_diff']).sum())
    # magnitude by depth (with CIs)
    C = np.array(curves)                                         # (n, 4, NZ)

    def curve(i):
        c = C[i].sum(0); return c[0] / np.maximum(c[1], 1), c[2] / np.maximum(c[3], 1)
    m1, m0 = curve(idx); b1, b0 = zip(*[curve(i) for i in resample(n, B=1000)])
    b1, b0 = np.array(b1), np.array(b0)
    out['curve'] = dict(bins=ZB.tolist(), n_mv=C[:, 1].sum(0).tolist(), n_st=C[:, 3].sum(0).tolist(),
                        mv=m1.tolist(), st=m0.tolist(), mv_ci=np.nanpercentile(b1, [2.5, 97.5], 0).tolist(),
                        st_ci=np.nanpercentile(b0, [2.5, 97.5], 0).tolist())
    dist = np.array([o['dist_m'] for o in objs]); ob = [0, 10, 20, 30, 80]
    out['obj_by_dist'] = []
    for k in range(len(ob) - 1):
        m = (dist >= ob[k]) & (dist < ob[k + 1])
        out['obj_by_dist'].append(dict(range=f'{ob[k]}-{ob[k + 1]} m', n=int(m.sum()),
                                       frac_gt1=float((rob[m] > 1).mean()) if m.any() else None,
                                       med_r=float(np.median(rob[m])) if m.any() else None))
    out['n_frames_all'] = len(rows); out['n_frames_used'] = int((fr['auc_pairs'] > 0).sum()); out['n_objects'] = len(objs)
    out['n_mv_px'] = int(fr['n_mv'].sum()); out['n_st_px'] = int(fr['n_st'].sum())
    return out


# ------------------------------------------------------------------ figures
def plot_curve(S, out):
    c = S['curve']; mid = np.sqrt(np.array(c['bins'][:-1]) * np.array(c['bins'][1:]))
    keep = np.array(c['n_mv']) >= 200
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for key, col, lab, mk in (('st', STATIC_COLOR, 'static LiDAR pixels', 'o'), ('mv', MOVING_COLOR, 'moving-object LiDAR pixels', 's')):
        y = np.array(c[key]); lo, hi = np.array(c[key + '_ci'])
        ax.fill_between(mid[keep], lo[keep], hi[keep], color=col, alpha=0.25, lw=0)
        ax.plot(mid[keep], y[keep], '-' + mk, color=col if key == 'st' else '#d98e00', lw=2, ms=5.5, mec='white', label=lab)
    ax.set_xscale('log'); ax.set_xticks([2, 3, 5, 10, 20, 30, 50]); ax.set_xticklabels(['2', '3', '5', '10', '20', '30', '50'])
    ax.set_xlabel('Stereo depth (m)'); ax.set_ylabel(r'Mean event magnitude $\sum_b |V_b|$')
    ax.grid(True, color='#e3e6eb', lw=0.7); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, loc='upper right')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}/figure_3_3c_magnitude_by_depth.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def colorize(arr, cmap, vmin, vmax, nan_rgb=(255, 255, 255)):
    x = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / (vmax - vmin), 0, 1)
    rgb = (plt.get_cmap(cmap)(x)[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(arr)] = nan_rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_panels(out, fid, mv, pred, res, okm, vmax):
    """Figure 3.3(a) reference response Y_hat (magma, [0, vmax]) and (b) signed residual R (bwr, [-2, 2],
    no depth = light gray), with black contours of the moving-object pixels (9 x 9 dilation, area > 30)."""
    mvd = cv2.dilate((mv == 1).astype(np.uint8), np.ones((9, 9), np.uint8))
    cnts = [c for c in cv2.findContours(mvd, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 30]
    a = colorize(np.where(okm, pred, np.nan), 'magma', 0, vmax)
    b = colorize(np.where(okm, res, np.nan), 'bwr', -2, 2, nan_rgb=(225, 225, 225))
    cv2.drawContours(b, cnts, -1, (0, 0, 0), 2, cv2.LINE_AA)
    os.makedirs(f'{out}/panels', exist_ok=True)
    cv2.imwrite(f'{out}/panels/{fid}_a_reference.png', a)
    cv2.imwrite(f'{out}/panels/{fid}_b_residual.png', b)


def colorbars(out, vmax):
    for name, cmap, lo, hi, lab in (('reference', 'magma', 0, vmax, r'$\hat{Y} = $ fitted $\log(1 + \sum_b |V_b|)$'),
                                    ('residual', 'bwr', -2, 2, r'$R = Y - \hat{Y}$ (log units)')):
        fig, ax = plt.subplots(figsize=(8, 0.9))
        fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(lo, hi), cmap), cax=ax, orientation='horizontal')
        ax.set_xlabel(lab, fontsize=10)
        fig.savefig(f'{out}/panels/colorbar_{name}.png', dpi=200, bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset_root', default='dataset/semantickitti')
    ap.add_argument('--out', default='outputs/event_characteristics/static_residual')
    ap.add_argument('--seq', default='08')
    ap.add_argument('--vis_frames', nargs='*', default=[], help='frames whose Figure 3.3(a)(b) panels are saved')
    ap.add_argument('--save_all_panels', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='first N frames only (quick check)')
    a = ap.parse_args()
    G.set_root(os.path.abspath(a.dataset_root))
    os.makedirs(a.out, exist_ok=True)
    seq = a.seq
    fids = sorted(os.path.splitext(f)[0] for f in os.listdir(f'{G.ROOT}/depth_p0ev/sequences/{seq}'))
    if a.limit:
        fids = fids[:a.limit]
    # common colour range of the reference panels: median over every 20th frame of the 99.5th percentile of log(1 + M)
    vmax = float(np.median([np.percentile(np.log1p(np.abs(np.load(f'{G.ROOT}/events_voxel/{seq}/image_0/{f}.npy')).sum(0)), 99.5)
                            for f in fids[::20]]))
    vis = set(a.vis_frames)
    if vis or a.save_all_panels:
        os.makedirs(f'{a.out}/panels', exist_ok=True)
        colorbars(a.out, vmax)
    rows, objs, curves = [], [], []
    t0 = time.time()
    for k, fid in enumerate(fids):
        img, ev, g, gproj, D, mv = frame_maps(fid, seq)
        pred, res, okm, _ = reference_model(ev, g, gproj, D, mv)
        if a.save_all_panels or fid in vis:
            save_panels(a.out, fid, mv, pred, res, okm, vmax)
        r, o, c = frame_stats(fid, ev, D, mv, res, okm)
        rows.append(r); objs += o; curves.append(c)
        if k % 50 == 0:
            print(f'{k}/{len(fids)} {fid} {time.time() - t0:.0f}s', flush=True)
    for name, data in (('frames', rows), ('objects', objs)):
        if data:
            with open(f'{a.out}/{name}.csv', 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
    S = summarize(rows, objs, curves); S['seq'] = seq; S['vmax_log_event'] = vmax
    json.dump(S, open(f'{a.out}/stats.json', 'w'), indent=1)
    plot_curve(S, a.out)
    e = S['excess_med']
    print(f"residual difference (moving - static), median over {S['n_frames_excess']} frames: "
          f"{e['est']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]")
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
