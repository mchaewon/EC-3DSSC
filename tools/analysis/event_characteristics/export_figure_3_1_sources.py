"""Export the views of the upper panels of Figure 3.1 (reference image, raw ON/OFF events and their overlay)
for the representative frames chosen by analyze_raw_events.py (csv/representative_frames.json).

Raw events of the common 50 ms window are drawn as points (ON red, OFF blue; at most ~50,000 points with a
deterministic stride). The RGB image is KITTI image_2 resized to 1216 x 352; the events are on the image_0
event grid and are not pixel-aligned to image_2. The overlay uses the image_0 log-intensity image.

Usage (from the repository root, after analyze_raw_events.py):
  python tools/analysis/event_characteristics/export_figure_3_1_sources.py \
      --dataset_root dataset/semantickitti --out outputs/event_characteristics
"""
import argparse
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_raw_events as A  # noqa: E402

OUT = None
POINT_SIZE = 1.2


def save_rgb_image2(path, seq, fid):
    """Save the actual color camera image (KITTI image_2), resized to 1216x352."""
    src = f"{A.ROOT}/sequences/{seq}/image_2/{fid:06d}.png"
    bgr = cv2.imread(src, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(src)
    bgr = cv2.resize(bgr, (A.W, A.H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, bgr)


def save_event_view(path, events, background=None):
    fig = plt.figure(figsize=(A.W / 100, A.H / 100), dpi=100, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])
    if background is None:
        ax.set_facecolor("white")
        fig.patch.set_facecolor("white")
    else:
        ax.imshow(background, cmap="gray", vmin=0, vmax=255)
    on = events[:, 3] > 0
    off = events[:, 3] < 0
    ax.scatter(events[on, 0], events[on, 1], s=POINT_SIZE, c="#ef3b2c", alpha=0.72, linewidths=0)
    ax.scatter(events[off, 0], events[off, 1], s=POINT_SIZE, c="#238bff", alpha=0.72, linewidths=0)
    ax.set_xlim(0, A.W)
    ax.set_ylim(A.H, 0)
    ax.set_axis_off()
    fig.savefig(path, dpi=100, bbox_inches=None, pad_inches=0, facecolor=fig.get_facecolor(), transparent=False)
    plt.close(fig)


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset/semantickitti")
    ap.add_argument("--out", default="outputs/event_characteristics")
    a = ap.parse_args()
    A.set_paths(a.dataset_root, a.out)
    OUT = os.path.join(A.FIG, "figure_3_1_sources")
    os.makedirs(OUT, exist_ok=True)
    reps = json.load(open(os.path.join(A.CSV, "representative_frames.json")))["figure_3_1"]
    records = []
    for seq, fid in reps:
        fid = int(fid)
        base = A.load_base(seq, fid, (A.MAIN_NS,))
        _, image = A.grad_map(seq, fid)
        raw = np.load(A.pth(seq, fid)["raw"])
        tf = base["tf"]
        selected = raw[(raw[:, 2] >= tf - A.MAIN_NS // 2) & (raw[:, 2] < tf + A.MAIN_NS // 2)]
        # Match make_overlay_grid(): at most about 50,000 plotted events, deterministic stride.
        stride = max(1, len(selected) // 50000)
        plotted = selected[::stride]
        stem = f"seq{seq}_frame{fid:06d}"
        reference = os.path.join(OUT, stem + "_rgb_image2.png")
        event_only = os.path.join(OUT, stem + "_raw_events_onoff.png")
        overlay = os.path.join(OUT, stem + "_raw_events_overlay.png")
        save_rgb_image2(reference, seq, fid)
        save_event_view(event_only, plotted)
        save_event_view(overlay, plotted, image)
        records.append({
            "sequence": seq,
            "frame": f"{fid:06d}",
            "reference_time_s": tf / 1e9,
            "window": "[t_f-25 ms, t_f+25 ms)",
            "events_in_window": int(len(selected)),
            "on_events": int((selected[:, 3] > 0).sum()),
            "off_events": int((selected[:, 3] < 0).sum()),
            "plot_stride": int(stride),
            "plotted_events": int(len(plotted)),
            "rgb_image": os.path.relpath(reference, A.HERE),
            "event_only_image": os.path.relpath(event_only, A.HERE),
            "overlay_image": os.path.relpath(overlay, A.HERE),
            "note": "RGB is KITTI image_2 resized to 1216x352. Raw events are on the P0/image_0 event grid and are not pixel-aligned to image_2.",
            "event_point_size_points_squared": POINT_SIZE,
        })
    with open(os.path.join(OUT, "metadata.json"), "w") as f:
        json.dump(records, f, indent=2)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
