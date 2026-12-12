# Event activity in driving scenes (SemanticKITTI-E)

Analysis of where and how strongly events occur in SemanticKITTI-E, in relation to image structure, scene depth, camera motion and moving objects (Section III of the thesis). The scripts run on the CPU and use no trained model.

All maps are on the cam0 (image_0) event grid of 352 × 1216. The grid is the whole original image resized to 352 × 1216 (`geometry.py`).

## Inputs

Besides the files listed in the main README (`events/`, `events_voxel/`, `depth/`, `lidarseg/`, `sequences/`), the analysis needs the stereo depth and the moving-object masks on the event grid:

```bash
python tools/analysis/event_characteristics/prepare_p0ev.py --dataset_root dataset/semantickitti --workers 8
```

| output | content |
|---|---|
| `depth_p0ev/sequences/{seq}/{fid}.npy` | stereo depth (image_2 plane) forward-warped to the event grid. Uses a z-buffer, so the nearest point wins. 0 = no depth. |
| `moving_masks_v1_p0ev/{seq}/{fid}.npy` | LiDAR points projected with P0: −1 no point, 0 static, 1 moving (SemanticKITTI 252–259 except 256) |

Frames are those with a stage-1 query proposal (the frames of the SSC datasets).

## Measures

- **Active-pixel fraction** `A(Ω) = (1/|Ω|) Σ 1[N(u,v) > 0]`.
- **Event rate** `R(Ω) = Σ N(u,v) / (|Ω| Δt)`.
- In both, `N` is the number of ON + OFF raw events of a pixel in a 50 ms window centred on the reference image time. Valid pixels with zero events stay in the denominator.
- **Log-intensity gradient** `G = |∇L|`. `L` is the log intensity of image_0 on the event grid (Sobel / 8).
- **Camera translation speed** `‖c_t − c_{t−1}‖ / (t_t − t_{t−1})` from `poses.txt` and `times.txt`.
- **Event magnitude** `M = Σ_b |V_b|` of the 5-bin event voxel, and the observed response `Y = log(1 + M)`.
- **Static-scene reference** `Ŷ = βᵀ [r16, c64, log(G + ε), log(Φ + ε), −log Z]`, with ε = 1e-3. Its terms:
  - `Φ = |∇L · u_ego|`. Here `u_ego` is the image-plane displacement of the static scene. It is computed from the stereo depth and the relative poses of the neighbouring frames.
  - `r16` and `c64` are 16-px row-band and 64-px column-band indicators.
  - β is fitted by least squares in each frame. The fit uses pixels with 1 < Z < 80 m and excludes a 25 × 25 dilation of the moving-object LiDAR pixels.
- **Residual** `R = Y − Ŷ`.

## Scripts and outputs

| thesis | script | output |
|---|---|---|
| Table 3.1 | `analyze_raw_events.py --mode full` | `tables/table_3_1.{csv,tex}` (rows A and B) |
| Section 3.2, Figure 3.1 (lower panels) | `analyze_raw_events.py --mode full` | `figures/figure_3_1_right.*`, `csv/analysis_A_*.csv` |
| Figure 3.1 (upper panels) | `export_figure_3_1_sources.py` | `figures/figure_3_1_sources/` |
| Section 3.3, Figure 3.2 | `analyze_raw_events.py --mode full` | `figures/figure_3_2_right.*`, `csv/analysis_B_*.csv`, `csv/exclusions_and_thresholds.json` (speed threshold) |
| Section 3.4, Figure 3.3(a)(b) | `static_residual.py --vis_frames <fid>` | `static_residual/panels/<fid>_{a_reference,b_residual}.png` |
| Section 3.4, Figure 3.3(c) | `static_residual.py` | `static_residual/figure_3_3c_magnitude_by_depth.*`, `stats.json` → `curve` |
| Section 3.4, residual difference | `static_residual.py` | `stats.json` → `excess_med` (estimate, 95% CI), `n_frames_excess` |

### `analyze_raw_events.py`

```bash
python tools/analysis/event_characteristics/analyze_raw_events.py --mode full --workers 4 \
    --dataset_root dataset/semantickitti --out outputs/event_characteristics
```

- **A (image gradients).** Uses every 10th frame of the 10 training sequences and of validation sequence 08. Valid pixels are split into within-frame quintiles of `G`, and `A` and `R` are computed for each quintile. The 25 and 100 ms windows are also saved in the CSV files.
- **B (static regions).** Uses all dataset frames with raw events, depth and moving masks. It keeps pixels with a static LiDAR label and valid depth, and computes `R` over six depth intervals (1–5, 5–10, 10–20, 20–30, 30–50 and 50–80 m) and two camera-translation groups. The groups are split at the median translation speed of the training frames, and the same threshold is applied to sequence 08.
- **C (supplementary).** Compares moving and static LiDAR pixels within matched frame × depth × gradient strata.
- `--mode pilot` runs only the input checks. `--mode render` redraws the figures from existing CSV files.

### `static_residual.py`

```bash
python tools/analysis/event_characteristics/static_residual.py --dataset_root dataset/semantickitti \
    --out outputs/event_characteristics/static_residual --seq 08 --vis_frames <fid> ...
```

- Runs over all frames of the sequence (validation sequence 08 by default).
- **Residual difference.** For each frame with at least 20 moving LiDAR pixels, it computes `median(R | moving LiDAR pixels) − median(R | static LiDAR pixels)`. It reports the median over those frames, with a 95% CI from a block bootstrap (blocks of 10 consecutive frames, 2,000 resamples).
- **Figure 3.3(c).** The mean `M` at static and at moving LiDAR pixels in each stereo-depth interval.
- **Panels.** Figure 3.3(a) shows `Ŷ`. Figure 3.3(b) shows `R` over [−2, 2] (red above the reference, blue below). Black contours mark the dilated moving-object pixels.
- **Supplementary results** go to `stats.json` and `objects.csv`: the depth × image-row stratified ratio and AUC, and object-level ratios.
