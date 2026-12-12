# Ablation: no auxiliary depth supervision for E_ego.
# Built on the final fixed-weight model (ecssc.py, (w_rgb, w_geo, w_obj) = (0.4, 0.4, 0.2)); only the ablated part differs.
_base_ = ['./ecssc.py']
work_dir = 'work_dirs/ecssc_ablation_no_depth'
model = dict(lambda_ego=0.0)
