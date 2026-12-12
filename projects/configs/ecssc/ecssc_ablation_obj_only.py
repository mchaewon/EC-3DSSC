# Ablation: E_obj branch only (E_ego features zeroed, depth loss off).
# Built on the final fixed-weight model (ecssc.py, (w_rgb, w_geo, w_obj) = (0.4, 0.4, 0.2)); only the ablated part differs.
_base_ = ['./ecssc.py']
work_dir = 'work_dirs/ecssc_ablation_obj_only'
model = dict(ablation='obj_only')
