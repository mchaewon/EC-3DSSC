# Ablation: E_ego branch only (E_obj features zeroed, moving-object loss off).
# Built on the final fixed-weight model (ecssc.py, (w_rgb, w_geo, w_obj) = (0.4, 0.4, 0.2)); only the ablated part differs.
_base_ = ['./ecssc.py']
work_dir = 'work_dirs/ecssc_ablation_ego_only'
model = dict(ablation='ego_only')
