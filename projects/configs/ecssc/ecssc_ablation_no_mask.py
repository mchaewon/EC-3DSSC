# Ablation: no auxiliary moving-object supervision for E_obj.
# Built on the final fixed-weight model (ecssc.py, (w_rgb, w_geo, w_obj) = (0.4, 0.4, 0.2)); only the ablated part differs.
_base_ = ['./ecssc.py']
work_dir = 'work_dirs/ecssc_ablation_no_mask'
model = dict(lambda_obj=0.0)
