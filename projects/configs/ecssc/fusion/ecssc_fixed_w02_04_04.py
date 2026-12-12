"""
Fusion-weight sensitivity (thesis Table 5.3): fixed weights (w_rgb, w_geo, w_obj) = (0.2, 0.4, 0.4).
Everything else is the same as ../ecssc.py (final model: (0.4, 0.4, 0.2)).
"""
_base_ = ['../ecssc.py']
work_dir = 'work_dirs/ecssc_fixed_w02_04_04'
model = dict(pts_bbox_head=dict(fusion_weights=(0.2, 0.4, 0.4)))
