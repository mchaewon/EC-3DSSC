"""
Fusion comparison (thesis Table 5.3, "Adaptive Gated"): ECSSC with query-wise 3-way gated fusion
    gate = softmax(MLP([seed_rgb, seed_ego, seed_obj])),  seed = sum_k gate_k * seed_k
instead of fixed weights. Everything else is the same as ../ecssc.py.
"""
_base_ = ['../ecssc.py']
work_dir = 'work_dirs/ecssc_gated'
model = dict(pts_bbox_head=dict(fusion='gated', zero_init_embeds=False))
