# ---------------------------------------------
# EC-3DSSC (ECSSC). Built on VoxFormer (https://github.com/NVlabs/VoxFormer),
# NVIDIA Source Code License-NC. See LICENSE.
# ---------------------------------------------
"""
ECSSCHead: separate 3D cross-attention for RGB, E_ego and E_obj features + RGB-event fusion.

Extends VoxFormerHead (stage 2). For the query proposals, three deformable cross-attentions
are run independently on the RGB FPN features, the ego-event features (F_ego) and the
object-motion event features (F_obj). Their seed features are fused per query:

  fusion='fixed' (default, final model):
    seed = w_rgb * seed_rgb + w_geo * seed_ego + w_obj * seed_obj
    with fixed weights w = fusion_weights / sum(fusion_weights), shared by all queries and
    not trained. The final model uses (w_rgb, w_geo, w_obj) = (0.4, 0.4, 0.2).
  fusion='gated' (comparison):
    gate = softmax(MLP([seed_rgb, seed_ego, seed_obj]))   # (N_q, 3), learned per query
    seed = gate[0] * seed_rgb + gate[1] * seed_ego + gate[2] * seed_obj

The fused seeds are then densified with the VoxFormer self-attention and decoded.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import HEADS
from .voxformer_head import VoxFormerHead


class ThreeWayGatedFusion(nn.Module):
    """
    Query-wise adaptive fusion of the RGB / E_ego / E_obj seed features.

    gate = softmax(Linear(3C → 3)):
      gate[:,0]: RGB weight   (ambiguous / static semantics)
      gate[:,1]: E_ego weight (depth-rich static regions)
      gate[:,2]: E_obj weight (motion-rich dynamic regions)
    """
    def __init__(self, embed_dims: int = 128):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dims * 3, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, 3),
        )  # → (N_q, 3) logits → softmax

    def forward(self,
                seed_rgb: torch.Tensor,
                seed_ego: torch.Tensor,
                seed_obj: torch.Tensor) -> torch.Tensor:
        """
        All inputs: (N_q, C)
        returns:    (N_q, C)
        """
        # three weights per query
        logits = self.gate(
            torch.cat([seed_rgb, seed_ego, seed_obj], dim=-1)
        )  # (N_q, 3)
        w = torch.softmax(logits, dim=-1)  # (N_q, 3)

        fused = (w[:, 0:1] * seed_rgb +
                 w[:, 1:2] * seed_ego +
                 w[:, 2:3] * seed_obj)    # (N_q, C)
        return fused


class FixedWeightFusion(nn.Module):
    """
    Fixed-weight fusion of the RGB / E_ego / E_obj seed features.

    w = weights / sum(weights), stored as a (non-trainable) buffer `w`, so the weights used by a
    checkpoint are saved in it. Same weights for every query, in training and inference.
    """
    def __init__(self, weights=(0.4, 0.4, 0.2)):
        super().__init__()
        w = torch.tensor(weights, dtype=torch.float32)
        if w.numel() != 3 or bool((w < 0).any()) or float(w.sum()) <= 0:
            raise ValueError(f'fusion_weights must be 3 non-negative values with a positive sum, got {weights}')
        self.register_buffer('w', w / w.sum(), persistent=True)

    def forward(self,
                seed_rgb: torch.Tensor,
                seed_ego: torch.Tensor,
                seed_obj: torch.Tensor) -> torch.Tensor:
        """All inputs (N_q, C) -> (N_q, C)."""
        w = self.w.to(seed_rgb.dtype)
        return w[0] * seed_rgb + w[1] * seed_ego + w[2] * seed_obj


def zero_init_transformer_embeds(head):
    """Set level_embeds / cams_embeds of the cross / self transformers to 0.

    PerceptionTransformer creates them with torch.Tensor(...) and they are not initialized
    otherwise. The fixed-weight models of the thesis were trained with this zero
    initialization (no random numbers are drawn)."""
    for t in (getattr(head, 'cross_transformer', None), getattr(head, 'self_transformer', None)):
        for n in ('level_embeds', 'cams_embeds'):
            if t is not None and hasattr(t, n):
                getattr(t, n).data.zero_()


FUSIONS = ('fixed', 'gated')


@HEADS.register_module()
class ECSSCHead(VoxFormerHead):
    """
    Separate 3D cross-attention for F_ego / F_obj + RGB-event fusion.

    Args:
      use_event_3d:     run the two event cross-attentions and fuse (False: RGB only).
      fusion:           'fixed' (default) | 'gated'.
      fusion_weights:   (w_rgb, w_geo, w_obj) for fusion='fixed', normalized to sum 1.
      zero_init_embeds: zero-initialize the transformer level / camera embeddings
                        (None: True for 'fixed', False for 'gated', as in the thesis runs).

    Extra forward arguments:
      ego_feats: (B, C, H', W')  E_ego feature (SUM)
      obj_feats: (B, C, H', W')  E_obj feature (DIFF)
      (instead of a single fused ev_feats)
    """

    def __init__(self, *args, use_event_3d: bool = True, fusion: str = 'fixed',
                 fusion_weights=(0.4, 0.4, 0.2), zero_init_embeds=None, **kwargs):
        super().__init__(*args, **kwargs)
        if fusion not in FUSIONS:
            raise ValueError(f'fusion must be one of {FUSIONS}, got {fusion!r}')
        self.use_event_3d = use_event_3d
        self.fusion = fusion
        if use_event_3d:
            # The gate MLP is always built first, so both variants draw the same random numbers
            # for initialization (the fixed-weight models of the thesis were trained this way);
            # for fusion='fixed' it is then replaced and not used.
            self.three_way_fusion = ThreeWayGatedFusion(self.embed_dims)
            if fusion == 'fixed':
                self.three_way_fusion = FixedWeightFusion(fusion_weights)
                w = [round(float(x), 4) for x in self.three_way_fusion.w]
                print(f"[ECSSCHead] fixed-weight fusion (RGB/Geo/Obj) w={w}")
            else:
                print("[ECSSCHead] 3-way gated fusion (RGB/Ego/Obj) enabled")
        if zero_init_embeds is None:
            zero_init_embeds = (fusion == 'fixed')
        if zero_init_embeds:
            zero_init_transformer_embeds(self)

    def _feat_to_mlvl(self, feat_2d, num_cam, target_shape):
        """
        (B, C, H', W') → list of [(B, N, C, H', W')]
        expand the same feature to the N camera views
        """
        B, C, Hf, Wf = feat_2d.shape
        if (Hf, Wf) != target_shape:
            feat_2d = F.interpolate(feat_2d, size=target_shape,
                                     mode='bilinear', align_corners=False)
        return [feat_2d.unsqueeze(1).expand(B, num_cam, C, *target_shape)]

    def forward(self, mlvl_feats, img_metas, target,
                ego_feats=None, obj_feats=None,
                ev_feats=None):  # ev_feats: ignored (kept for API compatibility)
        """
        mlvl_feats: list of (B, N, C, H', W')  ← RGB
        ego_feats:  (B, C, H', W')  ← E_ego (SUM)
        obj_feats:  (B, C, H', W')  ← E_obj (DIFF)
        """
        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype  = mlvl_feats[0].dtype
        tshape = mlvl_feats[0].shape[-2:]  # (H', W')

        bev_queries = self.bev_embed.weight.to(dtype)
        bev_pos_cross = self.positional_encoding(
            torch.zeros((bs, 512, 512),
                        device=bev_queries.device).to(dtype)
        ).to(dtype)
        bev_pos_self = self.positional_encoding(
            torch.zeros((bs, 512, 512),
                        device=bev_queries.device).to(dtype)
        ).to(dtype)

        # ── query proposals ──────────────────────────────────────
        proposal = img_metas[0]['proposal'].reshape(
            self.bev_h, self.bev_w, self.bev_z
        )
        unmasked_idx = np.asarray(
            np.where(proposal.reshape(-1) > 0)
        ).astype(np.int32)
        masked_idx = np.asarray(
            np.where(proposal.reshape(-1) == 0)
        ).astype(np.int32)
        vox_coords, ref_3d = self.get_ref_3d()
        self._vis_unmasked_idx = unmasked_idx
        self._vis_vox_coords = vox_coords

        kwargs = dict(
            bev_h=self.bev_h, bev_w=self.bev_w,
            ref_3d=ref_3d, vox_coords=vox_coords,
            unmasked_idx=unmasked_idx,
            grid_length=(self.real_h / self.bev_h,
                         self.real_w / self.bev_w),
            bev_pos=bev_pos_cross,
            img_metas=img_metas, prev_bev=None,
        )

        # ── 1. RGB cross-attention ─────────────────────────────
        seed_rgb_raw = self.cross_transformer.get_vox_features(
            mlvl_feats, bev_queries, **kwargs
        )
        seed_rgb = seed_rgb_raw[0]
        if seed_rgb.dim() == 3:
            seed_rgb = seed_rgb.squeeze(1)  # (N_q, C)

        # ── 2. E_ego cross-attention (separate) ───────────────────
        use_3d = (self.use_event_3d
                  and ego_feats is not None
                  and obj_feats is not None
                  and hasattr(self, 'three_way_fusion'))

        if use_3d:
            # E_ego: depth cue, helps static-scene queries
            ego_mlvl = self._feat_to_mlvl(ego_feats, num_cam, tshape)
            seed_ego_raw = self.cross_transformer.get_vox_features(
                ego_mlvl, bev_queries, **kwargs
            )
            seed_ego = seed_ego_raw[0]
            if seed_ego.dim() == 3:
                seed_ego = seed_ego.squeeze(1)  # (N_q, C)

            # ── 3. E_obj cross-attention (separate) ──────────────
            # E_obj: motion cue, helps dynamic-object queries
            obj_mlvl = self._feat_to_mlvl(obj_feats, num_cam, tshape)
            seed_obj_raw = self.cross_transformer.get_vox_features(
                obj_mlvl, bev_queries, **kwargs
            )
            seed_obj = seed_obj_raw[0]
            if seed_obj.dim() == 3:
                seed_obj = seed_obj.squeeze(1)  # (N_q, C)

            # ── 4. 3-way Gated Fusion ─────────────────────────
            seed_final = self.three_way_fusion(seed_rgb, seed_ego, seed_obj)

        else:
            seed_final = seed_rgb

        # ── dense voxel features ───────────────────────────────────
        vox_feats = torch.empty(
            (self.bev_h, self.bev_w, self.bev_z, self.embed_dims),
            device=bev_queries.device
        )
        vox_feats_flatten = vox_feats.reshape(-1, self.embed_dims)
        vox_feats_flatten[vox_coords[unmasked_idx[0], 3], :] = seed_final
        vox_feats_flatten[vox_coords[masked_idx[0], 3], :] = \
            self.mask_embed.weight.view(1, self.embed_dims).expand(
                masked_idx.shape[1], self.embed_dims
            ).to(dtype)

        # ── Self-attention diffusion ────────────────────────────
        vox_feats_diff = self.self_transformer.diffuse_vox_features(
            mlvl_feats, vox_feats_flatten, 512, 512,
            ref_3d=ref_3d, vox_coords=vox_coords,
            unmasked_idx=unmasked_idx,
            grid_length=(self.real_h / self.bev_h,
                         self.real_w / self.bev_w),
            bev_pos=bev_pos_self,
            img_metas=img_metas, prev_bev=None,
        )
        vox_feats_diff = vox_feats_diff.reshape(
            self.bev_h, self.bev_w, self.bev_z, self.embed_dims
        )
        out = self.header(
            {"x3d": vox_feats_diff.permute(3, 0, 1, 2).unsqueeze(0)}
        )
        if isinstance(out, dict) and 'ssc_logit' in out:
            self._vis_pred_labels = out['ssc_logit'].argmax(dim=1)[0].detach().cpu()
        return out