import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3VLForConditionalGeneration
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from transformers.modeling_outputs import CausalLMOutputWithPast

@dataclass
class GroundingOutput(CausalLMOutputWithPast):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.Tensor] = None
    vlm: Any = None
    det_outputs: Any = None
    prompt_embed: Any = None
    prompt_mask: Any = None

class VisionConditionedProjector(nn.Module):

    def __init__(self, text_dim=2048, vis_dim=1280, hidden_dim=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.vis_proj = nn.Conv2d(vis_dim, hidden_dim, kernel_size=1)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim))
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, h_text, f_vis, f_mask, text_mask=None):
        q = self.text_proj(h_text)
        v = self.vis_proj(f_vis).flatten(2).transpose(1, 2)
        key_padding_mask = f_mask.flatten(1)
        attn_out, _ = self.cross_attn(query=q, key=v, value=v, key_padding_mask=key_padding_mask)
        x = self.norm1(q + attn_out)
        x = x + self.ffn(self.norm2(x))
        if text_mask is not None:
            x = x * text_mask.unsqueeze(-1).to(x.dtype)
        return x

class ModeAwareThoughtProjector(nn.Module):

    def __init__(self, hidden_dim=256, num_queries=300, max_p_tokens=4, max_r_tokens=6):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.max_p_tokens = int(max_p_tokens)
        self.max_r_tokens = int(max_r_tokens)
        self.perceptual_mixer = nn.Linear(self.max_p_tokens, self.num_queries)
        self.reasoning_mixer = nn.Linear(self.max_p_tokens + self.max_r_tokens, self.num_queries)
        self.perceptual_ffn = nn.Sequential(nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, self.hidden_dim * 4), nn.GELU(), nn.Linear(self.hidden_dim * 4, self.hidden_dim))
        self.reasoning_ffn = nn.Sequential(nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, self.hidden_dim * 4), nn.GELU(), nn.Linear(self.hidden_dim * 4, self.hidden_dim))
        self.out_norm = nn.LayerNorm(self.hidden_dim)

    def _pad_token_set(self, embeds, mask, max_tokens):
        B, _, D = embeds.shape
        out = embeds.new_zeros(B, max_tokens, D)
        out_mask = torch.zeros(B, max_tokens, dtype=torch.bool, device=embeds.device)
        if mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
        keep = min(max_tokens, embeds.shape[1])
        if keep > 0:
            out[:, :keep] = embeds[:, :keep]
            out_mask[:, :keep] = mask[:, :keep]
            out[:, :keep] = out[:, :keep] * out_mask[:, :keep].unsqueeze(-1).to(out.dtype)
        return (out, out_mask)

    def forward(self, p_embeds, p_mask, r_embeds=None, r_mask=None):
        p_tokens, _ = self._pad_token_set(p_embeds, p_mask, self.max_p_tokens)
        if r_embeds is None:
            r_embeds = p_embeds.new_zeros(p_embeds.shape[0], 0, p_embeds.shape[-1])
        if r_mask is None:
            r_mask = torch.zeros(r_embeds.shape[:2], dtype=torch.bool, device=p_embeds.device)
        r_tokens, r_mask = self._pad_token_set(r_embeds, r_mask, self.max_r_tokens)
        perceptual_queries = self.perceptual_mixer(p_tokens.transpose(1, 2)).transpose(1, 2)
        perceptual_queries = perceptual_queries + self.perceptual_ffn(perceptual_queries)
        reasoning_tokens = torch.cat([p_tokens, r_tokens], dim=1)
        reasoning_queries = self.reasoning_mixer(reasoning_tokens.transpose(1, 2)).transpose(1, 2)
        reasoning_queries = reasoning_queries + self.reasoning_ffn(reasoning_queries)
        use_reasoning = r_mask.any(dim=1, keepdim=True).unsqueeze(-1)
        object_queries = torch.where(use_reasoning, reasoning_queries, perceptual_queries)
        return self.out_norm(object_queries)

class ReasoningGuidedDecoder(nn.Module):

    def __init__(self, vis_dim=1280, hidden_dim=256, num_layers=3, num_queries=300):
        super().__init__()
        self.neck = nn.Sequential(nn.Conv2d(vis_dim, hidden_dim, kernel_size=1), nn.GroupNorm(32, hidden_dim), nn.GELU())
        self.obj_query_embed = nn.Embedding(num_queries, hidden_dim)
        self.presence_token_embed = nn.Embedding(1, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, dim_feedforward=1024, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.box_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4), nn.Sigmoid())
        self.obj_score_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for module in self.obj_score_head.modules():
            if isinstance(module, nn.Linear):
                if module.out_features == 1:
                    nn.init.constant_(module.bias, bias_value)
        self.presence_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.text_norm = nn.LayerNorm(256)
        self.query_norm = nn.LayerNorm(256)
        self.dropout_text = nn.Dropout(0.1)

    def forward(self, f_vis, f_mask, object_queries):
        B = f_vis.shape[0]
        feat = self.neck(f_vis)
        memory = feat.flatten(2).transpose(1, 2)
        memory_mask = f_mask.flatten(1)
        obj_queries = object_queries.to(memory.dtype)
        pres_token = self.presence_token_embed.weight.unsqueeze(0).expand(B, -1, -1)
        pres_token = pres_token + obj_queries.mean(dim=1, keepdim=True)
        tgt = torch.cat([pres_token, obj_queries], dim=1)
        output = self.transformer_decoder(tgt=tgt, memory=memory, memory_key_padding_mask=memory_mask)
        out_pres = output[:, 0, :]
        out_objs = output[:, 1:, :]
        outputs_class = self.obj_score_head(out_objs)
        raw_coords = self.box_head(out_objs)
        weights = torch.softmax(outputs_class.flatten(1), dim=-1).unsqueeze(-1)
        return {'pred_boxes': raw_coords, 'pred_obj_logits': outputs_class, 'presence_logits': self.presence_head(out_pres)}
class SlotCompressor(nn.Module):
    """Compress a token sequence into a fixed set of learned slots."""

    def __init__(self, hidden_dim=2048, num_heads=8, num_slots=4):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(1, num_slots, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim))
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, key_padding_mask=None):
        B = x.size(0)
        q = self.slots.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(query=q, key=x, value=x, key_padding_mask=key_padding_mask)
        out = self.norm1(q + self.res_scale * attn_out)
        out = self.norm2(out + self.ffn(out))
        return out

class FusedLayer(nn.Module):
    """Fuse text, vision, and latent-query representations."""

    def __init__(self, hidden_dim=2048, num_heads=8):
        super().__init__()
        self.attn_t_from_v = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.attn_v_from_t = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.attn_l_from_tv = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm_t = nn.LayerNorm(hidden_dim)
        self.norm_v = nn.LayerNorm(hidden_dim)
        self.norm_l = nn.LayerNorm(hidden_dim)
        self.ffn_t = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim))
        self.ffn_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim))
        self.ffn_l = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim))
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, T, V, LQ, t_mask=None, v_mask=None):
        delta_t, _ = self.attn_t_from_v(query=T, key=V, value=V, key_padding_mask=v_mask)
        T = self.norm_t(T + self.res_scale * delta_t)
        T = T + self.ffn_t(T)
        delta_v, _ = self.attn_v_from_t(query=V, key=T, value=T, key_padding_mask=t_mask)
        V = self.norm_v(V + self.res_scale * delta_v)
        V = V + self.ffn_v(V)
        TV = torch.cat([T, V], dim=1)
        if t_mask is not None and v_mask is not None:
            tv_mask = torch.cat([t_mask, v_mask], dim=1)
        else:
            tv_mask = None
        delta_l, _ = self.attn_l_from_tv(query=LQ, key=TV, value=TV, key_padding_mask=tv_mask)
        LQ = self.norm_l(LQ + self.res_scale * delta_l)
        LQ = LQ + self.ffn_l(LQ)
        return (T, V, LQ)

class ExternalAggregator(nn.Module):

    def __init__(self, hidden_dim=2048, num_heads=8, num_text_slots=4, num_visual_slots=4, num_latent_queries=4, pooled_hw=(4, 4)):
        super().__init__()
        self.pooled_hw = pooled_hw
        self.learnable_query = nn.Parameter(torch.randn(1, num_latent_queries, hidden_dim) * 0.02)
        self.text_compressor = SlotCompressor(hidden_dim, num_heads, num_text_slots)
        self.visual_compressor = SlotCompressor(hidden_dim, num_heads, num_visual_slots)
        self.fused_layer = FusedLayer(hidden_dim, num_heads)
        self.mlp = nn.Sequential(nn.Linear(num_latent_queries * hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self._visual_cache = None

    def set_visual_context(self, f_vis, f_mask=None):
        self._visual_cache = (f_vis, f_mask)

    def _build_visual_tokens(self, f_vis, f_mask):
        Hp, Wp = self.pooled_hw
        pooled = F.adaptive_avg_pool2d(f_vis, (Hp, Wp))
        tokens = pooled.flatten(2).transpose(1, 2)
        if f_mask is None:
            mask = None
        else:
            pooled_mask = F.interpolate(f_mask.unsqueeze(1).float(), size=(Hp, Wp), mode='nearest').squeeze(1)
            mask = pooled_mask.flatten(1).bool()
        return (tokens, mask)

    def forward(self, context_hidden_states, context_mask=None):
        if self._visual_cache is None:
            raise RuntimeError('visual context not set')
        f_vis, f_mask = self._visual_cache
        self._visual_cache = None
        visual_tokens, visual_mask = self._build_visual_tokens(f_vis, f_mask)
        T = self.text_compressor(context_hidden_states, context_mask)
        V = self.visual_compressor(visual_tokens, visual_mask)
        B = context_hidden_states.size(0)
        LQ = self.learnable_query.expand(B, -1, -1)
        T, V, LQ = self.fused_layer(T, V, LQ)
        T, V, LQ = self.fused_layer(T, V, LQ)
        agg = LQ.reshape(B, -1)
        agg = self.mlp(agg)
        agg = self.norm(agg)
        return agg.unsqueeze(1)
class LocalVisionZoomInV5(nn.Module):

    def __init__(self, vis_dim, hidden_dim, num_vis_tokens=9, grid_n=3, num_heads=8, local_bias=1.0, bg_bias=0.1):
        super().__init__()
        self.grid_n = grid_n
        self.num_vis_tokens = num_vis_tokens
        self.hidden_dim = hidden_dim
        self.local_bias = local_bias
        self.bg_bias = bg_bias
        self.query = nn.Parameter(torch.randn(1, num_vis_tokens, hidden_dim) * 0.02)
        self.proj = nn.Conv2d(vis_dim, hidden_dim, kernel_size=1)
        self.local_enhance = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim), nn.GELU(), nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
        self.global_enhance = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.GELU(), nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
        self.evi_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.cross_attn_1 = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.cross_attn_2 = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim))
        self.norm4 = nn.LayerNorm(hidden_dim)

    def build_weight_map(self, f_vis, grid_ids_tensor):
        """
        Args:
            f_vis: [B, C, H, W]
            grid_ids_tensor: [B, N]

        Returns:
            weight_map: [B, 1, H, W]
        """
        B, _, H, W = f_vis.shape
        weight_map = torch.full((B, 1, H, W), self.bg_bias, device=f_vis.device, dtype=f_vis.dtype)
        for b in range(B):
            valid_ids = grid_ids_tensor[b][grid_ids_tensor[b] != -1]
            if valid_ids.numel() == 0:
                weight_map[b, 0, :, :] = 1.0
                continue
            for gid in valid_ids:
                gid = gid.item()
                row = gid // self.grid_n
                col = gid % self.grid_n
                r_start = row * H // self.grid_n
                r_end = (row + 1) * H // self.grid_n
                c_start = col * W // self.grid_n
                c_end = (col + 1) * W // self.grid_n
                weight_map[b, 0, r_start:r_end, c_start:c_end] = self.local_bias
        weight_map = F.avg_pool2d(weight_map, kernel_size=3, stride=1, padding=1)
        weight_map = weight_map.clamp(min=self.bg_bias, max=self.local_bias)
        return weight_map

    def summarize_evi(self, evi_hidden_state, B, device, dtype):
        """
        Args:
            evi_hidden_state: [B, T, D] or [B, D]

        Returns:
            evi_vec: [B, D]
        """
        if evi_hidden_state.dim() == 3:
            evi_vec = evi_hidden_state.mean(dim=1)
        else:
            evi_vec = evi_hidden_state
        evi_vec = evi_vec[:B].to(device=device, dtype=dtype)
        evi_vec = self.evi_proj(evi_vec)
        return evi_vec

    def forward(self, f_vis, grid_ids_tensor, evi_hidden_state):
        """
        Args:
            f_vis: [B, vis_dim, H, W]
            grid_ids_tensor: [B, N]
            evi_hidden_state: [B, T, hidden_dim] or [B, hidden_dim]

        Returns:
            out: [B, num_vis_tokens, hidden_dim]
        """
        B_fvis = f_vis.shape[0]
        B_grid = grid_ids_tensor.shape[0]
        B_evi = evi_hidden_state.shape[0]
        B = min(B_fvis, B_grid, B_evi)
        f_vis = f_vis[:B]
        grid_ids_tensor = grid_ids_tensor[:B]
        weight_map = self.build_weight_map(f_vis, grid_ids_tensor)
        feat = self.proj(f_vis)
        evi_vec = self.summarize_evi(evi_hidden_state=evi_hidden_state, B=B, device=f_vis.device, dtype=feat.dtype)
        global_feat = self.global_enhance(feat)
        weighted_feat = self.local_enhance(feat * weight_map)
        global_patches = global_feat.flatten(2).transpose(1, 2)
        weighted_patches = weighted_feat.flatten(2).transpose(1, 2)
        query = self.query.expand(B, -1, -1) + evi_vec.unsqueeze(1)
        attn_out1, _ = self.cross_attn_1(query, global_patches, global_patches)
        out = self.norm1(query + attn_out1)
        attn_out2, _ = self.cross_attn_2(out, weighted_patches, weighted_patches)
        out = self.norm2(out + attn_out2)
        self_out, _ = self.self_attn(out, out, out)
        out = self.norm3(out + self_out)
        ffn_out = self.ffn(out)
        out = self.norm4(out + ffn_out)
        return out
class StopOnVisStart(StoppingCriteria):

    def __init__(self, vis_start_id):
        self.vis_start_id = vis_start_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return input_ids[0, -1].item() == self.vis_start_id

class Qwen3VLGroundingPrompt(Qwen3VLForConditionalGeneration):
    """
    Qwen3-VL + GroundingDINO (Swin backbone ckpt). The VLM special token
    hidden state is projected to the detector text space; no BERT encoding.
    """

    def __init__(self, config, det_token_ids=[], img_token_ids=[], evi_token_ids=[], agg_token_ids=[], trigger_token_ids=[], vis_placeholder_ids=[], vis_start_id=None, vis_end_id=None, num_queries=300, max_p_tokens=4, max_r_tokens=6, p_token_grid_size=3, r_token_grid_size=5):
        super().__init__(config)
        self.config = config
        self.det_token_ids = det_token_ids
        self.img_token_ids = img_token_ids
        self.evi_token_ids = evi_token_ids
        self.trigger_token_ids = trigger_token_ids
        self.vis_placeholder_ids = vis_placeholder_ids
        self.vis_start_id = vis_start_id
        self.vis_end_id = vis_end_id
        self.vis_dim = getattr(config.vision_config, 'out_hidden_size', 2048)
        self.text_dim = config.text_config.hidden_size
        self.spatial_merge_size = getattr(config.vision_config, 'spatial_merge_size', 2)
        self.hidden_dim = 256
        self.num_queries = int(num_queries)
        self.max_p_tokens = int(max_p_tokens)
        self.max_r_tokens = int(max_r_tokens)
        self.p_token_grid_size = int(p_token_grid_size)
        self.r_token_grid_size = int(r_token_grid_size)
        self.prompt_projector = VisionConditionedProjector(self.text_dim, self.vis_dim, self.hidden_dim)
        self.thought_query_projector = ModeAwareThoughtProjector(hidden_dim=self.hidden_dim, num_queries=self.num_queries, max_p_tokens=self.max_p_tokens, max_r_tokens=self.max_r_tokens)
        self.grounding_decoder = ReasoningGuidedDecoder(self.vis_dim, self.hidden_dim, num_queries=self.num_queries)
        self.register_buffer('_cur_target_img_idx', torch.zeros(1, dtype=torch.long))
        self.aggregator = ExternalAggregator(hidden_dim=self.text_dim)
        self.agg_token_id = agg_token_ids
        if self.vis_placeholder_ids:
            self.zoom_in_module = LocalVisionZoomInV5(vis_dim=self.vis_dim, hidden_dim=self.text_dim, num_vis_tokens=len(self.vis_placeholder_ids), grid_n=self.p_token_grid_size)

    def restore_visual_features(self, visual_embeds, grid_thw):
        device = visual_embeds.device
        dtype = visual_embeds.dtype
        batch_size = grid_thw.shape[0]
        sizes = grid_thw[:, 1:]
        feat_sizes = sizes // self.spatial_merge_size
        max_h, max_w = feat_sizes.max(dim=0).values
        max_h, max_w = (int(max_h), int(max_w))
        padded_feats = torch.zeros(batch_size, self.vis_dim, max_h, max_w, dtype=dtype, device=device)
        pad_masks = torch.ones(batch_size, max_h, max_w, dtype=torch.bool, device=device)
        start_idx = 0
        for i in range(batch_size):
            h, w = feat_sizes[i].tolist()
            num_patches = h * w
            if start_idx + num_patches <= visual_embeds.shape[0]:
                img_tokens = visual_embeds[start_idx:start_idx + num_patches]
                if num_patches > 0:
                    img_map = img_tokens.view(h, w, self.vis_dim).permute(2, 0, 1)
                    padded_feats[i, :, :h, :w] = img_map
                    pad_masks[i, :h, :w] = False
            start_idx += num_patches
        return (padded_feats, pad_masks)

    def _extract_special_embeddings(self, last_hidden_state, input_ids, token_ids, *, max_objs, return_grid_ids=False):
        B, _, D = last_hidden_state.shape
        device = last_hidden_state.device
        is_special = torch.zeros_like(input_ids, dtype=torch.bool)
        id_to_index = {int(tid): idx for idx, tid in enumerate(token_ids)}
        for tid in token_ids:
            is_special |= input_ids == tid
        embeds = torch.zeros(B, max_objs, D, device=device, dtype=last_hidden_state.dtype)
        mask = torch.zeros(B, max_objs, dtype=torch.bool, device=device)
        grid_ids = None
        if return_grid_ids:
            grid_ids = torch.full((B, max_objs), -1, dtype=torch.long, device=device)
        for b in range(B):
            indices = torch.where(is_special[b])[0]
            num_found = min(len(indices), max_objs)
            if num_found <= 0:
                continue
            embeds[b, :num_found] = last_hidden_state[b, indices[:num_found]]
            mask[b, :num_found] = True
            if grid_ids is not None:
                for i in range(num_found):
                    tid = int(input_ids[b, indices[i]].item())
                    if tid in id_to_index:
                        grid_ids[b, i] = id_to_index[tid]
        if return_grid_ids:
            return (embeds, mask, grid_ids)
        return (embeds, mask)

    def _extract_prompt_embedding(self, last_hidden_state, input_ids, max_objs=None):
        if max_objs is None:
            max_objs = self.max_p_tokens
        return self._extract_special_embeddings(last_hidden_state, input_ids, self.det_token_ids, max_objs=max_objs)

    def _extract_evi_embedding(self, last_hidden_state, input_ids, max_objs=None):
        if max_objs is None:
            max_objs = self.max_r_tokens
        return self._extract_special_embeddings(last_hidden_state, input_ids, self.evi_token_ids, max_objs=max_objs)

    def _extract_agg_embedding(self, last_hidden_state, input_ids, max_objs=1):
        if self.agg_token_id is None:
            B, _, D = last_hidden_state.shape
            empty = torch.zeros(B, max_objs, D, device=last_hidden_state.device, dtype=last_hidden_state.dtype)
            mask = torch.zeros(B, max_objs, dtype=torch.bool, device=last_hidden_state.device)
            return (empty, mask)
        return self._extract_special_embeddings(last_hidden_state, input_ids, [int(self.agg_token_id)], max_objs=max_objs)

    def _extract_target_img_info(self, input_ids):
        B = input_ids.shape[0]
        target_indices = torch.full((B,), -1, dtype=torch.long, device=input_ids.device)
        found_mask = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        id_to_idx = {tid: i for i, tid in enumerate(self.img_token_ids)}
        for b in range(B):
            for tid in self.img_token_ids:
                if (input_ids[b] == tid).any():
                    target_indices[b] = id_to_idx[tid]
                    found_mask[b] = True
                    break
        return (target_indices, found_mask)

    def _replace_agg_embedding_with_hook(self, input_ids, agg_embed):
        """Replace aggregate-token embeddings and return the hook handle."""
        emb_layer = self.model.get_input_embeddings()
        agg_id = int(self.agg_token_id)
        pos_mask = input_ids == agg_id

        def _hook(module, inp, out):
            out = out.clone()
            if pos_mask.any():
                for b in range(out.size(0)):
                    if pos_mask[b].any():
                        out[b, pos_mask[b], :] = agg_embed[b, 0, :].to(out.dtype)
            return out
        return emb_layer.register_forward_hook(_hook)

    def combine_det_and_evi(self, det_embedding=None, det_mask=None, evi_embedding=None, evi_mask=None):
        parts = []
        if det_mask is not None and det_embedding is not None:
            parts.append(det_embedding * det_mask.unsqueeze(-1).to(det_embedding.dtype))
        if evi_mask is not None and evi_embedding is not None:
            parts.append(evi_embedding * evi_mask.unsqueeze(-1).to(evi_embedding.dtype))
        if not parts:
            if det_embedding is not None:
                B, _, D = det_embedding.shape
                return det_embedding.new_zeros(B, 0, D)
            if evi_embedding is not None:
                B, _, D = evi_embedding.shape
                return evi_embedding.new_zeros(B, 0, D)
            raise ValueError('combine_det_and_evi requires at least one embedding tensor.')
        return torch.cat(parts, dim=1)

    def _build_object_queries(self, p_embeds, p_mask, r_embeds, r_mask, f_vis, f_mask):
        B = f_vis.shape[0]
        hidden_dtype = f_vis.dtype
        if p_embeds.shape[1] > 0:
            aligned_p = self.prompt_projector(p_embeds.to(hidden_dtype), f_vis, f_mask, text_mask=p_mask)
        else:
            aligned_p = f_vis.new_zeros(B, 0, self.hidden_dim)
        if r_embeds is not None and r_embeds.shape[1] > 0:
            aligned_r = self.prompt_projector(r_embeds.to(hidden_dtype), f_vis, f_mask, text_mask=r_mask)
        else:
            aligned_r = f_vis.new_zeros(B, 0, self.hidden_dim)
        return self.thought_query_projector(aligned_p, p_mask, aligned_r, r_mask)

    def _extract_det_embedding(self, last_hidden_state, input_ids, max_objs=None):
        if max_objs is None:
            max_objs = self.max_p_tokens
        return self._extract_special_embeddings(last_hidden_state, input_ids, self.det_token_ids, max_objs=max_objs, return_grid_ids=True)

    def forward(self, input_ids: torch.LongTensor=None, attention_mask: Optional[torch.Tensor]=None, position_ids: Optional[torch.LongTensor]=None, past_key_values: Optional[List[torch.FloatTensor]]=None, inputs_embeds: Optional[torch.FloatTensor]=None, labels: Optional[torch.LongTensor]=None, use_cache: Optional[bool]=None, output_attentions: Optional[bool]=None, output_hidden_states: Optional[bool]=None, return_dict: Optional[bool]=None, pixel_values: Optional[torch.Tensor]=None, pixel_values_videos: Optional[torch.Tensor]=None, image_grid_thw: Optional[torch.Tensor]=None, video_grid_thw: Optional[torch.Tensor]=None, rope_deltas: Optional[torch.Tensor]=None, **kwargs) -> Dict[str, Any]:
        device = self.device
        B = input_ids.shape[0]
        self._cur_target_img_idx = torch.zeros(B, dtype=torch.long, device=device)
        if rope_deltas is None:
            rope_deltas = kwargs.get('rope_deltas', None)
        if past_key_values is not None and rope_deltas is None:
            rope_deltas = getattr(self, '_cached_rope_deltas', None)
        is_decoding = past_key_values is not None and input_ids.shape[1] == 1
        if is_decoding:
            pixel_values = None
            pixel_values_videos = None
            if rope_deltas is not None:
                image_grid_thw = None
                video_grid_thw = None
        f_vis = None
        f_mask = None
        cur_target_img_idx, found_mask = self._extract_target_img_info(input_ids)
        if pixel_values is not None and image_grid_thw is not None:
            raw_vis, deepstack_feature = self.visual(pixel_values, grid_thw=image_grid_thw)
            all_f_vis, all_f_mask = self.restore_visual_features(raw_vis, image_grid_thw)
            self._visual_context_cache = (all_f_vis, all_f_mask)
            self._image_grid_thw = image_grid_thw
            vision_start_id = 151652
            self._images_per_sample = (input_ids == vision_start_id).sum(dim=1)
            self._batch_offsets = torch.cat([torch.tensor([0], device=self.device), self._images_per_sample.cumsum(dim=0)[:-1]])
        elif hasattr(self, '_visual_context_cache') and self._visual_context_cache is not None:
            all_f_vis, all_f_mask = self._visual_context_cache
        safe_target_idx = torch.min(cur_target_img_idx, self._images_per_sample - 1).clamp(min=0)
        if found_mask.any():
            self._cur_target_img_idx[found_mask] = safe_target_idx[found_mask]
            global_target_indices = self._batch_offsets + self._cur_target_img_idx
            f_vis = all_f_vis[global_target_indices]
            f_mask = all_f_mask[global_target_indices]
        else:
            global_target_indices = self._batch_offsets
            f_vis = all_f_vis[global_target_indices]
            f_mask = all_f_mask[global_target_indices]
        hook_handle = None
        has_agg = input_ids is not None and (input_ids == int(self.agg_token_id)).any().item()
        has_cache = getattr(self, '_context_hs_cache', None) is not None
        is_decoding = past_key_values is not None and input_ids is not None and (input_ids.shape[1] == 1)
        agg_is_current_token = is_decoding and (input_ids[:, -1] == int(self.agg_token_id)).any().item()
        force_prefill = not is_decoding and has_agg
        do_agg_hook = agg_is_current_token or force_prefill
        if do_agg_hook:
            emb_layer = self.model.get_input_embeddings()
            if agg_is_current_token:
                context_hs = self._context_hs_cache
            else:
                with torch.no_grad():
                    tmp = super().forward(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw, output_hidden_states=True, use_cache=False, return_dict=True, rope_deltas=rope_deltas)
                context_hs = tmp.hidden_states[-1]
            self.aggregator.set_visual_context(f_vis, f_mask)
            agg_embed = self.aggregator(context_hs, context_mask=attention_mask == 0 if attention_mask is not None else None)

            def _emb_hook(module, inp, out):
                out = out.clone()
                if input_ids is None:
                    return out
                pos_mask = input_ids == int(self.agg_token_id)
                if pos_mask.any():
                    for b in range(out.size(0)):
                        if pos_mask[b].any():
                            out[b, pos_mask[b], :] = agg_embed[b, 0, :].to(out.dtype)
                return out
            hook_handle = emb_layer.register_forward_hook(_emb_hook)
        output_hidden_states = True
        with torch.no_grad():
            ctx_out = super().forward(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw, output_hidden_states=True, use_cache=False, return_dict=True, **{k: v for k, v in kwargs.items() if k != 'past_key_values'})
        vis_hook_handle = None
        if getattr(self, '_collect_evi_token', False) and input_ids is not None and (getattr(self, 'vis_start_id', None) is not None):
            has_vis = (input_ids == self.vis_start_id).any(dim=1)
            has_vis_local = bool(has_vis.any().item())
            if has_vis_local:
                    active_indices = torch.where(has_vis)[0]
                    B_active = len(active_indices)
                    if pixel_values is not None and image_grid_thw is not None:
                        cur_target_img_idx, found_mask = self._extract_target_img_info(input_ids)
                        target_img_offsets = self._batch_offsets + torch.where(found_mask, cur_target_img_idx, torch.tensor(0, device=self.device))
                        active_f_vis = all_f_vis[target_img_offsets[active_indices]]
                    elif hasattr(self, '_visual_context_cache') and self._visual_context_cache is not None:
                        all_f_vis, _ = self._visual_context_cache
                        cur_target_img_idx, found_mask = self._extract_target_img_info(input_ids)
                        if not hasattr(self, '_batch_offsets'):
                            self._batch_offsets = torch.zeros(input_ids.size(0), dtype=torch.long, device=self.device)
                        target_img_offsets = self._batch_offsets + torch.where(found_mask, cur_target_img_idx, torch.tensor(0, device=self.device))
                        active_f_vis = all_f_vis[target_img_offsets[active_indices]]
                    else:
                        active_f_vis = torch.zeros(B_active, self.vis_dim, 24, 24, device=self.device, dtype=self.dtype)
                    active_grid_ids = torch.full((B_active, self.max_p_tokens), -1, dtype=torch.long, device=self.device)
                    for idx, b_idx in enumerate(active_indices):
                        all_ids = []
                        if getattr(self, '_collect_evi_token', False):
                            if hasattr(self, '_cached_det_token') and 'grid_ids' in self._cached_det_token:
                                for g_ids in self._cached_det_token['grid_ids']:
                                    if b_idx < len(g_ids):
                                        all_ids.extend(g_ids[b_idx][g_ids[b_idx] != -1].tolist())
                        else:
                            for tid in input_ids[b_idx]:
                                tid = tid.item()
                                if tid in self.det_token_ids:
                                    all_ids.append(self.det_token_ids.index(tid))
                        all_ids = list(dict.fromkeys(all_ids))
                        num = min(len(all_ids), self.max_p_tokens)
                        if num > 0:
                            active_grid_ids[idx, :num] = torch.tensor(all_ids[:num], device=self.device)
                    hidden_states = ctx_out.hidden_states[-1]
                    agg_hidden, agg_mask = self._extract_agg_embedding(hidden_states, input_ids)
                    focus_hidden = agg_hidden[active_indices]
                    missing_focus = ~agg_mask[active_indices].any(dim=1)
                    if missing_focus.any():
                        prompt_hidden, prompt_mask = self._extract_prompt_embedding(hidden_states, input_ids)
                        prompt_hidden = prompt_hidden[active_indices]
                        prompt_mask = prompt_mask[active_indices]
                        prompt_denom = prompt_mask.sum(dim=1, keepdim=True).clamp_min(1).to(prompt_hidden.dtype)
                        prompt_mean = (prompt_hidden * prompt_mask.unsqueeze(-1).to(prompt_hidden.dtype)).sum(dim=1, keepdim=True) / prompt_denom.unsqueeze(-1)
                        focus_hidden = focus_hidden.clone()
                        focus_hidden[missing_focus] = prompt_mean[missing_focus]
                    visual_embeds = self.zoom_in_module(active_f_vis, active_grid_ids, focus_hidden)
                    visual_embeds = torch.nan_to_num(visual_embeds, nan=0.0, posinf=0.0, neginf=0.0)

                    def _vis_emb_hook(module, inp, out):
                        out = out.clone()
                        curr_input_ids = inp[0]
                        for idx, b_idx in enumerate(active_indices):
                            if b_idx >= out.shape[0]:
                                continue
                            for i, vis_id in enumerate(self.vis_placeholder_ids):
                                pos = (curr_input_ids[b_idx] == vis_id).nonzero(as_tuple=True)[0]
                                if len(pos) > 0:
                                    out[b_idx, pos, :] = visual_embeds[idx, i, :].to(out.dtype)
                        return out
                    vis_hook_handle = self.model.get_input_embeddings().register_forward_hook(_vis_emb_hook)
        try:
            vlm_outputs = super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache, output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=return_dict, pixel_values=pixel_values, pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, rope_deltas=rope_deltas)
        finally:
            if hook_handle is not None:
                hook_handle.remove()
            if vis_hook_handle is not None:
                vis_hook_handle.remove()
        if vlm_outputs.hidden_states is not None:
            last_hs = vlm_outputs.hidden_states[-1]
            if getattr(self, '_context_hs_cache', None) is None:
                self._context_hs_cache = last_hs
            else:
                self._context_hs_cache = torch.cat([self._context_hs_cache, last_hs], dim=1)
        if getattr(vlm_outputs, 'rope_deltas', None) is not None:
            self._cached_rope_deltas = vlm_outputs.rope_deltas
        if f_vis is not None:
            det_outputs = {'pred_boxes': torch.zeros(B, self.num_queries, 4, device=device), 'pred_logits': torch.zeros(B, self.num_queries, 1, device=device), 'global_presence': torch.zeros(B, 1, device=device), 'mask': torch.zeros(B, dtype=torch.bool, device=device)}
            prompt_embeds, prompt_mask, det_grid_ids = self._extract_det_embedding(vlm_outputs.hidden_states[-1], input_ids)
            evi_embeds, evi_mask = self._extract_evi_embedding(vlm_outputs.hidden_states[-1], input_ids)
            if getattr(self, '_collect_evi_token', False):
                if not hasattr(self, '_cached_det_token'):
                    self._cached_det_token = {'det_embed': [], 'det_mask': [], 'grid_ids': []}
                    self._has_unprocessed_tokens = False
                if prompt_mask.any():
                    self._cached_det_token['det_embed'].append(prompt_embeds)
                    self._cached_det_token['det_mask'].append(prompt_mask)
                    self._cached_det_token['grid_ids'].append(det_grid_ids)
                    self._has_unprocessed_tokens = True
                if evi_mask.any():
                    self._cached_evi_token['evi_embed'].append(evi_embeds)
                    self._cached_evi_token['evi_mask'].append(evi_mask)
                    self._has_unprocessed_tokens = True
                is_trigger = False
                if input_ids is not None and hasattr(self, 'trigger_token_ids') and (self.trigger_token_ids is not None):
                    last_ids = input_ids[:, -1]
                    trig = torch.zeros_like(last_ids, dtype=torch.bool)
                    for tid in self.trigger_token_ids:
                        trig |= last_ids == int(tid)
                    is_trigger = bool(trig.any().item())
                if is_trigger and getattr(self, '_has_unprocessed_tokens', False):
                    B = f_vis.shape[0]
                    D = self.text_dim
                    merged_det_emb, merged_det_mask = self.merge_evi_cache(self._cached_det_token['det_embed'], self._cached_det_token['det_mask'], B=B, D=D, device=device)
                    merged_evi_emb, merged_evi_mask = self.merge_evi_cache(self._cached_evi_token['evi_embed'], self._cached_evi_token['evi_mask'], B=B, D=D, device=device)
                    object_queries = self._build_object_queries(merged_det_emb, merged_det_mask, merged_evi_emb, merged_evi_mask, f_vis, f_mask)
                    res = self.grounding_decoder(f_vis, f_mask, object_queries)
                    det_outputs = {'pred_boxes': res['pred_boxes'], 'pred_logits': res['pred_obj_logits'], 'global_presence': res['presence_logits'], 'mask': torch.ones(B, dtype=torch.bool, device=device)}
                    if getattr(self, '_collect_det_outputs', False):
                        self._temp_det_results.append({'det_outputs': det_outputs, 'step_idx': len(self._temp_det_results)})
                    self._has_unprocessed_tokens = False
        else:
            det_outputs = {'pred_boxes': torch.zeros(B, self.num_queries, 4, device=device), 'pred_logits': torch.zeros(B, self.num_queries, 1, device=device), 'global_presence': torch.zeros(B, 1, device=device), 'mask': torch.zeros(B, dtype=torch.bool, device=device)}
            prompt_embeds, prompt_mask = self._extract_prompt_embedding(vlm_outputs.hidden_states[-1], input_ids)
        return GroundingOutput(loss=vlm_outputs.loss, logits=vlm_outputs.logits, past_key_values=vlm_outputs.past_key_values, hidden_states=vlm_outputs.hidden_states, attentions=vlm_outputs.attentions, rope_deltas=getattr(vlm_outputs, 'rope_deltas', None), vlm=vlm_outputs, det_outputs=det_outputs, prompt_embed=prompt_embeds, prompt_mask=prompt_mask)

    def _get_zoom_evi_hidden(self, input_ids, hidden_states, active_indices, device, dtype):
        """Return evidence hidden states with shape [B_active, T, D]."""
        B_active = len(active_indices)
        D = self.text_dim
        if getattr(self, '_collect_evi_token', False):
            if hasattr(self, '_cached_evi_token') and len(self._cached_evi_token.get('evi_embed', [])) > 0:
                merged_evi_emb, merged_evi_mask = self.merge_evi_cache(self._cached_evi_token['evi_embed'], self._cached_evi_token['evi_mask'], B=input_ids.shape[0], D=D, device=device)
                active_evi_hidden = merged_evi_emb[active_indices].to(dtype=dtype)
                return active_evi_hidden
            return torch.zeros(B_active, 1, D, device=device, dtype=dtype)
        if hidden_states is not None:
            evi_embeds, evi_mask = self._extract_evi_embedding(hidden_states, input_ids)
            active_list = []
            for b_idx in active_indices:
                b_idx = int(b_idx.item()) if torch.is_tensor(b_idx) else int(b_idx)
                valid = evi_mask[b_idx]
                if valid.any():
                    cur = evi_embeds[b_idx][valid]
                else:
                    cur = torch.zeros(1, D, device=device, dtype=dtype)
                active_list.append(cur)
            max_len = max((x.shape[0] for x in active_list))
            padded = torch.zeros(B_active, max_len, D, device=device, dtype=dtype)
            for i, x in enumerate(active_list):
                padded[i, :x.shape[0]] = x.to(dtype=dtype)
            return padded
        return torch.zeros(B_active, 1, D, device=device, dtype=dtype)

    def merge_evi_cache(self, evi_embed_list, evi_mask_list, *, B: int, D: int, device):
        if evi_embed_list is None or len(evi_embed_list) == 0:
            return (torch.zeros(B, 0, D, device=device), torch.zeros(B, 0, dtype=torch.bool, device=device))
        per_sample_embeds = [[] for _ in range(B)]
        for evi_embeds, evi_mask in zip(evi_embed_list, evi_mask_list):
            cur_B = min(B, evi_embeds.shape[0])
            for b in range(cur_B):
                valid_idx = evi_mask[b].nonzero(as_tuple=True)[0]
                if valid_idx.numel() == 0:
                    continue
                per_sample_embeds[b].append(evi_embeds[b, valid_idx, :])
        max_len = 0
        merged_per_sample = []
        for chunks in per_sample_embeds:
            if len(chunks) == 0:
                merged = torch.zeros(0, D, device=device)
            else:
                merged = torch.cat(chunks, dim=0)
            merged_per_sample.append(merged)
            max_len = max(max_len, merged.shape[0])
        if max_len == 0:
            return (torch.zeros(B, 0, D, device=device), torch.zeros(B, 0, dtype=torch.bool, device=device))
        final_dtype = evi_embed_list[0].dtype
        final_evi_embeds = torch.zeros(B, max_len, D, device=device, dtype=final_dtype)
        final_evi_mask = torch.zeros(B, max_len, dtype=torch.bool, device=device)
        for b, merged in enumerate(merged_per_sample):
            if merged.numel() == 0:
                continue
            cur_len = merged.shape[0]
            final_evi_embeds[b, :cur_len] = merged
            final_evi_mask[b, :cur_len] = True
        return (final_evi_embeds, final_evi_mask)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, past_key_values=past_key_values, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        if 'pixel_values' in kwargs:
            model_inputs['pixel_values'] = kwargs['pixel_values']
        if 'image_grid_thw' in kwargs:
            model_inputs['image_grid_thw'] = kwargs['image_grid_thw']
        if 'pixel_values_videos' in kwargs:
            model_inputs['pixel_values_videos'] = kwargs['pixel_values_videos']
        if 'video_grid_thw' in kwargs:
            model_inputs['video_grid_thw'] = kwargs['video_grid_thw']
        if 'rope_deltas' in kwargs:
            model_inputs['rope_deltas'] = kwargs['rope_deltas']
        return model_inputs

    @torch.no_grad()
    def generate_with_boxes(self, input_ids: torch.Tensor, pixel_values: torch.Tensor, attention_mask: Optional[torch.Tensor]=None, max_new_tokens: int=1024, run_detector: bool=True, **kwargs) -> Dict[str, Any]:
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        pixel_values = pixel_values.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        grid_thw = kwargs.pop('image_grid_thw', None)
        if grid_thw is not None:
            grid_thw = grid_thw.to(device)
        self._context_hs_cache = None
        self._collect_evi_token = True
        self._collect_det_outputs = True
        self._temp_det_results = []
        self._cached_evi_token = {'evi_embed': [], 'evi_mask': []}
        self._cached_det_token = {'det_embed': [], 'det_mask': [], 'grid_ids': []}
        self._has_unprocessed_tokens = False
        self._cached_rope_deltas = None
        self._visual_context_cache = None
        batch_size = input_ids.shape[0]
        self._cur_target_img_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
        gen_kwargs = dict(input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask, image_grid_thw=grid_thw, output_hidden_states=True, return_dict_in_generate=True, max_new_tokens=max_new_tokens)
        gen_kwargs.update(kwargs)
        if getattr(self, 'vis_start_id', None) is not None:
            gen_kwargs['stopping_criteria'] = StoppingCriteriaList([StopOnVisStart(self.vis_start_id)])
        try:
            stage1_outputs = super().generate(**gen_kwargs)
            stage1_seq = stage1_outputs.sequences
            need_stage2 = getattr(self, 'vis_start_id', None) is not None and stage1_seq.shape[1] > 0 and (stage1_seq[:, -1] == self.vis_start_id).any().item()
            if need_stage2:
                vis_ids = torch.tensor([self.vis_placeholder_ids + [self.vis_end_id]], device=device, dtype=stage1_seq.dtype).expand(stage1_seq.size(0), -1)
                new_input_ids = torch.cat([stage1_seq, vis_ids], dim=1)
                gen_kwargs_stage2 = gen_kwargs.copy()
                gen_kwargs_stage2['input_ids'] = new_input_ids
                gen_kwargs_stage2.pop('stopping_criteria', None)
                gen_kwargs_stage2['attention_mask'] = torch.ones(new_input_ids.shape, device=device, dtype=torch.long)
                already_generated = new_input_ids.shape[1] - input_ids.shape[1]
                gen_kwargs_stage2['max_new_tokens'] = max(10, max_new_tokens - already_generated)
                gen_outputs = super().generate(**gen_kwargs_stage2)
            else:
                gen_outputs = stage1_outputs
        finally:
            collected_results = self._temp_det_results
            self._collect_det_outputs = False
            self._collect_evi_token = False
            self._temp_det_results = []
            self._cached_rope_deltas = None
            self._visual_context_cache = None
            self._cached_evi_token = {'evi_embed': [], 'evi_mask': []}
            self._cached_det_token = {'det_embed': [], 'det_mask': [], 'grid_ids': []}
            self._has_unprocessed_tokens = False
            self._context_hs_cache = None
        batch_boxes = torch.zeros(batch_size, self.num_queries, 4, dtype=torch.float32, device=device)
        batch_logits = torch.zeros(batch_size, self.num_queries, 1, dtype=torch.float32, device=device)
        batch_presence = torch.zeros(batch_size, 1, dtype=torch.float32, device=device)
        batch_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for result in collected_results:
            step_data = result['det_outputs']
            step_mask = step_data['mask']
            active_indices = torch.where(step_mask)[0]
            if active_indices.numel() > 0:
                batch_boxes[active_indices] = step_data['pred_boxes'][active_indices].float()
                batch_logits[active_indices] = step_data['pred_logits'][active_indices].float()
                batch_mask[active_indices] = True
                if step_data.get('global_presence', None) is not None:
                    batch_presence[active_indices] = step_data['global_presence'][active_indices].float()
        return {'sequences': gen_outputs.sequences, 'scores': getattr(gen_outputs, 'scores', None), 'det_outputs': {'pred_boxes': batch_boxes, 'pred_logits': batch_logits, 'global_presence': batch_presence, 'mask': batch_mask}}
