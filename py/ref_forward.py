#!/usr/bin/env python
"""HF-transformers float64 reference forward for Gemma4 (text path).

Modes:
  --load full      : from_pretrained in f64 (tiny models; 31B would need 248 GB).
  --load streamed  : model skeleton on meta, HF's own modules executed with weights
                     materialized layer-by-layer in f64 (peak RAM ~ embed + 1 layer).

  --pure           : lift HF's three hard-coded f32 casts to f64 (RMSNorm internals,
                     RoPE tables/trig, eager softmax). Precision-only patch; formulas,
                     order of operations and everything else stay HF's own code.

  --dtype bf16|f16 : low-precision execution.
      without --pure: stock torch execution (from_pretrained in that dtype, eager
        attention) — the production behavior the oracle's quirk floor is measured
        against.
      with --pure: the rounding-instrumented reference — the model runs in f64 with
        explicit rounding to the storage dtype inserted at exactly the tensor
        materialization points of the stock low-precision run (and f32 rounding at
        stock's f32 materializations). This mirrors the C++ oracle's --dtype mode
        op for op and is the bitwise verification gate for it.
      --attn flash: skip the eager materialization of attention scores/probs
        (S and P), rounding only the attention output — fused-kernel semantics.

Dumps logits.bin (f64 [T,V]) + meta.json (+ hidden_XX.bin per decoder layer with
--dump-hidden) into --out DIR.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_ids, resolve_model, write_f64, write_meta  # noqa: E402

import transformers  # noqa: E402
from transformers import AutoConfig, Gemma4ForConditionalGeneration  # noqa: E402
from transformers.models.gemma4 import modeling_gemma4 as MG  # noqa: E402
from transformers.models.gemma4_unified import modeling_gemma4_unified as MGU  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402


def model_class(cfg):
    arch = getattr(cfg, "architectures", None)
    if arch:
        return getattr(transformers, arch[0])
    return Gemma4ForConditionalGeneration


# ---------------------------------------------------------------- pure-f64 patch

def pure_inv_freq(text_config, layer_type):
    """inv_freq recomputed in f64 — exact same formulas as
    Gemma4TextRotaryEmbedding.compute_default_rope_parameters /
    modeling_rope_utils._compute_proportional_rope_parameters."""
    rp = text_config.rope_parameters[layer_type]
    theta = float(rp["rope_theta"])
    if rp["rope_type"] == "default":
        dim = text_config.head_dim
        return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    if rp["rope_type"] == "proportional":
        dim = text_config.global_head_dim  # head_dim_key="global_head_dim" for full_attention
        prop = float(rp.get("partial_rotary_factor", 1.0))
        factor = float(rp.get("factor", 1.0))
        rope_angles = int(prop * dim // 2)
        inv = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float64) / dim))
        nope = dim // 2 - rope_angles
        if nope > 0:
            inv = torch.cat([inv, torch.zeros(nope, dtype=torch.float64)])
        return inv / factor
    raise ValueError(f"unsupported rope_type {rp['rope_type']}")


def apply_pure_f64_patches(text_config):
    # (1) RMSNorm without the .float()/.type_as() round-trip (L197-215)
    def rms_forward(self, hidden_states):
        mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps
        out = hidden_states * torch.pow(mean_squared, -0.5)
        if self.with_scale:
            out = out * self.weight
        return out

    MG.Gemma4RMSNorm.forward = rms_forward
    MGU.Gemma4UnifiedRMSNorm.forward = rms_forward

    # (4) MoE router without the forced-f32 softmax (L1352-1373)
    def router_pure(self, hidden_states):
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
        expert_scores = self.proj(hidden_states)
        router_probabilities = torch.nn.functional.softmax(expert_scores, dim=-1)
        top_k_weights, top_k_index = torch.topk(
            router_probabilities, k=self.config.top_k_experts, dim=-1
        )
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return router_probabilities, top_k_weights, top_k_index

    MG.Gemma4TextRouter.forward = router_pure

    # (2) rope in f64: f64 inv_freq (recomputed from formulas) + f64 trig (L1164-1180)
    f64_inv_freq = {lt: pure_inv_freq(text_config, lt) for lt in set(text_config.layer_types)}

    def rope_forward(self, x, position_ids, layer_type=None):
        inv_freq = f64_inv_freq[layer_type].to(x.device)
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")
        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].to(torch.float64)
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * attention_scaling
        sin = emb.sin() * attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    MG.Gemma4TextRotaryEmbedding.forward = rope_forward
    MGU.Gemma4UnifiedTextRotaryEmbedding.forward = rope_forward

    # (3) eager attention with dtype-preserving softmax (L827-858, softmax at L854)
    def eager_pure(module, query, key, value, attention_mask, dropout=0.0,
                   scaling=None, softcap=None, **kwargs):
        if scaling is None:
            scaling = module.head_dim ** -0.5
        key_states = MG.repeat_kv(key, module.num_key_value_groups)
        value_states = MG.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if softcap is not None:
            attn_weights = torch.tanh(attn_weights / softcap) * softcap
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    # (5) vision: pooler/standardize f32 lifts + f64 vision rope (L624-688, L707-783, L2076-2080)
    def pool_pure(self, hidden_states, pixel_position_ids, length):
        input_seq_len = hidden_states.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        if k * k * length != input_seq_len:
            raise ValueError("bad pooling ratio")
        clamped = pixel_position_ids.clamp(min=0)
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = torch.div(clamped, k, rounding_mode="floor")
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        weights = torch.nn.functional.one_hot(kernel_idxs.long(), length).to(hidden_states.dtype) / (k * k)
        output = weights.transpose(1, 2) @ hidden_states
        mask = torch.logical_not((weights == 0).all(dim=1))
        return output, mask

    def pooler_forward_pure(self, hidden_states, pixel_position_ids, padding_positions,
                            output_length=None):
        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
        if hidden_states.shape[1] != output_length:
            hidden_states, padding_positions = pool_pure(self, hidden_states,
                                                         pixel_position_ids, output_length)
        return hidden_states * self.root_hidden_size, padding_positions

    MG.Gemma4VisionPooler.forward = pooler_forward_pure

    def vision_model_forward_pure(self, pixel_values, pixel_position_ids, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast as _Out
        pooling_kernel_size = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (pooling_kernel_size * pooling_kernel_size)
        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)
        output = self.encoder(inputs_embeds=inputs_embeds, attention_mask=~padding_positions,
                              pixel_position_ids=pixel_position_ids, **kwargs)
        hidden_states, pooler_mask = self.pooler(
            hidden_states=output.last_hidden_state, pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions, output_length=output_length)
        hidden_states = hidden_states[pooler_mask]
        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias) * self.std_scale
        return _Out(last_hidden_state=hidden_states)

    MG.Gemma4VisionModel.forward = vision_model_forward_pure

    def vision_rope_pure(self, x, position_ids):
        dim = getattr(self.config, "head_dim", None) or \
            self.config.hidden_size // self.config.num_attention_heads
        spatial = dim // 2
        theta = float(self.config.rope_parameters["rope_theta"])
        inv = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float64) / spatial))
        inv = inv[None, :, None].expand(position_ids.shape[0], -1, 1)
        all_cos, all_sin = [], []
        for i in range(2):
            pos = position_ids[:, :, i][:, None, :].to(torch.float64)
            freqs = (inv @ pos).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            all_cos.append(emb.cos() * self.attention_scaling)
            all_sin.append(emb.sin() * self.attention_scaling)
        return (torch.cat(all_cos, dim=-1).to(x.dtype), torch.cat(all_sin, dim=-1).to(x.dtype))

    MG.Gemma4VisionRotaryEmbedding.forward = vision_rope_pure

    # (6) audio: dtype-preserving chunked attention + f64 rel-pos encoding
    def audio_attn_pure(self, hidden_states, position_embeddings, attention_mask=None):
        import torch.nn.functional as F
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, self.num_heads, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape)
        query_states = query_states * self.q_scale * F.softplus(self.per_dim_scale)
        key_states = key_states * self.k_scale
        query_states = self._convert_to_block(query_states)
        key_states = self._extract_block_context(key_states)
        value_states = self._extract_block_context(value_states)
        num_blocks = query_states.shape[1]
        relative_key_states = self.relative_k_proj(position_embeddings)
        relative_key_states = relative_key_states.view(-1, self.num_heads, self.head_dim)
        relative_key_states = relative_key_states.to(dtype=query_states.dtype)
        queries = query_states.permute(0, 3, 1, 2, 4)
        matrix_ac = queries @ key_states.permute(0, 3, 1, 4, 2)
        queries_flat = queries.reshape(batch_size, self.num_heads, -1, self.head_dim)
        matrix_bd = queries_flat @ relative_key_states.permute(1, 2, 0)
        matrix_bd = matrix_bd.reshape(batch_size, self.num_heads, num_blocks, self.config.attention_chunk_size, -1)
        matrix_bd = self._rel_shift(matrix_bd)
        attn_weights = matrix_ac + matrix_bd
        attn_weights = torch.tanh(attn_weights / self.softcap) * self.softcap
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(
                attention_mask.logical_not(), self.config.attention_invalid_logits_value)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = attn_weights @ value_states.permute(0, 3, 1, 2, 4)
        attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(
            batch_size, num_blocks * self.config.attention_chunk_size, -1)
        attn_output = attn_output[:, :seq_length].contiguous()
        attn_output = self.post(attn_output)
        return attn_output, attn_weights

    MG.Gemma4AudioAttention.forward = audio_attn_pure

    def audio_relpos_pure(self, hidden_states):
        import math as _m
        num_timescales = self.hidden_size // 2
        inc = _m.log(10000.0) / max(num_timescales - 1, 1)
        inv = torch.exp(torch.arange(num_timescales, dtype=torch.float64) * -inc)
        position_ids = torch.arange(self.context_size // 2, -1, -1, dtype=torch.float64)[..., None]
        scaled_time = position_ids * inv[None, :]
        pos_embed = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)
        return pos_embed.unsqueeze(0)[0].to(dtype=hidden_states.dtype)

    MG.Gemma4AudioRelPositionalEncoding.forward = audio_relpos_pure

    MG.eager_attention_forward = eager_pure
    MGU.eager_attention_forward = eager_pure
    try:
        if "eager" in ALL_ATTENTION_FUNCTIONS:
            try:
                ALL_ATTENTION_FUNCTIONS.register("eager", eager_pure)
            except Exception:
                ALL_ATTENTION_FUNCTIONS["eager"] = eager_pure
    except TypeError:
        pass
    resolved = ALL_ATTENTION_FUNCTIONS.get_interface("eager", MG.eager_attention_forward)
    assert resolved is eager_pure, "failed to route eager attention to the pure-f64 version"


# ------------------------------------------------- low-precision (bf16/f16) patch
#
# The model stays f64 (weights are exact bf16 values); every forward below inserts
# round-to-storage-dtype at the points where a stock bf16/f16 run materializes a
# tensor, with exact f64 arithmetic in between. torch's own f64->bf16/f16 casts
# round via f32 (verified in py/probe_bf16.py), matching src/rounding.hpp.

def make_rounder(rdt):
    def rnd(x):
        return x.to(rdt).to(torch.float64)
    return rnd


def rnd32(x):
    return x.to(torch.float32).to(torch.float64)


def f32val(c):
    """A python float holding f32(c) — scalar constants as torch's f32 opmath sees them."""
    return float(torch.tensor(c, dtype=torch.float32).item())


def lp_gelu_chain(x):
    """torch CPU gelu(approximate="tanh") evaluates the formula stepwise in f32
    (association verified in py/probe_bf16.py); tanh itself is taken correctly
    rounded. Input is storage-dtype-valued f64; output is the f32-valued result."""
    xf = x.to(torch.float32)
    i = torch.tensor(0.044715, dtype=torch.float32) * xf
    i = i * xf
    i = i * xf
    i = xf + i
    i = torch.tensor(1.4142135623730951 * 1.1283791670955126 * 0.5,
                     dtype=torch.float32) * i
    t = torch.tanh(i.to(torch.float64)).to(torch.float32)
    o = (torch.tensor(0.5, dtype=torch.float32) * xf) * (torch.tensor(1.0, dtype=torch.float32) + t)
    return o.to(torch.float64)


def lp_inv_freq_f32(text_config, layer_type):
    """The f32 inv_freq buffer values: f32 exponent division, power and reciprocal
    as single f32-rounded ops (the power's core in f64 — stock's f32 SLEEF pow is
    within 1 ulp, differing only at f32 boundary ties)."""
    rp = text_config.rope_parameters[layer_type]
    theta = float(rp["rope_theta"])
    if rp["rope_type"] == "default":
        dim = text_config.head_dim
        rope_angles = dim // 2
        factor = 1.0
    elif rp["rope_type"] == "proportional":
        dim = text_config.global_head_dim
        rope_angles = int(float(rp.get("partial_rotary_factor", 1.0)) * dim // 2)
        factor = float(rp.get("factor", 1.0))
    else:
        raise ValueError(f"unsupported rope_type {rp['rope_type']}")
    e = torch.arange(0, 2 * rope_angles, 2, dtype=torch.int64).to(torch.float32) / float(dim)
    pw = torch.pow(torch.tensor(theta, dtype=torch.float64), e.to(torch.float64)).to(torch.float32)
    inv = torch.tensor(1.0, dtype=torch.float32) / pw
    nope = dim // 2 - rope_angles
    if nope > 0:
        inv = torch.cat([inv, torch.zeros(nope, dtype=torch.float32)])
    if rp["rope_type"] == "proportional":
        inv = inv / torch.tensor(factor, dtype=torch.float32)
    return inv


def apply_lp_patches(text_config, rdt, attn_flash):
    rnd = make_rounder(rdt)
    F = torch.nn.functional

    # every nn.Linear output materializes at the storage dtype (exact accumulation)
    def linear_forward(self, x):
        return rnd(F.linear(x, self.weight, self.bias))

    torch.nn.Linear.forward = linear_forward

    # RMSNorm: f32 internals in stock, canonicalized to exact f64; one rounding at
    # .type_as(x). 1/sqrt (not rsqrt/pow) matches the oracle bit for bit.
    def rms_forward(self, hidden_states):
        ms = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps
        out = hidden_states * (1.0 / torch.sqrt(ms))
        if self.with_scale:
            out = out * self.weight
        return rnd(out)

    MG.Gemma4RMSNorm.forward = rms_forward
    MGU.Gemma4UnifiedRMSNorm.forward = rms_forward

    # rope: f32 inv_freq buffer, freqs = rnd32(pos * inv_freq) (the f32 matmul is one
    # exact-product rounding per element), exact-f64 trig, storage rounding at .to()
    lp_inv = {lt: lp_inv_freq_f32(text_config, lt) for lt in set(text_config.layer_types)}

    def rope_forward(self, x, position_ids, layer_type=None):
        inv = lp_inv[layer_type]
        inv_expanded = inv[None, :, None].expand(position_ids.shape[0], -1, 1)
        pos = position_ids[:, None, :].to(torch.float32)
        freqs = (inv_expanded @ pos).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1).to(torch.float64)
        return rnd(emb.cos()), rnd(emb.sin())

    MG.Gemma4TextRotaryEmbedding.forward = rope_forward
    MGU.Gemma4UnifiedTextRotaryEmbedding.forward = rope_forward

    # rope application: (x*cos), (rotate_half(x)*sin) and their sum are three
    # separate tensor ops, each materializing at the storage dtype
    def apply_rope_lp(x, cos, sin, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        return rnd(rnd(x * cos) + rnd(MG.rotate_half(x) * sin))

    MG.apply_rotary_pos_emb = apply_rope_lp
    MGU.apply_rotary_pos_emb = apply_rope_lp

    # eager attention: S and P materialize at storage dtype (unless flash), softmax
    # internals f64, one rounding for P @ V
    def eager_lp(module, query, key, value, attention_mask, dropout=0.0,
                 scaling=None, softcap=None, **kwargs):
        assert softcap is None, "gemma4 has no attention softcap"
        key_states = MG.repeat_kv(key, module.num_key_value_groups)
        value_states = MG.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if not attn_flash:
            attn_weights = rnd(attn_weights)
        if attention_mask is not None:
            # +0.0 for visible keys (exact); min-value for masked keys (absorbed:
            # exp underflows to exactly 0 in the f64 softmax either way)
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        if not attn_flash:
            attn_weights = rnd(attn_weights)
        attn_output = rnd(torch.matmul(attn_weights, value_states))
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    # MLP: gate/up/down round via Linear; activation is the f32 step chain; a*u is
    # one storage rounding
    def mlp_forward(self, x):
        g = self.gate_proj(x)
        u = self.up_proj(x)
        a = rnd(lp_gelu_chain(g))
        return self.down_proj(rnd(a * u))

    MG.Gemma4TextMLP.forward = mlp_forward
    MGU.Gemma4UnifiedTextMLP.forward = mlp_forward

    # scaled word embedding: gather is exact; * embed_scale (a storage-dtype buffer
    # value, set at load) rounds once
    def scaled_embed_forward(self, input_ids):
        return rnd(torch.nn.Embedding.forward(self, input_ids) * self.embed_scale)

    MG.Gemma4TextScaledWordEmbedding.forward = scaled_embed_forward
    MGU.Gemma4UnifiedTextScaledWordEmbedding.forward = scaled_embed_forward

    # router: probabilities/top-k weights are an f32 tensor in stock; ascending
    # fixed-order renormalization sum matches the oracle
    def router_lp(self, hidden_states):
        hidden_states = self.norm(hidden_states)
        hidden_states = rnd(hidden_states * self.scale)
        hidden_states = rnd(hidden_states * f32val(self.scalar_root_size))
        expert_scores = self.proj(hidden_states)
        router_probabilities = rnd32(torch.nn.functional.softmax(expert_scores, dim=-1))
        # exact ties are common on the storage-rounded grid; torch.topk breaks them
        # in introselect order (an ATen implementation detail). The oracle's contract
        # is ties -> lower expert index; use a stable selection here to match.
        top_k_index = torch.argsort(router_probabilities, dim=-1, descending=True,
                                    stable=True)[..., :self.config.top_k_experts]
        top_k_weights = router_probabilities.gather(-1, top_k_index)
        parts = top_k_weights.unbind(-1)
        s = parts[0]
        for pw in parts[1:]:
            s = s + pw
        top_k_weights = rnd32(top_k_weights / s.unsqueeze(-1))
        top_k_weights = rnd32(top_k_weights * self.per_expert_scale[top_k_index])
        return router_probabilities, top_k_weights, top_k_index

    MG.Gemma4TextRouter.forward = router_lp

    # experts: fused gate_up linear rounds once; activation chain; expert-output ×
    # f32 routing weight is an f32 tensor (dtype promotion), rounded to storage at
    # .to(), accumulated with one rounding per expert (index_add_)
    def experts_lp(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = rnd(F.linear(current_state, self.gate_up_proj[expert_idx])).chunk(2, dim=-1)
            act = rnd(lp_gelu_chain(gate))
            current = rnd(act * up)
            current = rnd(F.linear(current, self.down_proj[expert_idx]))
            current = rnd(rnd32(current * top_k_weights[token_idx, top_k_pos, None]))
            final_hidden_states.index_add_(0, token_idx, current)
            final_hidden_states = rnd(final_hidden_states)  # identity on untouched rows
        return final_hidden_states

    MG.Gemma4TextExperts.forward = experts_lp

    # decoder layer: residual adds, MoE combine, PLE block and layer_scalar all round
    def layer_forward(self, hidden_states, per_layer_input=None, shared_kv_states=None,
                      position_embeddings=None, attention_mask=None, position_ids=None,
                      past_key_values=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, shared_kv_states=shared_kv_states,
            position_ids=position_ids, past_key_values=past_key_values, **kwargs)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = rnd(residual + hidden_states)

        residual = hidden_states
        hs = self.pre_feedforward_layernorm(hidden_states)
        hs = self.mlp(hs)
        if getattr(self, "enable_moe_block", False):  # absent on unified layers
            hs1 = self.post_feedforward_layernorm_1(hs)
            flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(flat)
            hs2 = self.pre_feedforward_layernorm_2(flat)
            hs2 = self.experts(hs2, top_k_index, top_k_weights)
            hs2 = hs2.reshape(residual.shape)
            hs2 = self.post_feedforward_layernorm_2(hs2)
            hs = rnd(hs1 + hs2)
        hs = self.post_feedforward_layernorm(hs)
        hidden_states = rnd(residual + hs)

        if getattr(self, "hidden_size_per_layer_input", 0):  # absent on unified layers
            residual = hidden_states
            x = self.per_layer_input_gate(hidden_states)
            x = rnd(lp_gelu_chain(x))
            x = rnd(x * per_layer_input)
            x = self.per_layer_projection(x)
            x = self.post_per_layer_input_norm(x)
            hidden_states = rnd(residual + x)

        hidden_states = rnd(hidden_states * self.layer_scalar)
        return hidden_states

    MG.Gemma4TextDecoderLayer.forward = layer_forward
    MGU.Gemma4UnifiedTextDecoderLayer.forward = layer_forward

    # PLE projection: Linear rounds; python-float scalars are f32 in opmath;
    # (a + b) * s is two ops
    def project_ple(self, inputs_embeds, per_layer_inputs=None):
        proj = self.per_layer_model_projection(inputs_embeds)
        proj = rnd(proj * f32val(self.per_layer_model_projection_scale))
        proj = proj.reshape(*inputs_embeds.shape[:-1], self.config.num_hidden_layers,
                            self.hidden_size_per_layer_input)
        proj = self.per_layer_projection_norm(proj)
        if per_layer_inputs is None:
            return proj
        return rnd(rnd(proj + per_layer_inputs) * f32val(self.per_layer_input_scale))

    MG.Gemma4TextModel.project_per_layer_inputs = project_ple

    # ---- vision (tower + unified embedder) ----

    # nn.LayerNorm: f32 internals in stock canonicalized to f64, one output rounding.
    # (x-mean)*rstd*w + b association matches the oracle's layernorm_rows.
    def ln_lp(self, x):
        m = x.mean(-1, keepdim=True)
        d = x - m
        v = d.pow(2).mean(-1, keepdim=True)
        out = d * (1.0 / torch.sqrt(v + self.eps))
        if self.weight is not None:
            out = out * self.weight
        if self.bias is not None:
            out = out + self.bias
        return rnd(out)

    torch.nn.LayerNorm.forward = ln_lp

    # patch embedder: 2*(pv-0.5) on the processor's f32, cast to storage (L616-618);
    # pos = x_emb + y_emb materializes, padding zeroed; hidden + pos materializes
    def patch_embed_lp(self, pixel_values, pixel_position_ids, padding_positions):
        pv = pixel_values.to(torch.float32)
        pv = pv - torch.tensor(0.5, dtype=torch.float32)
        pv = torch.tensor(2.0, dtype=torch.float32) * pv
        pv = rnd(pv.to(torch.float64))
        hidden = self.input_proj(pv)
        clamped = pixel_position_ids.clamp(min=0)
        x_emb = F.embedding(clamped[..., 0], self.position_embedding_table[0])
        y_emb = F.embedding(clamped[..., 1], self.position_embedding_table[1])
        pos = rnd(x_emb + y_emb)
        pos = torch.where(padding_positions.unsqueeze(-1), 0.0, pos)
        return rnd(hidden + pos)

    MG.Gemma4VisionPatchEmbedder.forward = patch_embed_lp

    # vision 2D rope: f32 buffer chain per axis, exact trig, storage rounding at .to()
    def vision_rope_lp(self, x, position_ids):
        dim = getattr(self.config, "head_dim", None) or \
            self.config.hidden_size // self.config.num_attention_heads
        spatial = dim // 2
        theta = float(self.config.rope_parameters["rope_theta"])
        e = torch.arange(0, spatial, 2, dtype=torch.int64).to(torch.float32) / float(spatial)
        pw = torch.pow(torch.tensor(theta, dtype=torch.float64), e.to(torch.float64)).to(torch.float32)
        inv = (torch.tensor(1.0, dtype=torch.float32) / pw)[None, :, None]
        inv = inv.expand(position_ids.shape[0], -1, 1)
        all_cos, all_sin = [], []
        for i in range(2):
            pos = position_ids[:, :, i][:, None, :].to(torch.float32)
            freqs = (inv @ pos).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1).to(torch.float64)
            all_cos.append(rnd(emb.cos()))
            all_sin.append(rnd(emb.sin()))
        return torch.cat(all_cos, dim=-1), torch.cat(all_sin, dim=-1)

    MG.Gemma4VisionRotaryEmbedding.forward = vision_rope_lp

    def vision_mlp_lp(self, x):
        g = self.gate_proj(x)
        u = self.up_proj(x)
        a = rnd(lp_gelu_chain(g))
        return self.down_proj(rnd(a * u))

    MG.Gemma4VisionMLP.forward = vision_mlp_lp

    def vision_layer_lp(self, hidden_states, position_embeddings=None, attention_mask=None,
                        position_ids=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, position_ids=position_ids, **kwargs)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = rnd(residual + hidden_states)
        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return rnd(residual + hidden_states)

    MG.Gemma4VisionEncoderLayer.forward = vision_layer_lp

    # pooler + standardize: the f32 region (weights f32(1/k^2), f32 matmul output,
    # `.to(hidden.dtype)` at L662, .float()*root at L687, standardize at L2079,
    # final storage cast at L2080)
    def pool_lp(self, hidden_states, pixel_position_ids, length):
        input_seq_len = hidden_states.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        if k * k * length != input_seq_len:
            raise ValueError("bad pooling ratio")
        clamped = pixel_position_ids.clamp(min=0)
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = torch.div(clamped, k, rounding_mode="floor")
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        w = torch.nn.functional.one_hot(kernel_idxs.long(), length).to(torch.float64)
        w = w * f32val(1.0 / (k * k))
        output = rnd(rnd32(w.transpose(1, 2) @ hidden_states))
        mask = torch.logical_not((w == 0).all(dim=1))
        return output, mask

    def pooler_lp(self, hidden_states, pixel_position_ids, padding_positions,
                  output_length=None):
        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
        if hidden_states.shape[1] != output_length:
            hidden_states, padding_positions = pool_lp(self, hidden_states,
                                                       pixel_position_ids, output_length)
        return rnd32(hidden_states * f32val(self.root_hidden_size)), padding_positions

    MG.Gemma4VisionPooler.forward = pooler_lp

    def vision_model_lp(self, pixel_values, pixel_position_ids, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast as _Out
        pooling_kernel_size = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (pooling_kernel_size * pooling_kernel_size)
        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)
        output = self.encoder(inputs_embeds=inputs_embeds, attention_mask=~padding_positions,
                              pixel_position_ids=pixel_position_ids, **kwargs)
        hidden_states, pooler_mask = self.pooler(
            hidden_states=output.last_hidden_state, pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions, output_length=output_length)
        hidden_states = hidden_states[pooler_mask]
        if self.config.standardize:
            hidden_states = rnd32(hidden_states - self.std_bias)
            hidden_states = rnd32(hidden_states * self.std_scale)
        return _Out(last_hidden_state=rnd(hidden_states))

    MG.Gemma4VisionModel.forward = vision_model_lp

    # unified (12B) encoder-free embedder: pixels cast to storage first (L826-827);
    # LayerNorms round via ln_lp; Dense+bias rounds once via Linear; the factorized
    # posemb sum and hidden+pos each materialize
    def unified_vis_embed_lp(self, pixel_values, image_position_ids):
        pv = rnd(pixel_values.to(torch.float64))
        hidden_states = self.patch_ln1(pv)
        hidden_states = self.patch_dense(hidden_states)
        hidden_states = self.patch_ln2(hidden_states)
        clamped = image_position_ids.clamp(min=0).long()
        valid = (image_position_ids != -1).to(hidden_states.dtype).unsqueeze(-1)
        axes = torch.arange(2, device=image_position_ids.device)
        pos_embs = rnd((self.pos_embedding[clamped, axes] * valid).sum(-2))
        hidden_states = rnd(hidden_states + pos_embs)
        hidden_states = self.pos_norm(hidden_states)
        return self.multimodal_embedder(hidden_states)

    try:
        MGU.Gemma4UnifiedVisionEmbedder.forward = unified_vis_embed_lp
    except AttributeError:
        pass

    # ---- audio (conformer + unified embedder) ----

    def audio_silu(x):
        return rnd(x * (1.0 / (1.0 + torch.exp(-x))))

    # SSCP conv layer: input casts to storage dtype before the conv (L376); the conv
    # is one materialization (exact accumulation); LayerNorm rounds via ln_lp
    def sscp_layer_lp(self, hidden_states, mask=None):
        if mask is not None:
            mask = mask.to(device=hidden_states.device)
            hidden_states = hidden_states * mask[:, None, :, None]
        hidden_states = rnd(self.conv(rnd(hidden_states.to(torch.float64))))
        hidden_states = self.act(
            self.norm(hidden_states.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous())
        if mask is not None:
            mask = mask[:, ::2]
        return hidden_states, mask

    MG.Gemma4AudioSubSampleConvProjectionLayer.forward = sscp_layer_lp

    # rel-pos encoding: inv_timescales instantiated at storage dtype with f32-computed
    # values (measured chain, py/probe_bf16.py part D); scaled_time and sin/cos each
    # materialize at storage dtype
    def audio_relpos_lp(self, hidden_states):
        num = self.hidden_size // 2
        inc = math.log(10000.0) / max(num - 1, 1)
        arg = (torch.arange(num, dtype=torch.int64).to(torch.float32)
               * torch.tensor(-inc, dtype=torch.float32))
        # exact-f64 exp rounded to f32 (stock's f32 SLEEF exp is within 1 ulp of it),
        # then the storage-dtype cast — mirrors src/audio.hpp
        inv = rnd(rnd32(arg.to(torch.float64).exp()))
        position_ids = torch.arange(self.context_size // 2, -1, -1, dtype=torch.float64)
        st = rnd(position_ids[..., None] * inv[None, :])
        pos_embed = torch.cat([rnd(torch.sin(st)), rnd(torch.cos(st))], dim=-1)
        return pos_embed.unsqueeze(0)[0]

    MG.Gemma4AudioRelPositionalEncoding.forward = audio_relpos_lp

    # chunked attention: q/k/v/relk round via Linear; the f32 region (L314-352)
    # rounds each op to f32; the output casts to storage before `post`
    def audio_attn_lp(self, hidden_states, position_embeddings, attention_mask=None):
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, self.num_heads, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape)
        sp = rnd(F.softplus(self.per_dim_scale.to(torch.float64)))
        query_states = rnd32(rnd32(query_states * f32val(self.q_scale)) * sp)
        key_states = rnd32(key_states * f32val(self.k_scale))
        query_states = self._convert_to_block(query_states)
        key_states = self._extract_block_context(key_states)
        value_states = self._extract_block_context(value_states)
        num_blocks = query_states.shape[1]
        relative_key_states = self.relative_k_proj(position_embeddings)
        relative_key_states = relative_key_states.view(-1, self.num_heads, self.head_dim)
        queries = query_states.permute(0, 3, 1, 2, 4)
        matrix_ac = rnd32(queries @ key_states.permute(0, 3, 1, 4, 2))
        queries_flat = queries.reshape(batch_size, self.num_heads, -1, self.head_dim)
        matrix_bd = rnd32(queries_flat @ relative_key_states.permute(1, 2, 0))
        matrix_bd = matrix_bd.reshape(batch_size, self.num_heads, num_blocks,
                                      self.config.attention_chunk_size, -1)
        matrix_bd = self._rel_shift(matrix_bd)
        attn_weights = rnd32(matrix_ac + matrix_bd)
        cap = float(self.softcap)  # storage-dtype buffer value (50, exact)
        attn_weights = rnd32(attn_weights / cap)
        attn_weights = rnd32(torch.tanh(attn_weights))
        attn_weights = rnd32(attn_weights * cap)
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(
                attention_mask.logical_not(),
                f32val(self.config.attention_invalid_logits_value))
        attn_weights = rnd32(F.softmax(attn_weights, dim=-1))
        attn_output = rnd32(attn_weights @ value_states.permute(0, 3, 1, 2, 4))
        attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(
            batch_size, num_blocks * self.config.attention_chunk_size, -1)
        attn_output = attn_output[:, :seq_length].contiguous()
        attn_output = self.post(rnd(attn_output))
        return attn_output, attn_weights

    MG.Gemma4AudioAttention.forward = audio_attn_lp

    # feed-forward: clamps materialize (rnd of the f32-exact bound when clamped);
    # `hidden *= 0.5` and `+= residual` are two materializations
    def audio_ffw_lp(self, hidden_states):
        gradient_clipping = min(self.gradient_clipping, torch.finfo(torch.float32).max)
        residual = hidden_states
        hidden_states = rnd(torch.clamp(hidden_states, -gradient_clipping, gradient_clipping))
        hidden_states = self.pre_layer_norm(hidden_states)
        hidden_states = self.ffw_layer_1(hidden_states)
        hidden_states = audio_silu(hidden_states)
        hidden_states = self.ffw_layer_2(hidden_states)
        hidden_states = rnd(torch.clamp(hidden_states, -gradient_clipping, gradient_clipping))
        hidden_states = self.post_layer_norm(hidden_states)
        hidden_states = rnd(hidden_states * self.post_layer_scale)
        return rnd(hidden_states + residual)

    MG.Gemma4AudioFeedForward.forward = audio_ffw_lp

    # light conv: GLU is one materialization; the depthwise conv one (exact acc)
    def audio_lconv_lp(self, hidden_states):
        residual = hidden_states
        hidden_states = self.pre_layer_norm(hidden_states)
        hidden_states = self.linear_start(hidden_states)
        a_half, b_half = hidden_states.chunk(2, dim=-1)
        hidden_states = rnd(a_half * torch.sigmoid(b_half))
        hidden_states = rnd(self.depthwise_conv1d(hidden_states.transpose(1, 2)).transpose(1, 2))
        gradient_clipping = min(self.gradient_clipping, torch.finfo(torch.float32).max)
        hidden_states = rnd(torch.clamp(hidden_states, -gradient_clipping, gradient_clipping))
        hidden_states = self.conv_norm(hidden_states)
        hidden_states = audio_silu(hidden_states)
        hidden_states = self.linear_end(hidden_states)
        return rnd(hidden_states + residual)

    MG.Gemma4AudioLightConv1d.forward = audio_lconv_lp

    def audio_layer_lp(self, hidden_states, attention_mask, position_embeddings, **kwargs):
        gradient_clipping = min(self.gradient_clipping, torch.finfo(torch.float32).max)
        hidden_states = self.feed_forward1(hidden_states)
        residual = hidden_states
        hidden_states = rnd(torch.clamp(hidden_states, -gradient_clipping, gradient_clipping))
        hidden_states = self.norm_pre_attn(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask)
        hidden_states = rnd(torch.clamp(hidden_states, -gradient_clipping, gradient_clipping))
        hidden_states = self.norm_post_attn(hidden_states)
        hidden_states = rnd(hidden_states + residual)
        hidden_states = self.lconv1d(hidden_states)
        hidden_states = self.feed_forward2(hidden_states)
        hidden_states = rnd(torch.clamp(hidden_states, -gradient_clipping, gradient_clipping))
        hidden_states = self.norm_out(hidden_states)
        return hidden_states

    MG.Gemma4AudioLayer.forward = audio_layer_lp

    # unified multimodal embedder: the input cast at L873-874 rounds to storage
    # (identity when the input is already storage-valued, e.g. the vision path)
    def unified_mm_embed_lp(self, inputs_embeds):
        inputs_embeds = rnd(inputs_embeds.to(torch.float64))
        embs_normed = self.embedding_pre_projection_norm(inputs_embeds)
        return self.embedding_projection(embs_normed)

    try:
        MGU.Gemma4UnifiedMultimodalEmbedder.forward = unified_mm_embed_lp
    except AttributeError:
        pass

    # MTP masked embedder: gathered dot products materialize at storage dtype; the
    # torch.full fill value min-1.0 rounds through the dtype cast
    try:
        from transformers.models.gemma4_assistant import modeling_gemma4_assistant as MA

        def masked_embed_lp(self, hidden_states, lm_head_weight):
            batch, seq_len = hidden_states.shape[:2]
            centroid_logits = self.centroids(hidden_states)
            # stable ties -> lower centroid index (see router note)
            top_k_indices = torch.argsort(centroid_logits, dim=-1, descending=True,
                                          stable=True)[..., :self.centroid_intermediate_top_k]
            token_ordering = self.token_ordering.long()
            canonical = token_ordering.view(self.num_centroids, self.vocab_size_per_centroid)
            selected_canonical = canonical[top_k_indices]
            selected_flat = selected_canonical.reshape(-1)
            selected_embeddings = lm_head_weight[selected_flat].view(
                batch, seq_len, self.centroid_intermediate_top_k * self.vocab_size_per_centroid,
                hidden_states.shape[-1])
            selected_logits = rnd(
                (hidden_states.unsqueeze(-2) @ selected_embeddings.transpose(-1, -2)).squeeze(-2))
            mask_value = rnd(torch.tensor(selected_logits.min().item() - 1.0,
                                          dtype=torch.float64)).item()
            output = torch.full((batch, seq_len, self.vocab_size), fill_value=mask_value,
                                dtype=hidden_states.dtype, device=hidden_states.device)
            scatter_idx = selected_canonical.view(batch, seq_len, -1)
            return output.scatter_(dim=-1, index=scatter_idx, src=selected_logits)

        MA.Gemma4AssistantMaskedEmbedder.forward = masked_embed_lp
    except ImportError:
        pass

    MG.eager_attention_forward = eager_lp
    MGU.eager_attention_forward = eager_lp
    try:
        if "eager" in ALL_ATTENTION_FUNCTIONS:
            try:
                ALL_ATTENTION_FUNCTIONS.register("eager", eager_lp)
            except Exception:
                ALL_ATTENTION_FUNCTIONS["eager"] = eager_lp
    except TypeError:
        pass
    resolved = ALL_ATTENTION_FUNCTIONS.get_interface("eager", MG.eager_attention_forward)
    assert resolved is eager_lp, "failed to route eager attention to the lp version"


def apply_lp_weight_fixups(model, rdt):
    """Round parameters/persistent buffers to the storage dtype (identity for
    bf16-stored checkpoints in bf16 mode; the from_pretrained cast otherwise) and
    set the computed buffers to their storage-dtype values."""
    rnd = make_rounder(rdt)
    with torch.no_grad():
        for prm in model.parameters():
            if prm.is_floating_point() and not prm.is_meta:
                prm.data = rnd(prm.data)
        for name, buf in model.named_buffers():
            if not buf.is_floating_point() or buf.is_meta or "inv_freq" in name:
                continue
            buf.data = rnd(buf.data)
    for mod in model.modules():
        if isinstance(mod, (MG.Gemma4TextScaledWordEmbedding,
                            MGU.Gemma4UnifiedTextScaledWordEmbedding)):
            mod.embed_scale = rnd(torch.tensor(mod.scalar_embed_scale, dtype=torch.float64))


# ---------------------------------------------------------------- streamed loader

class StreamedWeights:
    def __init__(self, snap):
        from safetensors import safe_open

        index_path = os.path.join(snap, "model.safetensors.index.json")
        self.handles = {}
        self.where = {}
        if os.path.exists(index_path):
            wm = json.load(open(index_path))["weight_map"]
            for name, fname in wm.items():
                self.where[name] = fname
            files = sorted(set(wm.values()))
        else:
            files = ["model.safetensors"]
        for fname in files:
            self.handles[fname] = safe_open(os.path.join(snap, fname), framework="pt", device="cpu")
            if not self.where:
                for name in self.handles[fname].keys():
                    self.where[name] = fname
        if not os.path.exists(index_path):
            # single-file: build the map now
            for fname, h in self.handles.items():
                for name in h.keys():
                    self.where[name] = fname

    def has(self, name):
        return name in self.where

    def get(self, name):
        return self.handles[self.where[name]].get_tensor(name)


def materialize(module, prefix, weights, dtype=torch.float64, round_dtype=None):
    """round_dtype: low-precision storage dtype — checkpoint tensors are rounded to
    it (the from_pretrained cast) before being held in f64. Necessary here because
    streamed layers materialize at forward time, after any whole-model fixup pass."""
    module.to_empty(device="cpu")
    sd = {}

    def conv(t):
        t = t.to(dtype)
        if round_dtype is not None and t.is_floating_point():
            t = t.to(round_dtype).to(dtype)
        return t

    for name, _ in module.named_parameters():
        full = prefix + name
        assert weights.has(full), f"checkpoint missing parameter {full}"
        sd[name] = conv(weights.get(full))
    for name, _ in module.named_buffers():
        full = prefix + name
        if weights.has(full):
            sd[name] = conv(weights.get(full))
    missing, unexpected = module.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys {unexpected}"
    param_names = {n for n, _ in module.named_parameters()}
    for m in missing:
        assert m not in param_names, f"parameter {m} not materialized"


def build_streamed(snap, cfg, dump_hidden, round_dtype=None):
    weights = StreamedWeights(snap)

    torch.set_default_dtype(torch.float64)
    with torch.device("meta"):
        model = model_class(cfg)(cfg)
    # config.json may carry dtype=bfloat16, which from_config honors even on meta;
    # force the whole skeleton to f64 so to_empty + load keep full precision
    model = model.to(torch.float64)
    model.eval()

    lm = model.model.language_model

    # non-persistent buffers were created on meta: rebuild on cpu.
    # rotary_emb: fresh module gives exactly the init-time (f32) inv_freq buffers.
    lm.rotary_emb = lm.rotary_emb.__class__(cfg.text_config)
    # embed_scale: recreated in f64, matching what from_pretrained(dtype=f64) produces.
    scale = torch.tensor(cfg.text_config.hidden_size ** 0.5, dtype=torch.float64)

    materialize(lm.embed_tokens, "model.language_model.embed_tokens.", weights,
                round_dtype=round_dtype)
    lm.embed_tokens.embed_scale = scale
    materialize(lm.norm, "model.language_model.norm.", weights, round_dtype=round_dtype)
    for name in ("embed_tokens_per_layer", "per_layer_model_projection",
                 "per_layer_projection_norm"):
        mod = getattr(lm, name, None)
        if mod is not None:
            materialize(mod, f"model.language_model.{name}.", weights, round_dtype=round_dtype)
            if hasattr(mod, "embed_scale"):  # non-persistent buffer, meta after init
                mod.embed_scale = torch.tensor(
                    cfg.get_text_config().hidden_size_per_layer_input ** 0.5,
                    dtype=torch.float64)
    for name in ("audio_tower", "embed_audio"):
        mod = getattr(model.model, name, None)
        if mod is not None:
            materialize(mod, f"model.{name}.", weights, round_dtype=round_dtype)
            if name == "audio_tower":
                # non-persistent buffers are garbage after to_empty: rebuild the
                # rel-pos encoding (f32 inv_timescales, as at init) and each
                # attention's softcap scalar
                mod.rel_pos_enc = mod.rel_pos_enc.__class__(mod.config)
                for lyr in mod.layers:
                    lyr.self_attn.softcap = torch.tensor(
                        lyr.self_attn.attention_logits_soft_cap, dtype=torch.float64)
    for name in ("vision_tower", "embed_vision"):
        mod = getattr(model.model, name, None)
        if mod is None:
            continue
        if cfg.model_type == "gemma4_unified" and name == "embed_vision":
            # checkpoint names differ (conversion_mapping.py: gemma4_unified renames)
            mod.to_empty(device="cpu")
            sd = {}
            for pname, _ in mod.named_parameters():
                if pname.startswith("multimodal_embedder."):
                    full = "model.embed_vision." + pname.replace("multimodal_embedder.", "")
                else:
                    full = "model.vision_embedder." + pname
                assert weights.has(full), f"checkpoint missing {full}"
                t = weights.get(full).to(torch.float64)
                if round_dtype is not None and t.is_floating_point():
                    t = t.to(round_dtype).to(torch.float64)
                sd[pname] = t
            missing, unexpected = mod.load_state_dict(sd, strict=False)
            assert not unexpected
        else:
            materialize(mod, f"model.{name}.", weights, round_dtype=round_dtype)
    model.lm_head.weight = lm.embed_tokens.weight  # re-tie after materialization

    for i, layer in enumerate(lm.layers):
        prefix = f"model.language_model.layers.{i}."

        def pre_hook(module, args, kwargs, prefix=prefix):
            materialize(module, prefix, weights, round_dtype=round_dtype)
            return None

        def post_hook(module, args, kwargs, output, i=i):
            module.to("meta")
            return None

        layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
        layer.register_forward_hook(post_hook, with_kwargs=True)

    return model


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="snapshot dir or repo id (local HF cache)")
    p.add_argument("--ids", required=True, help="comma/space separated token ids, or a file")
    p.add_argument("--out", required=True)
    p.add_argument("--load", choices=["full", "streamed"], default="full")
    p.add_argument("--pure", action="store_true", help="lift HF's f32 casts to f64")
    p.add_argument("--dtype", choices=["f64", "bf16", "f16"], default="f64",
                   help="storage dtype; with --pure = rounding-instrumented f64 reference, "
                        "without = stock torch execution in that dtype")
    p.add_argument("--attn", choices=["eager", "flash"], default="eager",
                   help="dtype!=f64 + --pure: materialize S/P (eager) or not (flash)")
    p.add_argument("--dump-hidden", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--mtp-assistant", default=None,
                   help="assistant repo/dir; runs the MTP draft loop after prefill")
    p.add_argument("--mm-inputs", default=None,
                   help="dir from prepare_image.py; enables the vision path")
    p.add_argument("--audio-inputs", default=None,
                   help="dir with input_features.bin + meta.json; enables audio")
    p.add_argument("--draft", type=int, default=8)
    a = p.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)

    snap = resolve_model(a.model)
    ids = parse_ids(a.ids)
    os.makedirs(a.out, exist_ok=True)

    cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    tc = cfg.get_text_config()
    # refuse configs using features outside the verified oracle contract
    assert tc.use_bidirectional_attention != "all", "non-causal text attention not supported"
    cfg._attn_implementation = "eager"
    tc._attn_implementation = "eager"
    # force the reference eager experts path (grouped_mm backends reject f64)
    cfg._experts_implementation = "eager"
    tc._experts_implementation = "eager"

    lp = a.dtype != "f64"
    rdt = {"bf16": torch.bfloat16, "f16": torch.float16}.get(a.dtype)
    rnd = make_rounder(rdt) if lp else None
    if lp and a.pure:
        apply_lp_patches(tc, rdt, a.attn == "flash")
    elif a.pure:
        apply_pure_f64_patches(tc)

    if lp and not a.pure:
        # stock execution in the storage dtype — the quirk-floor reference
        assert a.load == "full", "stock low-precision runs load the checkpoint directly"
        model = model_class(cfg).from_pretrained(
            snap, dtype=rdt, attn_implementation="eager",
            experts_implementation="eager", local_files_only=True
        )
        model.eval()
    elif a.load == "full":
        model = model_class(cfg).from_pretrained(
            snap, dtype=torch.float64, attn_implementation="eager",
            experts_implementation="eager", local_files_only=True
        )
        model.eval()
    else:
        model = build_streamed(snap, cfg, a.dump_hidden,
                               round_dtype=rdt if (lp and a.pure) else None)

    softcap = None
    if lp and a.pure:
        apply_lp_weight_fixups(model, rdt)
        # lift the softcap out of the HF forward; the three ops (/cap, tanh, *cap)
        # are applied below with per-op storage rounding
        mtc = model.config.get_text_config()
        softcap = mtc.final_logit_softcapping
        mtc.final_logit_softcapping = None

    # HF quirk: Gemma4AudioModel does masked_fill(mask.logical_not(), -1e9), which
    # expects a BOOLEAN mask; with attn_implementation="eager" the mask creator
    # returns a float 0/-inf mask and the semantics invert. Pin the audio tower to
    # sdpa-style (boolean) mask creation — its custom attention forward is unchanged.
    at = getattr(model.model, "audio_tower", None)
    if at is not None:
        at.config._attn_implementation = "sdpa"

    lm = model.model.language_model
    es = lm.embed_tokens.embed_scale
    print(f"embed_scale dtype={es.dtype} value={float(es):.17g} "
          f"(exact f64 sqrt={math.sqrt(tc.hidden_size):.17g})", flush=True)
    assert lm.layers[0].self_attn.config._attn_implementation == "eager"
    if lp and not a.pure:
        assert es.dtype == rdt
        for _, prm in lm.named_parameters():
            assert prm.dtype == rdt or prm.is_meta, prm.dtype
    else:
        assert es.dtype == torch.float64
        for _, prm in lm.named_parameters():
            assert prm.dtype == torch.float64 or prm.is_meta, prm.dtype

    input_ids = torch.tensor([ids], dtype=torch.long)
    mtp = a.mtp_assistant is not None
    mm_kwargs = {}
    if a.mm_inputs:
        mmeta = json.load(open(os.path.join(a.mm_inputs, "meta.json")))
        assert mmeta["ids"] == ids, "mm-inputs dir was prepared for different ids"
        n_img = len(mmeta["images"])
        P = mmeta["images"][0]["n_patches"]
        pd = mmeta["images"][0]["patch_dim"]
        pv = np.fromfile(os.path.join(a.mm_inputs, "pixel_values.bin"), dtype=np.float32)
        pp = np.fromfile(os.path.join(a.mm_inputs, "image_position_ids.bin"), dtype=np.int64)
        pv_t = torch.tensor(pv.reshape(n_img, P, pd))
        mm_kwargs = dict(
            # low-precision runs keep the processor's f32 (stock casts internally)
            pixel_values=pv_t if lp else pv_t.to(torch.float64),
            image_position_ids=torch.tensor(pp.reshape(n_img, P, 2)),
            mm_token_type_ids=torch.tensor([mmeta["mm_token_type_ids"]], dtype=torch.long),
        )
    if a.audio_inputs:
        ameta = json.load(open(os.path.join(a.audio_inputs, "meta.json")))
        assert ameta["ids"] == ids, "audio-inputs dir was prepared for different ids"
        cl = ameta["audios"][0]
        af = np.fromfile(os.path.join(a.audio_inputs, "input_features.bin"), dtype=np.float32)
        af = af.reshape(len(ameta["audios"]), cl["frames"], cl["dim"])
        amask = torch.zeros(len(ameta["audios"]), cl["frames"], dtype=torch.bool)
        for i, c2 in enumerate(ameta["audios"]):
            amask[i, :c2["valid_frames"]] = True
        af_t = torch.tensor(af)
        mm_kwargs["input_features"] = af_t if lp else af_t.to(torch.float64)
        mm_kwargs["input_features_mask"] = amask
        if "mm_token_type_ids" not in mm_kwargs:
            mm_kwargs["mm_token_type_ids"] = torch.tensor([ameta["mm_token_type_ids"]],
                                                          dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False,
                    output_hidden_states=a.dump_hidden or mtp,
                    return_shared_kv_states=mtp, **mm_kwargs)

    logits_t = out.logits
    if softcap is not None:  # instrumented: three ops, each materializing
        logits_t = rnd(rnd(torch.tanh(rnd(logits_t / softcap))) * softcap)
    logits = logits_t[0].to(torch.float64).numpy()
    shape = write_f64(os.path.join(a.out, "logits.bin"), logits)
    print(f"logits shape {shape}", flush=True)

    n_hidden = 0
    if a.dump_hidden:
        hs = out.hidden_states
        n_hidden = len(hs)
        print(f"captured {n_hidden} hidden-state tensors, each {list(hs[0].shape)}", flush=True)
        for i, h in enumerate(hs):
            write_f64(os.path.join(a.out, f"hidden_{i:02d}.bin"), h[0].to(torch.float64).numpy())

    if mtp:
        # mirror MTPCandidateGenerator.get_candidates (candidate_generator.py ~L1378-1420)
        asnap = resolve_model(a.mtp_assistant)
        acfg = AutoConfig.from_pretrained(asnap, local_files_only=True)
        acfg._attn_implementation = "eager"
        adtype = rdt if (lp and not a.pure) else torch.float64
        amodel = model_class(acfg).from_pretrained(
            asnap, dtype=adtype, attn_implementation="eager", local_files_only=True)
        amodel.eval()
        if lp and a.pure:
            apply_lp_weight_fixups(amodel, rdt)
        skv = out.shared_kv_states
        T_ = len(ids)
        skv = {k: (v[0][:, :, :T_, :], v[1][:, :, :T_, :]) for k, v in skv.items()}
        last_hidden = out.hidden_states[-1][:, -1:, :]
        emb_module = model.get_input_embeddings()
        tok = input_ids[:, -1:]
        pos = torch.tensor([[T_ - 1]], dtype=torch.long)
        dl, dt = [], []
        with torch.inference_mode():
            for _ in range(a.draft):
                e = emb_module(tok)
                ie = torch.cat([e, last_hidden], dim=-1)
                aout = amodel(inputs_embeds=ie, attention_mask=None, position_ids=pos,
                              shared_kv_states=skv, use_cache=False)
                tok = aout.logits.argmax(dim=-1)
                last_hidden = aout.last_hidden_state
                dl.append(aout.logits)
                dt.append(int(tok[0, 0]))
        draft_logits = torch.cat(dl, dim=1)[0].to(torch.float64).numpy()
        mdir = os.path.join(a.out, "mtp")
        os.makedirs(mdir, exist_ok=True)
        write_f64(os.path.join(mdir, "logits.bin"), draft_logits)
        write_meta_dir = dict(kind="hf_reference_mtp", assistant=os.path.abspath(asnap),
                              ids=ids, T=a.draft, V=int(draft_logits.shape[-1]),
                              draft_tokens=dt, pure=a.pure, n_hidden=0)
        with open(os.path.join(mdir, "meta.json"), "w") as f:
            json.dump(write_meta_dir, f, indent=1)
        print("mtp drafted tokens:", dt, flush=True)

    top = np.argsort(logits[-1])[::-1][:5]
    print("last-position top5:", [(int(t), round(float(logits[-1, t]), 6)) for t in top])

    write_meta(a.out, dict(
        kind="hf_reference", model=os.path.abspath(snap), ids=ids, T=len(ids),
        V=int(logits.shape[-1]), load=a.load, pure=a.pure, dtype=a.dtype, attn=a.attn,
        n_hidden=n_hidden, torch=torch.__version__,
    ))


if __name__ == "__main__":
    main()
