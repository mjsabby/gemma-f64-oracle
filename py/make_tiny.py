#!/usr/bin/env python
"""Create a tiny random Gemma4 checkpoint that exercises every architectural
feature of google/gemma-4-*, saved through transformers itself so the
on-disk layout (nested config, model.language_model.* tensor names, tied
lm_head, persistent layer_scalar buffers, bf16 storage) matches the real
checkpoint exactly."""

import argparse

import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration


def make_assistant(a):
    """Tiny Gemma4AssistantForCausalLM whose KV dims match the tiny backbone
    (sliding: 2 kv heads x 8; full: 1 kv head x 16; backbone hidden 64)."""
    from transformers import Gemma4AssistantConfig, Gemma4AssistantForCausalLM

    text_config = dict(
        vocab_size=512,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_global_key_value_heads=1,
        global_head_dim=16,
        attention_k_eq_v=True,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=None,
        tie_word_embeddings=True,
        use_bidirectional_attention=None,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        num_kv_shared_layers=3,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
            },
        },
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        attention_bias=False,
        attention_dropout=0.0,
    )
    cfg = Gemma4AssistantConfig(
        text_config=text_config,
        backbone_hidden_size=64,
        use_ordered_embeddings=a.ordered,
        num_centroids=16,
        centroid_intermediate_top_k=4,
        tie_word_embeddings=True,
    )
    model = Gemma4AssistantForCausalLM(cfg)
    with torch.no_grad():
        for _, param in model.named_parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.05)
            else:
                param.uniform_(0.5, 1.5)
        for name, buf in model.named_buffers():
            if name.endswith("layer_scalar"):
                buf.uniform_(0.3, 1.2)
            if name.endswith("token_ordering"):
                buf.copy_(torch.randperm(512))
    model = model.to(torch.bfloat16)
    model.save_pretrained(a.out, safe_serialization=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"saved tiny gemma4 assistant ({n_params/1e6:.2f}M params, ordered={a.ordered}) to {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--untie", action="store_true", help="untied lm_head (extra lm_head.weight)")
    p.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    p.add_argument("--rope-factor", type=float, default=None,
                   help="'factor' for the full_attention proportional rope")
    p.add_argument("--ple", action="store_true",
                   help="E2B-style: PLE + KV-shared layers + double-wide MLP, no k_eq_v")
    p.add_argument("--moe", action="store_true", help="26B-style MoE layers")
    p.add_argument("--audio", action="store_true",
                   help="attach a tiny gemma4_audio conformer (mel=8)")
    p.add_argument("--vision", action="store_true",
                   help="attach a tiny gemma4_vision tower (clipped linears + standardize)")
    p.add_argument("--assistant", action="store_true",
                   help="tiny MTP assistant matching the tiny backbone (hidden 64)")
    p.add_argument("--ordered", action="store_true",
                   help="assistant: use_ordered_embeddings clustered head")
    a = p.parse_args()

    torch.manual_seed(a.seed)

    if a.assistant:
        make_assistant(a)
        return

    # Mirrors the 31B text_config structure at miniature scale:
    # 12 layers = two full 5-sliding:1-full periods, dual head dims,
    # k_eq_v on full layers, partial proportional rope, sliding_window=8
    # so that modest prompts cross the window.
    text_config = dict(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_global_key_value_heads=1,
        global_head_dim=16,
        attention_k_eq_v=True,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        sliding_window=8,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 2,
        final_logit_softcapping=30.0,
        tie_word_embeddings=not a.untie,
        use_bidirectional_attention="vision",
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=512,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        num_kv_shared_layers=0,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                **({"factor": a.rope_factor} if a.rope_factor else {}),
            },
        },
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        attention_bias=False,
        attention_dropout=0.0,
    )
    # the OUTER config's tie flag is what Gemma4ForConditionalGeneration consults
    if a.ple:
        text_config.update(
            hidden_size_per_layer_input=8,
            num_kv_shared_layers=6,          # layers 6..11 reuse KV from layers 4 (sliding) / 5 (full)
            use_double_wide_mlp=True,
            attention_k_eq_v=False,          # E2B/E4B have v_proj everywhere
            use_bidirectional_attention=None,
        )
    if a.moe:
        text_config.update(
            enable_moe_block=True,
            num_experts=8,
            top_k_experts=2,
            moe_intermediate_size=16,
        )
    audio_config = None
    if a.audio:
        audio_config = dict(
            hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
            hidden_act="silu", subsampling_conv_channels=[8, 4], conv_kernel_size=3,
            residual_weight=0.5, attention_chunk_size=4, attention_context_left=5,
            attention_context_right=0, attention_logit_cap=50.0,
            attention_invalid_logits_value=-1.0e9, use_clipped_linears=True,
            rms_norm_eps=1e-6, gradient_clipping=1e10, output_proj_dims=12,
        )
    vision_config = None
    if a.vision:
        vision_config = dict(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, head_dim=8, intermediate_size=48,
            hidden_activation="gelu_pytorch_tanh", rms_norm_eps=1e-6,
            patch_size=2, pooling_kernel_size=2, position_embedding_size=64,
            standardize=True, use_clipped_linears=True,
            rope_parameters={"rope_type": "default", "rope_theta": 100.0},
        )
    cfg = Gemma4Config(text_config=text_config, vision_config=vision_config,
                       audio_config=audio_config, tie_word_embeddings=not a.untie,
                       image_token_id=500, boi_token_id=499, eoi_token_id=498,
                       video_token_id=497, audio_token_id=496)
    model = Gemma4ForConditionalGeneration(cfg)

    with torch.no_grad():
        for _, param in model.named_parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.05)
            else:
                # norm weights: keep away from the degenerate all-ones default
                param.uniform_(0.5, 1.5)
        for name, buf in model.named_buffers():
            if name.endswith("layer_scalar"):
                buf.uniform_(0.3, 1.2)
            elif name.endswith("std_bias"):
                buf.normal_(0.0, 0.2)
            elif name.endswith("std_scale"):
                buf.uniform_(0.5, 1.5)
            elif name.endswith("input_min") or name.endswith("output_min"):
                buf.uniform_(-0.25, -0.15)  # tight bounds so clamping actually fires
            elif name.endswith("input_max") or name.endswith("output_max"):
                buf.uniform_(0.15, 0.25)

    model = model.to(torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    model.save_pretrained(a.out, safe_serialization=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"saved tiny gemma4 ({n_params/1e6:.2f}M params) to {a.out}")


if __name__ == "__main__":
    main()
