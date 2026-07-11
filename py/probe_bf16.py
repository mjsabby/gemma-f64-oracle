#!/usr/bin/env python
"""Empirically pin down torch's bf16 numerics that the oracle's --dtype bf16 mode must
replicate. Four parts:

  A. f64->bf16 cast chain: direct round-to-nearest-even, or double rounding via f32?
  B. python-float scalar ops on bf16/f32 tensors: what precision is the effective scalar,
     and what precision is the arithmetic?
  C. bf16 elementwise ops (add/mul/gelu/silu/softplus/glu): how often does
     bf16(f32-opmath) differ from bf16(exact-f64) on random inputs?
  D. from_pretrained(torch_dtype=bf16): which dtypes do computed (non-persistent)
     buffers get, and do their values match a reproducible canonical chain?

Run: /home/muks/torch/bin/python py/probe_bf16.py [tiny_model_dir tiny_audio_dir]
"""

import math
import struct
import sys

import numpy as np
import torch


def f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def bf16_bits_of(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).view(torch.uint16).numpy()


def rne_f32_to_bf16_bits(f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even f32 -> bf16, returning uint16 bits. NaN -> quiet NaN."""
    u = f32.astype(np.float32).view(np.uint32)
    nan = np.isnan(f32)
    lsb = (u >> 16) & 1
    rounded = ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)
    qnan = np.uint16(0x7FC0)
    return np.where(nan, qnan | ((u >> 16) & 0x8000).astype(np.uint16), rounded)


def bf16_direct_from_f64(x: np.ndarray) -> np.ndarray:
    """RNE f64 -> bf16 in one step (no f32 intermediate), via exact integer math."""
    out = np.empty(len(x), dtype=np.uint16)
    for i, v in enumerate(np.asarray(x, dtype=np.float64)):
        if math.isnan(v):
            out[i] = 0x7FC0
            continue
        sign = 0x8000 if math.copysign(1.0, v) < 0 else 0
        a = abs(v)
        if math.isinf(a):
            out[i] = sign | 0x7F80
            continue
        if a == 0.0:
            out[i] = sign
            continue
        # find the two neighboring bf16 values around a
        f = np.float32(a)
        b = rne_f32_to_bf16_bits(np.array([f], dtype=np.float32))[0] & 0x7FFF
        # candidate and its neighbors as f64
        def bf16_val(bits):
            return float(np.uint16(bits).view(np.dtype("uint16")).astype(np.uint16))
        def val(bits):
            return float(torch.tensor([bits], dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).double()[0])
        cands = sorted({max(b - 1, 0), b, min(b + 1, 0x7F80)})
        best, bestbits = None, None
        for cb in cands:
            cv = val(cb)
            d = abs(a - cv)
            if best is None or d < best or (d == best and (cb & 1) == 0):
                best, bestbits = d, cb
        out[i] = sign | bestbits
    return out


def part_a():
    print("== A: f64->bf16 cast chain ==")
    rng = np.random.default_rng(0)
    # random values across exponent ranges
    vals = []
    for e in range(-20, 21, 4):
        vals.append(rng.uniform(1, 2, 4000) * 2.0**e * rng.choice([-1, 1], 4000))
    vals = np.concatenate(vals)
    # crafted double-rounding traps: v just below a bf16 midpoint, but f32(v) == midpoint
    traps = []
    for _ in range(4000):
        bits = np.uint16((rng.integers(0, 2) << 15) | (rng.integers(1, 254) << 7) | rng.integers(0, 127) | 1)
        a = float(torch.tensor([int(bits)], dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).double()[0])
        nb = np.uint16(int(bits) + 1)
        b = float(torch.tensor([int(nb)], dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).double()[0])
        mid = (a + b) / 2  # exactly representable in f32
        v = math.nextafter(mid, a)  # below midpoint in f64, rounds to mid in f32
        traps.append(v)
    vals = np.concatenate([vals, np.array(traps)])

    t64 = torch.tensor(vals, dtype=torch.float64)
    torch_bits = t64.to(torch.bfloat16).view(torch.uint16).numpy()
    via_f32 = rne_f32_to_bf16_bits(vals.astype(np.float32))
    direct = bf16_direct_from_f64(vals)

    diff_hyp = np.sum(via_f32 != direct)
    m_via = np.sum(torch_bits != via_f32)
    m_dir = np.sum(torch_bits != direct)
    print(f"  cases where hypotheses disagree: {diff_hyp}")
    print(f"  torch mismatches vs via-f32(double-round): {m_via}")
    print(f"  torch mismatches vs direct-RNE:            {m_dir}")
    # also torch.tensor(python float) under bf16 default dtype
    torch.set_default_dtype(torch.bfloat16)
    scal_bits = np.array([torch.tensor(float(v)).view(torch.uint16).item() for v in vals[:2000]], dtype=np.uint16)
    torch.set_default_dtype(torch.float32)
    m_scal_via = np.sum(scal_bits != via_f32[:2000])
    m_scal_dir = np.sum(scal_bits != direct[:2000])
    print(f"  torch.tensor(pyfloat)@bf16-default vs via-f32: {m_scal_via}, vs direct: {m_scal_dir}")


def part_b():
    print("== B: python-float scalar ops ==")
    rng = np.random.default_rng(1)
    n = 200000
    xb = torch.tensor(rng.normal(0, 4, n), dtype=torch.float64).to(torch.bfloat16)
    x64 = xb.double().numpy()
    for name, c in [("mul 2**-0.5", 2**-0.5), ("mul H**-0.5 (H=5376)", 5376**-0.5),
                    ("mul pi-ish", 0.7853981633974483), ("div 30.0", 30.0)]:
        if name.startswith("div"):
            tb = (xb / c).view(torch.uint16).numpy()
            h_f64 = rne_f32_to_bf16_bits((x64 / c).astype(np.float32))          # exact f64 op, then round (via f32; A says chain)
            h_f32 = rne_f32_to_bf16_bits(x64.astype(np.float32) / np.float32(c))  # f32 arithmetic
            h_recip = rne_f32_to_bf16_bits(x64.astype(np.float32) * (np.float32(1.0) / np.float32(c)))
            print(f"  {name}: torch vs f64-op:{np.sum(tb != h_f64)}  f32-op:{np.sum(tb != h_f32)}  f32-recip-mul:{np.sum(tb != h_recip)}")
        else:
            tb = (xb * c).view(torch.uint16).numpy()
            h_f64 = rne_f32_to_bf16_bits((x64 * c).astype(np.float32))
            h_f32 = rne_f32_to_bf16_bits(x64.astype(np.float32) * np.float32(c))
            h_mixed = rne_f32_to_bf16_bits((x64 * float(np.float32(c))).astype(np.float32))  # exact mul by f32-rounded scalar
            print(f"  {name}: torch vs f64-op:{np.sum(tb != h_f64)}  f32-op:{np.sum(tb != h_f32)}  f64-op-f32-scalar:{np.sum(tb != h_mixed)}")
    # scalar mul on f32 tensors (audio q_scale path)
    xf = torch.tensor(rng.normal(0, 4, n), dtype=torch.float32)
    x64 = xf.double().numpy()
    c = (64**-0.5) / math.log(2)
    tf = (xf * c).numpy()
    h_f32 = x64.astype(np.float32) * np.float32(c)
    h_f64 = (x64 * c).astype(np.float32)
    h_mixed = (x64 * float(np.float32(c))).astype(np.float32)
    print(f"  f32-tensor mul q_scale: torch vs f32-op:{np.sum(tf.view(np.uint32) != h_f32.view(np.uint32))} "
          f"f64-op:{np.sum(tf.view(np.uint32) != h_f64.view(np.uint32))} f64-op-f32-scalar:{np.sum(tf.view(np.uint32) != h_mixed.view(np.uint32))}")


def part_c():
    print("== C: bf16 elementwise ops vs exact-f64-then-round ==")
    rng = np.random.default_rng(2)
    n = 500000
    a = torch.tensor(rng.normal(0, 10, n), dtype=torch.float64).to(torch.bfloat16)
    b = torch.tensor(rng.normal(0, 10, n) * np.exp(rng.uniform(-14, 14, n) * np.log(2)), dtype=torch.float64).to(torch.bfloat16)
    a64, b64 = a.double().numpy(), b.double().numpy()
    add_t = (a + b).view(torch.uint16).numpy()
    add_h = rne_f32_to_bf16_bits((a64 + b64).astype(np.float32))
    mul_t = (a * b).view(torch.uint16).numpy()
    mul_h = rne_f32_to_bf16_bits((a64 * b64).astype(np.float32))
    print(f"  add: torch != bf16(f64 exact, via-f32): {np.sum(add_t != add_h)} / {n}")
    print(f"  mul: torch != bf16(f64 exact, via-f32): {np.sum(mul_t != mul_h)} / {n}")

    x = torch.tensor(rng.normal(0, 3, n), dtype=torch.float64).to(torch.bfloat16)
    x64 = x.double().numpy()
    kbeta = math.sqrt(2.0 / math.pi)
    gelu64 = 0.5 * x64 * (1.0 + np.tanh(kbeta * (x64 + 0.044715 * x64**3)))
    gelu_t = torch.nn.functional.gelu(x, approximate="tanh").view(torch.uint16).numpy()
    print(f"  gelu-tanh: torch != bf16(f64): {np.sum(gelu_t != rne_f32_to_bf16_bits(gelu64.astype(np.float32)))} / {n}")
    silu64 = x64 / (1.0 + np.exp(-x64))
    silu_t = torch.nn.functional.silu(x).view(torch.uint16).numpy()
    print(f"  silu: torch != bf16(f64): {np.sum(silu_t != rne_f32_to_bf16_bits(silu64.astype(np.float32)))} / {n}")
    sp64 = np.where(x64 > 20.0, x64, np.log1p(np.exp(x64)))
    sp_t = torch.nn.functional.softplus(x).view(torch.uint16).numpy()
    print(f"  softplus: torch != bf16(f64): {np.sum(sp_t != rne_f32_to_bf16_bits(sp64.astype(np.float32)))} / {n}")
    th_t = torch.tanh(x).view(torch.uint16).numpy()
    print(f"  tanh: torch != bf16(f64): {np.sum(th_t != rne_f32_to_bf16_bits(np.tanh(x64).astype(np.float32)))} / {n}")
    # glu = a * sigmoid(b): one rounding or two?
    ab = torch.cat([a.view(-1, 1), b.view(-1, 1)], dim=1).view(-1, 2)
    glu_t = torch.nn.functional.glu(ab, dim=-1).view(torch.uint16).numpy().ravel()
    sig64 = 1.0 / (1.0 + np.exp(-b64))
    one_round = rne_f32_to_bf16_bits((a64 * sig64).astype(np.float32))
    two_round_sig = torch.tensor(sig64, dtype=torch.float64).to(torch.bfloat16).double().numpy()
    two_round = rne_f32_to_bf16_bits((a64 * two_round_sig).astype(np.float32))
    print(f"  glu: torch vs one-round bf16(a*sig_f64(b)): {np.sum(glu_t != one_round)} / {n}, "
          f"vs two-round: {np.sum(glu_t != two_round)} / {n}")


def part_d(tiny_model=None, tiny_audio=None):
    print("== D: from_pretrained(torch_dtype=bf16) buffer instantiation ==")
    from transformers import AutoModelForCausalLM, AutoModel

    if tiny_model:
        m = AutoModelForCausalLM.from_pretrained(tiny_model, torch_dtype=torch.bfloat16, attn_implementation="eager")
        base = m.model if hasattr(m, "model") else m
        es = base.embed_tokens.embed_scale
        h = base.config.hidden_size
        print(f"  embed_scale dtype={es.dtype} bits={es.view(torch.uint16).item() if es.dtype==torch.bfloat16 else '-'}")
        want_via = rne_f32_to_bf16_bits(np.array([h**0.5], dtype=np.float32))[0]
        print(f"    value={es.double().item()!r} vs bf16(f32(sqrt(H)))={hex(want_via)} match={es.view(torch.uint16).item()==want_via if es.dtype==torch.bfloat16 else 'n/a'}")
        for lt in base.rotary_emb.layer_types:
            ifq = getattr(base.rotary_emb, f"{lt}_inv_freq", None)
            if ifq is not None:
                print(f"  rope {lt}_inv_freq dtype={ifq.dtype}")
        print(f"  layer_scalar dtype={base.layers[0].layer_scalar.dtype} val={base.layers[0].layer_scalar.double().item()}")
        lg = m(input_ids=torch.tensor([[5, 9, 3]])).logits
        print(f"  logits dtype={lg.dtype}")

    if tiny_audio:
        m = AutoModel.from_pretrained(tiny_audio, torch_dtype=torch.bfloat16)
        tower = m.audio_tower if hasattr(m, "audio_tower") and m.audio_tower is not None else m
        rpe = tower.rel_pos_enc
        it = rpe.inv_timescales
        print(f"  audio inv_timescales dtype={it.dtype} shape={tuple(it.shape)}")
        H = tower.config.hidden_size
        num = H // 2
        inc = math.log(10000.0) / max(num - 1, 1)
        # canonical chain hypothesis: arg = bf16(i * inc as f32-arith?) then bf16(exp(f64(arg)))
        i = np.arange(num, dtype=np.float64)
        for label, arg_bits in [
            ("arg=bf16(f32(i)*f32(-inc))", rne_f32_to_bf16_bits(i.astype(np.float32) * np.float32(-inc))),
            ("arg=bf16(f64(i*-inc))", rne_f32_to_bf16_bits((i * -inc).astype(np.float32))),
        ]:
            arg = torch.tensor(arg_bits.astype(np.int32)).to(torch.uint16).view(torch.bfloat16).double().numpy()
            hyp = rne_f32_to_bf16_bits(np.exp(arg).astype(np.float32))
            got = it.view(torch.uint16).numpy().ravel() if it.dtype == torch.bfloat16 else None
            if got is not None:
                print(f"    {label} -> exp mismatches: {np.sum(hyp != got)} / {num}")
        if it.dtype != torch.bfloat16:
            f32chain = np.exp(i.astype(np.float32) * np.float32(-inc)).astype(np.float32)
            got = it.numpy().ravel()
            print(f"    f32 buffer: mismatches vs f32-chain: {np.sum(f32chain.view(np.uint32) != got.view(np.uint32))} / {num}")
        sc = tower.layers[0].self_attn.softcap
        print(f"  audio softcap dtype={sc.dtype} val={sc.double().item()}")


if __name__ == "__main__":
    torch.manual_seed(0)
    part_a()
    part_b()
    part_c()
    if len(sys.argv) > 1:
        part_d(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
