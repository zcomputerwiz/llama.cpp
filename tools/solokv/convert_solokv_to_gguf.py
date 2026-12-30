#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "gguf-py"))
import gguf  # noqa: E402

QUANT_MODE_TO_ID = {
    "bf16": 0,
    "fp8_e4m3": 1,
    "int4_g64": 2,
}


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def _read_safetensors(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    try:
        from safetensors import safe_open  # type: ignore

        tensors: dict[str, np.ndarray] = {}
        try:
            import torch  # type: ignore

            with safe_open(str(path), framework="pt", device="cpu") as f:
                metadata = dict(f.metadata() or {})
                for key in f.keys():
                    t = f.get_tensor(key)
                    if t.dtype == torch.bfloat16:
                        tensors[key] = t.float().numpy()
                    else:
                        tensors[key] = t.numpy()
            return metadata, tensors
        except ImportError:
            pass
    except ImportError:
        pass

    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"invalid safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len

        metadata = dict(header.get("__metadata__", {}) or {})
        tensors = {}
        for key, info in header.items():
            if key == "__metadata__":
                continue
            dtype_str = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            start, end = info["data_offsets"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            if dtype_str == "BF16":
                tensors[key] = _bf16_bytes_to_f32(raw, shape)
            elif dtype_str == "F16":
                tensors[key] = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype_str == "F32":
                tensors[key] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype_str == "F64":
                tensors[key] = np.frombuffer(raw, dtype=np.float64).reshape(shape).astype(np.float32)
            else:
                raise ValueError(f"unsupported dtype {dtype_str!r} for tensor {key!r}")
        return metadata, tensors


def _require_meta_int(meta: dict[str, str], key: str) -> int:
    if key not in meta:
        raise ValueError(f"missing safetensors metadata key: {key}")
    return int(meta[key])


def _require_quant_id(meta: dict[str, str], key: str, fallback: str) -> int:
    qname = str(meta.get(key, fallback)).strip().lower()
    if qname not in QUANT_MODE_TO_ID:
        raise ValueError(f"unsupported {key}={qname!r}; expected one of {sorted(QUANT_MODE_TO_ID)}")
    return QUANT_MODE_TO_ID[qname]


def convert(input_path: Path, outfile: Path, n_layer: int, full_attn_interval: int, outtype: str) -> None:
    if n_layer <= 0 or full_attn_interval <= 0:
        raise ValueError("n_layer and full_attn_interval must be positive")

    meta, tensors = _read_safetensors(input_path)

    l_fa = _require_meta_int(meta, "L_fa")
    n_kv = _require_meta_int(meta, "G")
    hd = _require_meta_int(meta, "hd")
    d_rot = _require_meta_int(meta, "d_rot")
    d_slot = _require_meta_int(meta, "d_slot")
    r_dim = _require_meta_int(meta, "block_rope_dims")
    d_abs = _require_meta_int(meta, "d_abs")

    quant_mode = str(meta.get("quant_mode", "bf16")).strip().lower()
    qid_rope = _require_quant_id(meta, "quant_rope", quant_mode)
    qid_abs = _require_quant_id(meta, "quant_abs", quant_mode)

    for name, dim, quant, limit in (("block_rope_dims", r_dim, qid_rope, 512), ("d_abs", d_abs, qid_abs, 8192)):
        alignment = (2, 4, 64)[quant]
        if not 0 < dim <= limit or dim % alignment != 0:
            raise ValueError(f"{name} must be a positive multiple of {alignment} up to {limit}")
    if not 0 < d_rot <= 256 or d_rot % 2 != 0:
        raise ValueError("d_rot must be a positive even dimension up to 256")

    if d_slot != r_dim + d_abs:
        raise ValueError(f"d_slot ({d_slot}) != block_rope_dims ({r_dim}) + d_abs ({d_abs})")

    d_nope = hd - d_rot
    if d_nope <= 0:
        raise ValueError(f"expected partial RoPE with d_nope > 0, got hd={hd}, d_rot={d_rot}")

    full_attn_idxs = [il for il in range(n_layer) if (il + 1) % full_attn_interval == 0]
    if len(full_attn_idxs) != l_fa:
        raise ValueError(
            f"L_fa={l_fa} does not match {len(full_attn_idxs)} full-attention layers "
            f"(n_layer={n_layer}, full_attn_interval={full_attn_interval})"
        )

    for name in ("E_k_rope", "D_k_rope", "E_k_nope", "D_k_nope", "E_v", "D_v", "far_k_log_scale"):
        if name not in tensors:
            raise ValueError(f"missing required tensor: {name}")

    e_k_rope = tensors["E_k_rope"].astype(np.float32, copy=False)
    d_k_rope = tensors["D_k_rope"].astype(np.float32, copy=False)
    e_k_nope = tensors["E_k_nope"].astype(np.float32, copy=False)
    d_k_nope = tensors["D_k_nope"].astype(np.float32, copy=False)
    e_v = tensors["E_v"].astype(np.float32, copy=False)
    d_v = tensors["D_v"].astype(np.float32, copy=False)
    far_k_log_scale = tensors["far_k_log_scale"].astype(np.float32, copy=False)

    expected_shapes = {
        "E_k_rope": (l_fa, r_dim, n_kv * d_rot),
        "D_k_rope": (l_fa, n_kv * d_rot, r_dim),
        "E_k_nope": (l_fa, d_abs, n_kv * d_nope),
        "D_k_nope": (l_fa, n_kv * d_nope, d_abs),
        "E_v": (l_fa, d_abs, n_kv * hd),
        "D_v": (l_fa, n_kv * hd, d_abs),
        "far_k_log_scale": (l_fa, n_kv),
    }
    for name, expected in expected_shapes.items():
        actual = tuple(tensors[name].shape)
        if actual != expected:
            raise ValueError(f"tensor {name} has shape {actual}, expected {expected}")

    np_dtype = np.float16 if outtype == "f16" else np.float32
    attn_scale = 1.0 / math.sqrt(float(hd))

    writer = gguf.GGUFWriter(str(outfile), arch="qwen4exp", use_temp_file=True)
    # SoloKV sidecar is loaded alongside the base model via --solokv-file/--shard; skip extra KV metadata.
    info = np.array(
        [d_slot, r_dim, d_abs, d_rot, n_kv, hd, qid_rope, qid_abs],
        dtype=np.float32,
    )
    writer.add_tensor("solokv.info.weight", info, raw_dtype=gguf.GGMLQuantizationType.F32)

    qtype = gguf.GGMLQuantizationType.F16 if outtype == "f16" else gguf.GGMLQuantizationType.F32
    for l_idx, il in enumerate(full_attn_idxs):
        k_sc = np.exp(np.clip(far_k_log_scale[l_idx], -1.5, 1.5)).astype(np.float32)

        ek_r = np.ascontiguousarray(e_k_rope[l_idx], dtype=np_dtype)
        ek_n = np.ascontiguousarray(e_k_nope[l_idx], dtype=np_dtype)
        ev = np.ascontiguousarray(e_v[l_idx], dtype=np_dtype)

        dk_r = (
            d_k_rope[l_idx].reshape(n_kv, d_rot, r_dim) * k_sc[:, None, None]
        ).reshape(n_kv * d_rot, r_dim)
        dk_r = np.ascontiguousarray(dk_r, dtype=np_dtype)

        # Pre-transpose D_k_nope so ggml_mul_mat(dk_nope, q_nope) maps [d_nope] -> [d_abs] per KV head.
        dk_n = (
            d_k_nope[l_idx].reshape(n_kv, d_nope, d_abs) * (k_sc[:, None, None] * attn_scale)
        ).transpose(0, 2, 1)
        dk_n = np.ascontiguousarray(dk_n, dtype=np_dtype)

        dv = np.ascontiguousarray(d_v[l_idx].reshape(n_kv, hd, d_abs), dtype=np_dtype)

        writer.add_tensor(f"blk.{il}.solokv_ek_rope.weight", ek_r, raw_dtype=qtype)
        writer.add_tensor(f"blk.{il}.solokv_ek_nope.weight", ek_n, raw_dtype=qtype)
        writer.add_tensor(f"blk.{il}.solokv_ev.weight", ev, raw_dtype=qtype)
        writer.add_tensor(f"blk.{il}.solokv_dk_rope.weight", dk_r, raw_dtype=qtype)
        writer.add_tensor(f"blk.{il}.solokv_dk_nope.weight", dk_n, raw_dtype=qtype)
        writer.add_tensor(f"blk.{il}.solokv_dv.weight", dv, raw_dtype=qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tier = meta.get("tier", "unknown")
    print(
        f"wrote {outfile}: tier={tier} L_fa={l_fa} d_slot={d_slot} "
        f"(r_dim={r_dim}, d_abs={d_abs}) G={n_kv} hd={hd} d_rot={d_rot} outtype={outtype}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SoloKV safetensors cache pack to a llama.cpp sidecar GGUF.")
    parser.add_argument("input", type=Path, help="Path to solokv_*.safetensors")
    parser.add_argument("-o", "--outfile", type=Path, required=True, help="Output sidecar .gguf path")
    parser.add_argument("--n-layer", type=int, default=40, help="Total transformer layers in base model (default: 40)")
    parser.add_argument(
        "--full-attn-interval",
        type=int,
        default=4,
        help="Full attention layer interval (default: 4)",
    )
    parser.add_argument(
        "--outtype",
        choices=("f16", "f32"),
        default="f16",
        help="Output tensor dtype (default: f16)",
    )
    args = parser.parse_args()
    convert(args.input, args.outfile, args.n_layer, args.full_attn_interval, args.outtype)


if __name__ == "__main__":
    main()
