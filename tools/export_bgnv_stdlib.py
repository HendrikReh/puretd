#!/usr/bin/env python3
"""
tools/export_bgnv_stdlib.py -- Pure-stdlib (zero-torch, zero-numpy) exporter
from PyTorch .pt checkpoints (TDNetwork or ProbNetwork) to format-2 BGNV
binaries read by c_inference/nn_eval.c, c_api/puretd.c, and puretd-nn.

Matches export_weights.py byte-for-byte:
    4 bytes:  magic "BGNV"
    int32:    format version (2)
    64 bytes: encoder_name (1-63 printable non-space ASCII, NUL-padded)
    int32:    num_hidden_layers
    int32:    input_size
    int32:    activation (0=relu, 1=sigmoid, 2=tanh, 3=leaky_relu, 4=hardsigmoid)
    int32:    output_mode (0=probability, 1=equity, 2=prob5)
    int32[]:  hidden_sizes (num_hidden_layers entries)

    Then for each layer (hidden_0 ... hidden_{N-1}, output):
        float32[out * in]:  weight matrix (row-major, little-endian)
        float32[out]:       bias vector (little-endian)

Usage:
    python3 tools/export_bgnv_stdlib.py                     # 7 top-level best_models/*.pt -> local-exports/
    python3 tools/export_bgnv_stdlib.py --all               # all 29 best_models/**/*.pt -> local-exports/
    python3 tools/export_bgnv_stdlib.py in.pt [out.bin]     # single checkpoint
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import io
import os
from pathlib import Path
import pickle
import struct
import sys
import zipfile

MAGIC = b"BGNV"
LEGACY_MAGIC = b"BGNN"
FORMAT_VERSION = 2
ENCODER_NAME_MAX = 64
NN_MAX_LAYERS = 8

ACTIVATION_MAP = {
    "relu": 0,
    "sigmoid": 1,
    "tanh": 2,
    "leaky_relu": 3,
    "hardsigmoid": 4,
}

OUTPUT_MODE_MAP = {
    "probability": 0,
    "equity": 1,
}
OUTPUT_MODE_PROB5 = 2

_STORAGE_SPECS = {
    "FloatStorage": ("f", 4),
    "DoubleStorage": ("d", 8),
    "HalfStorage": ("e", 2),
}


class _Storage:
    __slots__ = ("dtype", "key", "numel", "raw_bytes", "byteorder")

    def __init__(self, dtype: str, key: str, numel: int, raw_bytes: bytes, byteorder: str):
        self.dtype = dtype
        self.key = key
        self.numel = numel
        self.raw_bytes = raw_bytes
        self.byteorder = byteorder


class _Tensor:
    __slots__ = ("storage", "offset", "size", "stride")

    def __init__(self, storage: _Storage, offset: int, size: tuple[int, ...], stride: tuple[int, ...]):
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(s) for s in size)
        self.stride = tuple(int(s) for s in stride)

    def to_f32_le_bytes(self) -> bytes:
        """Materialize the tensor in C-contiguous row-major little-endian float32."""
        spec = _STORAGE_SPECS.get(self.storage.dtype)
        if spec is None:
            raise ValueError(f"Unsupported tensor storage dtype: {self.storage.dtype!r}")
        fmt_char, itemsize = spec
        bo_prefix = "<" if self.storage.byteorder == "little" else ">"

        # Expected C-contiguous strides for self.size
        contig_stride = []
        acc = 1
        for dim in reversed(self.size):
            contig_stride.append(acc)
            acc *= dim
        contig_stride.reverse()
        numel = acc

        # Fast path: contiguous little-endian float32 starting at offset
        if (
            self.storage.dtype == "FloatStorage"
            and self.storage.byteorder == "little"
            and tuple(contig_stride) == self.stride
        ):
            start = self.offset * 4
            end = start + numel * 4
            if end > len(self.storage.raw_bytes):
                raise ValueError(
                    f"Tensor slice [{start}:{end}] exceeds storage size {len(self.storage.raw_bytes)}"
                )
            return self.storage.raw_bytes[start:end]

        # General path: unpack storage elements and re-pack in C-order float32 LE
        n_storage = len(self.storage.raw_bytes) // itemsize
        vals = struct.unpack(f"{bo_prefix}{n_storage}{fmt_char}", self.storage.raw_bytes)
        out: list[float] = []
        if len(self.size) == 1:
            n0 = self.size[0]
            s0 = self.stride[0]
            off = self.offset
            for i in range(n0):
                out.append(float(vals[off + i * s0]))
        elif len(self.size) == 2:
            n0, n1 = self.size
            s0, s1 = self.stride
            off = self.offset
            for i in range(n0):
                base = off + i * s0
                for j in range(n1):
                    out.append(float(vals[base + j * s1]))
        else:
            raise ValueError(f"Unsupported tensor rank {len(self.size)} for linear layer parameter")
        return struct.pack(f"<{len(out)}f", *out)


def _rebuild_tensor_v2(
    storage: _Storage,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: object,
    metadata: object = None,
) -> _Tensor:
    return _Tensor(storage, storage_offset, size, stride)


def load_pt_checkpoint(path: str | os.PathLike[str]) -> dict:
    """Safely unpickle a PyTorch zip checkpoint using only Python stdlib."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_matches = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pkl_matches) != 1:
            raise ValueError(f"{path}: expected exactly one data.pkl in zip archive, found {pkl_matches!r}")
        pkl_name = pkl_matches[0]
        prefix = pkl_name[: -len("data.pkl")]

        bo_name = f"{prefix}byteorder"
        if bo_name in names:
            byteorder = zf.read(bo_name).decode("ascii").strip()
            if byteorder not in ("little", "big"):
                raise ValueError(f"{path}: unexpected byteorder {byteorder!r}")
        else:
            byteorder = "little"

        storage_cache: dict[tuple[str, str], _Storage] = {}

        class _SafeTorchUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _rebuild_tensor_v2
                if module == "torch" and name.endswith("Storage"):
                    return name
                raise pickle.UnpicklingError(f"{path}: disallowed pickle global {module}.{name}")

            def persistent_load(self, pid):
                if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage"):
                    raise pickle.UnpicklingError(f"{path}: unexpected persistent_load id {pid!r}")
                _, storage_type, key, _location, numel = pid[:5]
                cache_key = (str(storage_type), str(key))
                st = storage_cache.get(cache_key)
                if st is None:
                    entry = f"{prefix}data/{key}"
                    raw = zf.read(entry)
                    st = _Storage(str(storage_type), str(key), int(numel), raw, byteorder)
                    storage_cache[cache_key] = st
                return st

        pkl_bytes = zf.read(pkl_name)
        obj = _SafeTorchUnpickler(io.BytesIO(pkl_bytes)).load()
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: checkpoint top-level object is {type(obj).__name__}, expected dict")
        return obj


def encoder_name_field(name: str | None) -> bytes:
    """The 64-byte header field of encoder `name` (1-63 printable non-space ASCII, NUL-padded)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"BGNV export needs the net's encoder_name (got {name!r})")
    raw = name.encode("utf-8")
    if len(raw) >= ENCODER_NAME_MAX or any(c <= 0x20 or c > 0x7E for c in raw):
        raise ValueError(
            f"encoder name {name!r} does not fit the BGNV header "
            f"(1-{ENCODER_NAME_MAX - 1} printable non-space ASCII characters)"
        )
    return raw.ljust(ENCODER_NAME_MAX, b"\0")


def _extract_layers(ckpt: dict, src_path: str):
    """Return (hidden_sizes, input_size, activation, output_mode_id, mode_label,
    encoder_name, layer_pairs) where layer_pairs is [(W_tensor, b_tensor), ...]."""
    sd = ckpt.get("state_dict")
    if not isinstance(sd, dict):
        raise ValueError(f"{src_path}: checkpoint missing state_dict")

    model_type = ckpt.get("model_type")
    is_prob5 = model_type == "prob5"
    if not is_prob5 and ("head.weight" in sd or ckpt.get("output_mode") == "prob5"):
        raise ValueError(
            f"{src_path}: checkpoint has prob5 head/mode but model_type={model_type!r}; "
            "refusing to export as scalar TDNetwork"
        )

    hidden_sizes = [int(h) for h in ckpt["hidden_sizes"]]
    if not (1 <= len(hidden_sizes) <= NN_MAX_LAYERS):
        raise ValueError(f"{src_path}: unsupported num_hidden={len(hidden_sizes)} (max {NN_MAX_LAYERS})")

    input_size = int(ckpt.get("input_size", 196))
    activation = str(ckpt.get("activation", "relu")).lower()
    act_id = ACTIVATION_MAP.get(activation)
    if act_id is None:
        raise ValueError(f"{src_path}: unsupported activation {activation!r}")

    encoder_name = ckpt.get("encoder_name", "perspective196")

    layer_pairs: list[tuple[_Tensor, _Tensor]] = []
    prev = input_size
    if is_prob5:
        output_mode_id = OUTPUT_MODE_PROB5
        mode_label = "prob5"
        n_out = 5
        for i, hs in enumerate(hidden_sizes):
            w = sd[f"trunk.{2 * i}.weight"]
            b = sd[f"trunk.{2 * i}.bias"]
            if w.size != (hs, prev) or b.size != (hs,):
                raise ValueError(
                    f"{src_path}: layer {i} shape mismatch: got W={w.size}, b={b.size}, expected ({hs}, {prev}) / ({hs},)"
                )
            layer_pairs.append((w, b))
            prev = hs
        w_out = sd["head.weight"]
        b_out = sd["head.bias"]
    else:
        mode_label = str(ckpt.get("output_mode", "probability"))
        if mode_label not in OUTPUT_MODE_MAP:
            raise ValueError(f"{src_path}: unsupported output_mode {mode_label!r}")
        output_mode_id = OUTPUT_MODE_MAP[mode_label]
        n_out = 1
        for i, hs in enumerate(hidden_sizes):
            w = sd[f"hidden_layers.{i}.weight"]
            b = sd[f"hidden_layers.{i}.bias"]
            if w.size != (hs, prev) or b.size != (hs,):
                raise ValueError(
                    f"{src_path}: layer {i} shape mismatch: got W={w.size}, b={b.size}, expected ({hs}, {prev}) / ({hs},)"
                )
            layer_pairs.append((w, b))
            prev = hs
        w_out = sd["fc_output.weight"]
        b_out = sd["fc_output.bias"]

    if w_out.size != (n_out, prev) or b_out.size != (n_out,):
        raise ValueError(
            f"{src_path}: output layer shape mismatch: got W={w_out.size}, b={b_out.size}, expected ({n_out}, {prev}) / ({n_out},)"
        )
    layer_pairs.append((w_out, b_out))

    return hidden_sizes, input_size, activation, act_id, output_mode_id, mode_label, n_out, encoder_name, layer_pairs


def export_pt_to_bgnv(pt_path: str | os.PathLike[str], bin_path: str | os.PathLike[str]) -> dict:
    """Export one .pt checkpoint to a format-2 BGNV .bin file."""
    pt_str = str(pt_path)
    ckpt = load_pt_checkpoint(pt_str)
    (
        hidden_sizes,
        input_size,
        activation,
        act_id,
        output_mode_id,
        mode_label,
        n_out,
        encoder_name,
        layer_pairs,
    ) = _extract_layers(ckpt, pt_str)

    name_field = encoder_name_field(encoder_name)
    out_path = Path(bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")

    total_params = 0
    try:
        with open(tmp_path, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<i", FORMAT_VERSION))
            f.write(name_field)
            f.write(struct.pack("<iiii", len(hidden_sizes), input_size, act_id, output_mode_id))
            f.write(struct.pack(f"<{len(hidden_sizes)}i", *hidden_sizes))
            for w, b in layer_pairs:
                wb = w.to_f32_le_bytes()
                bb = b.to_f32_le_bytes()
                f.write(wb)
                f.write(bb)
                total_params += (len(wb) + len(bb)) // 4
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "pt_path": str(pt_path),
        "bin_path": str(out_path),
        "encoder_name": encoder_name,
        "input_size": input_size,
        "hidden_sizes": hidden_sizes,
        "n_out": n_out,
        "activation": activation,
        "output_mode": mode_label,
        "total_params": total_params,
        "file_size": out_path.stat().st_size,
    }


def read_header(path: str | os.PathLike[str]) -> dict:
    """Read and validate the header of a BGNN/BGNV file."""
    with open(path, "rb") as f:
        head = f.read(4 + 4 + ENCODER_NAME_MAX + 16)
        magic = head[:4]
        if magic == LEGACY_MAGIC:
            version, name, off = 1, None, 4
        elif magic == MAGIC:
            (version,) = struct.unpack("<i", head[4:8])
            if version != FORMAT_VERSION:
                raise ValueError(f"{path}: BGNV format version {version}, expected {FORMAT_VERSION}")
            field = head[8 : 8 + ENCODER_NAME_MAX]
            name = field.split(b"\0", 1)[0].decode("ascii")
            if encoder_name_field(name) != field:
                raise ValueError(f"{path}: bad encoder name field {field!r}")
            off = 8 + ENCODER_NAME_MAX
        else:
            raise ValueError(f"{path}: not a BGNN/BGNV file (magic {magic!r})")
        nh, n_in, act, mode = struct.unpack("<iiii", head[off : off + 16])
        f.seek(off + 16)
        hidden = list(struct.unpack(f"<{nh}i", f.read(4 * nh)))
    return {
        "format_version": version,
        "encoder_name": name,
        "num_hidden": nh,
        "input_size": n_in,
        "activation": act,
        "output_mode": mode,
        "hidden_sizes": hidden,
        "data_offset": off + 16 + 4 * nh,
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    root = _repo_root()
    parser = argparse.ArgumentParser(
        description="Zero-torch stdlib exporter from PyTorch .pt checkpoints to format-2 BGNV .bin files."
    )
    parser.add_argument(
        "input_pt",
        nargs="?",
        help="Optional single input .pt file. When omitted, exports best_models/*.pt (or all with --all).",
    )
    parser.add_argument(
        "output_bin",
        nargs="?",
        help="Optional output .bin path (only used with input_pt).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Export all .pt checkpoints recursively under --models-dir (preserving relative subdirectories).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=root / "best_models",
        help="Directory to scan when input_pt is omitted (default: <repo>/best_models).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "local-exports",
        help="Output directory for batch export (default: <repo>/local-exports).",
    )
    args = parser.parse_args(argv)

    if args.input_pt is not None:
        in_p = Path(args.input_pt)
        if args.output_bin is not None:
            out_p = Path(args.output_bin)
        else:
            out_p = args.out_dir / (in_p.stem + ".bin")
        jobs = [(in_p, out_p)]
    else:
        if args.output_bin is not None:
            parser.error("output_bin requires input_pt")
        models_dir = args.models_dir
        if not models_dir.is_dir():
            parser.error(f"models directory does not exist: {models_dir}")
        if args.all:
            pt_files = sorted(models_dir.rglob("*.pt"))
        else:
            pt_files = sorted(models_dir.glob("*.pt"))
        if not pt_files:
            parser.error(f"no .pt files found in {models_dir}")
        jobs = [
            (pt, (args.out_dir / pt.relative_to(models_dir)).with_suffix(".bin"))
            for pt in pt_files
        ]

    for pt_p, bin_p in jobs:
        info = export_pt_to_bgnv(pt_p, bin_p)
        hdr = read_header(bin_p)
        assert hdr["format_version"] == FORMAT_VERSION
        assert hdr["encoder_name"] == info["encoder_name"]
        assert hdr["hidden_sizes"] == info["hidden_sizes"]
        print(
            f"Exported {info['bin_path']}: "
            f"[{info['input_size']}]->{info['hidden_sizes']}->[{info['n_out']}] "
            f"enc={info['encoder_name']} act={info['activation']} mode={info['output_mode']} "
            f"params={info['total_params']:,} bytes={info['file_size']:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
