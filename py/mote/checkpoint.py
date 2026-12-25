"""Reader and writer for Mote checkpoint files (`.mote`, docs/SPEC.md section 7).

A checkpoint is a small self-describing container, little-endian throughout:

    bytes 0..3     b"MOTE"
    bytes 4..7     uint32 version (1)
    bytes 8..11    uint32 N, the length of the header in bytes
    bytes 12..     N bytes of UTF-8 JSON: {"config", "vocab", "tensors", "meta"}
                   zero padding up to the next multiple of 8            -> data_start
    data_start..   tensor data; tensor i starts at data_start + tensors[i].offset

Every offset is a multiple of 8, so a reader can lay typed arrays straight over
the file. Each entry of `tensors` is {"name", "shape", "dtype", "offset", "nbytes"}
with one of three encodings:

    f32   IEEE float32, the exact values.
    f16   IEEE float16 (round to nearest even): half the size, about 3 significant digits.
    q8    2-D tensors only: one float32 scale per row, then one int8 per value,
          value = int8 * scale[row]. About a quarter of the size.

The same container also carries the parity fixtures (gradients, parameters after
optimizer steps), and `to_web_json` wraps a file in base64 for the browser.

Only NumPy is needed here; torch tensors are accepted when saving.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from pathlib import Path

import numpy as np

MAGIC = b"MOTE"
VERSION = 1
DTYPES = ("f32", "f16", "q8")
ALIGN = 8
WEB_FORMAT = "mote-ckpt-b64"


def quantize_q8(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2-D float array row by row to int8 codes with one float32 scale per row.

    `scale[r] = max|row r| / 127` (1.0 for an all-zero row) and
    `code = clamp(round_half_away_from_zero(value / scale), -127, 127)`, so the
    largest entry of a row maps to +-127 and the error of every entry is at most
    half a scale step.

    The scale is rounded to float32 first, because that is the number a reader
    multiplies by; the division is then carried out in float64, where values and
    scales are exact. A JavaScript writer doing the same arithmetic on its
    doubles produces identical bytes.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"q8 needs a 2-D tensor, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("q8 cannot encode NaN or infinite values")
    peak = np.abs(values).max(axis=1, initial=0.0)
    scale = (peak / np.float32(127)).astype(np.float32)
    scale[scale == 0] = 1.0     # an all-zero row (or one so tiny that its scale underflows) is all zero codes
    ratio = values.astype(np.float64) / scale.astype(np.float64)[:, None]
    codes = np.copysign(np.floor(np.abs(ratio) + 0.5), ratio)      # round half away from zero
    return scale, np.clip(codes, -127, 127).astype(np.int8)


def dequantize_q8(scale: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Inverse of `quantize_q8`: `value[r, c] = code[r, c] * scale[r]` as float32."""
    return codes.astype(np.float32) * scale.astype(np.float32)[:, None]


def save_checkpoint(path, config, vocab, tensors, meta=None, dtype: str = "f32") -> None:
    """Write a checkpoint file.

    config   the model config: a dict, or an object with `to_dict()` such as MoteConfig
    vocab    the token strings (token id = index)
    tensors  mapping of name to array or torch tensor; written in iteration order,
             which for a model must be the canonical order (`MoteModel.named_tensors()`)
    meta     free-form JSON-serialisable information (training step, losses, ...)
    dtype    "f32", "f16" or "q8"; in a q8 file only the 2-D tensors are quantized,
             the others are stored as f32
    """
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    entries, payloads, offset = [], [], 0
    for name, value in tensors.items():
        array = _as_float32(value)
        encoding = "f32" if dtype == "q8" and array.ndim != 2 else dtype
        payload = _encode(array, encoding)
        entries.append({"name": name, "shape": list(array.shape), "dtype": encoding,
                        "offset": offset, "nbytes": len(payload)})
        payloads.append(payload)
        offset = _align(offset + len(payload))

    header = {
        "config": config.to_dict() if hasattr(config, "to_dict") else dict(config),
        "vocab": list(vocab),
        "tensors": entries,
        "meta": dict(meta or {}),
    }
    try:
        header_json = json.dumps(header, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except ValueError as error:      # NaN or Infinity: Python would write them, JSON.parse in the browser rejects them
        raise ValueError(f"checkpoint header is not strict JSON: {error}") from error
    header_bytes = header_json.encode("utf-8")

    out = bytearray(MAGIC + struct.pack("<II", VERSION, len(header_bytes)) + header_bytes)
    out += bytes(_align(len(out)) - len(out))
    data_start = len(out)
    for entry, payload in zip(entries, payloads):
        out += bytes(data_start + entry["offset"] - len(out))       # zero padding up to this tensor's offset
        out += payload
    _write_atomically(path, bytes(out))


def load_checkpoint(path) -> tuple[dict, list[str], dict[str, np.ndarray], dict]:
    """Read a checkpoint file.

    Returns `(config, vocab, tensors, meta)`: the config dict and token list of the
    header, the tensors as float32 arrays keyed by name in file order (f16 and q8
    data are decoded), and the meta dict.
    """
    return parse_checkpoint(Path(path).read_bytes())


def parse_checkpoint(data: bytes) -> tuple[dict, list[str], dict[str, np.ndarray], dict]:
    """Decode the bytes of a checkpoint file; see `load_checkpoint`."""
    if len(data) < 12 or data[:4] != MAGIC:
        raise ValueError("not a Mote checkpoint: bad magic bytes")
    version, header_len = struct.unpack_from("<II", data, 4)
    if version != VERSION:
        raise ValueError(f"unsupported checkpoint version {version} (this reader understands {VERSION})")
    header_end = 12 + header_len
    if header_end > len(data):
        raise ValueError("truncated checkpoint: the header runs past the end of the file")
    header = json.loads(data[12:header_end].decode("utf-8"))
    missing = [key for key in ("config", "vocab", "tensors") if key not in header]
    if missing:
        raise ValueError(f"checkpoint header lacks {missing}")
    data_start = _align(header_end)

    tensors: dict[str, np.ndarray] = {}
    for entry in header["tensors"]:
        name = entry["name"]
        if name in tensors:
            raise ValueError(f"duplicate tensor name {name!r}")
        tensors[name] = _decode(data, data_start, entry)
    return header["config"], header["vocab"], tensors, header.get("meta", {})


def to_web_json(mote_path, json_path) -> None:
    """Wrap a `.mote` file for the browser: `{"format", "version", "bytes", "data": <base64>}`."""
    data = Path(mote_path).read_bytes()
    parse_checkpoint(data)      # refuse to publish a file that is not a readable checkpoint
    wrapper = {
        "format": WEB_FORMAT,
        "version": VERSION,
        "bytes": len(data),
        "data": base64.b64encode(data).decode("ascii"),
    }
    _write_atomically(json_path, json.dumps(wrapper, separators=(",", ":")).encode("ascii"))


def _align(n: int) -> int:
    """Round `n` up to the next multiple of ALIGN."""
    return -(-n // ALIGN) * ALIGN


def _as_float32(value) -> np.ndarray:
    if hasattr(value, "detach"):        # a torch tensor, possibly a parameter that requires grad
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _encode(array: np.ndarray, encoding: str) -> bytes:
    if encoding == "f32":
        return array.astype("<f4").tobytes()
    if encoding == "f16":
        return array.astype("<f2").tobytes()
    scale, codes = quantize_q8(array)
    return scale.astype("<f4").tobytes() + codes.tobytes()


def _decode(data: bytes, data_start: int, entry: dict) -> np.ndarray:
    name, encoding, shape = entry["name"], entry["dtype"], tuple(entry["shape"])
    offset, nbytes = entry["offset"], entry["nbytes"]
    count = int(np.prod(shape, dtype=np.int64))
    if encoding == "q8":
        if len(shape) != 2:
            raise ValueError(f"{name}: q8 needs a 2-D tensor, got shape {list(shape)}")
        expected = 4 * shape[0] + count
    elif encoding in ("f32", "f16"):
        expected = (4 if encoding == "f32" else 2) * count
    else:
        raise ValueError(f"{name}: unknown dtype {encoding!r}")
    if nbytes != expected:
        raise ValueError(f"{name}: nbytes={nbytes} does not match shape {list(shape)} "
                         f"with dtype {encoding} ({expected} bytes)")
    if offset < 0 or offset % ALIGN != 0:
        raise ValueError(f"{name}: offset {offset} is not a non-negative multiple of {ALIGN}")
    start = data_start + offset
    if start + nbytes > len(data):
        raise ValueError(f"truncated checkpoint: tensor {name!r} runs past the end of the file")

    if encoding == "f32":
        return np.frombuffer(data, "<f4", count, start).astype(np.float32).reshape(shape)
    if encoding == "f16":
        return np.frombuffer(data, "<f2", count, start).astype(np.float32).reshape(shape)
    scale = np.frombuffer(data, "<f4", shape[0], start)
    codes = np.frombuffer(data, np.int8, count, start + 4 * shape[0]).reshape(shape)
    return dequantize_q8(scale, codes)


def _write_atomically(path, data: bytes) -> None:
    """Write through a temporary file and rename, so an interrupted save never leaves half a file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
