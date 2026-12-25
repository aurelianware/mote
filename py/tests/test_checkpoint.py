"""Tests for the `.mote` checkpoint format (docs/SPEC.md section 7).

The format is checked from both sides and independently of the implementation:
files written by `save_checkpoint` are taken apart byte by byte with `struct`,
and files assembled by hand from the SPEC are fed to the reader.
"""

from __future__ import annotations

import base64
import json
import struct

import numpy as np
import pytest
import torch

from mote import fixtures
from mote.checkpoint import (
    dequantize_q8,
    load_checkpoint,
    parse_checkpoint,
    quantize_q8,
    save_checkpoint,
    to_web_json,
)
from mote.model import MoteConfig, MoteModel

CONFIG = {"vocab_size": 5, "d_model": 4, "n_layer": 1, "n_head": 2, "mlp_hidden": 6,
          "max_seq": 8, "rope_base": 10000.0, "norm_eps": 1e-5}
VOCAB = ["<pad>", "\n", "\\", '"', "é"]


@pytest.fixture(autouse=True, scope="module")
def single_threaded():
    """Run on one thread: the models here are tiny, and PyTorch's busy-waiting pool stalls on a loaded machine."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def example_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    """Tensors whose sizes are not multiples of 8 bytes in any encoding, so padding is exercised."""
    rng = np.random.default_rng(seed)
    return {
        "emb": rng.standard_normal((3, 5)).astype(np.float32),
        "b0.n1": rng.standard_normal(7).astype(np.float32),
        "b0.wq": rng.standard_normal((2, 3)).astype(np.float32),
        "nf": rng.standard_normal(5).astype(np.float32),
    }


def split_file(data: bytes) -> tuple[dict, int, int]:
    """Parse the fixed part of a checkpoint by hand: (header, header_end, data_start)."""
    assert data[:4] == b"MOTE"
    version, header_len = struct.unpack("<II", data[4:12])
    assert version == 1
    header_end = 12 + header_len
    return json.loads(data[12:header_end].decode("utf-8")), header_end, -(-header_end // 8) * 8


def build_file(header: dict, data: bytes, version: int = 1, magic: bytes = b"MOTE") -> bytes:
    """Assemble a checkpoint file from the SPEC, without the code under test."""
    blob = json.dumps(header).encode("utf-8")
    head = magic + struct.pack("<II", version, len(blob)) + blob
    return head + bytes(-len(head) % 8) + data


@pytest.mark.parametrize("filler", range(8))
def test_written_file_follows_the_layout_byte_for_byte(tmp_path, filler):
    # `filler` varies the header length over all residues mod 8, hence every amount of padding.
    tensors = example_tensors()
    meta = {"step": 12, "filler": "x" * filler}
    path = tmp_path / "model.mote"
    save_checkpoint(path, CONFIG, VOCAB, tensors, meta, "f32")
    data = path.read_bytes()

    header, header_end, data_start = split_file(data)
    assert list(header) == ["config", "vocab", "tensors", "meta"]
    assert header["config"] == CONFIG and header["vocab"] == VOCAB and header["meta"] == meta
    assert data[header_end:data_start] == bytes(data_start - header_end)                  # zero padding
    assert data_start % 8 == 0

    assert [entry["name"] for entry in header["tensors"]] == list(tensors)                 # order is kept
    cursor = 0
    for entry, (name, value) in zip(header["tensors"], tensors.items()):
        assert list(entry) == ["name", "shape", "dtype", "offset", "nbytes"]
        assert entry["shape"] == list(value.shape) and entry["dtype"] == "f32"
        assert entry["offset"] % 8 == 0 and entry["nbytes"] == 4 * value.size
        start = data_start + entry["offset"]
        assert data[data_start + cursor:start] == bytes(start - data_start - cursor)       # zero padding in between
        assert data[start:start + entry["nbytes"]] == value.astype("<f4").tobytes()
        cursor = entry["offset"] + entry["nbytes"]
    assert len(data) == data_start + cursor                                                # nothing after the last


def test_all_header_paddings_were_exercised(tmp_path):
    residues = set()
    for filler in range(8):
        save_checkpoint(tmp_path / "m.mote", CONFIG, VOCAB, example_tensors(), {"filler": "x" * filler})
        residues.add(split_file((tmp_path / "m.mote").read_bytes())[1] % 8)
    assert residues == set(range(8))


def test_f32_round_trip_is_exact(tmp_path):
    tensors = example_tensors()
    meta = {"step": 3, "nested": {"loss": 1.25, "tags": ["a", "b"]}, "text": "naïve ✓"}
    path = tmp_path / "deep" / "folder" / "model.mote"           # missing folders are created
    save_checkpoint(path, CONFIG, VOCAB, tensors, meta, "f32")
    config, vocab, loaded, loaded_meta = load_checkpoint(path)

    assert config == CONFIG and vocab == VOCAB and loaded_meta == meta
    assert list(loaded) == list(tensors)
    for name, value in tensors.items():
        assert loaded[name].dtype == np.float32 and loaded[name].shape == value.shape
        assert loaded[name].tobytes() == value.tobytes()
        loaded[name][...] = 0.0                                   # the arrays are writable copies
    assert sorted(p.name for p in path.parent.iterdir()) == ["model.mote"]      # no temporary file is left behind


def test_header_length_counts_utf8_bytes(tmp_path):
    path = tmp_path / "m.mote"
    save_checkpoint(path, CONFIG, VOCAB, example_tensors(), {"text": "ünïcödé ✓"})
    data = path.read_bytes()
    header, header_end, _ = split_file(data)
    assert header["meta"]["text"] == "ünïcödé ✓"
    assert "ünïcödé ✓".encode("utf-8") in data[12:header_end]      # stored as UTF-8, not as \\u escapes


def test_f16_round_trip_error_bound(tmp_path):
    rng = np.random.default_rng(1)
    # Magnitudes from 5e-4 to 2e2 with random signs, all inside the normal range of float16.
    magnitude = rng.uniform(0.5, 2.0, (64, 33)) * 10.0 ** rng.uniform(-3, 2, (64, 33))
    values = (magnitude * rng.choice([-1.0, 1.0], (64, 33))).astype(np.float32)
    gains = rng.uniform(0.5, 1.5, 33).astype(np.float32)
    path = tmp_path / "m.mote"
    save_checkpoint(path, CONFIG, VOCAB, {"w": values, "g": gains}, {}, "f16")

    data = path.read_bytes()
    header, _, data_start = split_file(data)
    assert [entry["dtype"] for entry in header["tensors"]] == ["f16", "f16"]
    assert [entry["nbytes"] for entry in header["tensors"]] == [2 * values.size, 2 * gains.size]
    for entry, original in zip(header["tensors"], (values, gains)):
        start = data_start + entry["offset"]
        assert data[start:start + entry["nbytes"]] == original.astype("<f2").tobytes()      # little-endian float16

    _, _, loaded, _ = load_checkpoint(path)
    for original, decoded in ((values, loaded["w"]), (gains, loaded["g"])):
        # Exactly the nearest float16 (ties to even), which is at most half a unit in the
        # last of float16's 11 significant bits away: a relative error of 2^-11.
        assert np.array_equal(decoded, original.astype(np.float16).astype(np.float32))
        assert (np.abs(original) >= 2.0 ** -14).all()
        relative = np.abs(decoded.astype(np.float64) - original) / np.abs(original)
        assert relative.max() <= 2.0 ** -11
        assert relative.max() > 2.0 ** -13                          # and the bound is not slack


def test_f16_subnormal_error_bound(tmp_path):
    values = np.array([[1e-5, -3e-6, 2.0 ** -15, 1e-8, 0.0]], dtype=np.float32)       # all below 2^-14
    save_checkpoint(tmp_path / "m.mote", CONFIG, VOCAB, {"w": values}, {}, "f16")
    decoded = load_checkpoint(tmp_path / "m.mote")[2]["w"]
    assert (np.abs(decoded.astype(np.float64) - values) <= 2.0 ** -25).all()


def test_q8_round_trip_error_bound(tmp_path):
    rng = np.random.default_rng(2)
    # Rows of very different magnitude: each row has its own scale, so small rows keep their resolution.
    values = (rng.standard_normal((40, 50)) * 10.0 ** rng.uniform(-4, 1, (40, 1))).astype(np.float32)
    values[7] = 0.0                                                # an all-zero row
    gains = rng.uniform(0.5, 1.5, 50).astype(np.float32)
    path = tmp_path / "m.mote"
    save_checkpoint(path, CONFIG, VOCAB, {"w": values, "g": gains}, {}, "q8")

    header, _, _ = split_file(path.read_bytes())
    assert [entry["dtype"] for entry in header["tensors"]] == ["q8", "f32"]     # 1-D tensors stay f32
    assert header["tensors"][0]["nbytes"] == 4 * 40 + 40 * 50

    _, _, loaded, _ = load_checkpoint(path)
    assert np.array_equal(loaded["g"], gains)
    peak = np.abs(values).max(axis=1, keepdims=True).astype(np.float64)
    step = peak / 127.0                                            # one quantization step of each row
    error = np.abs(loaded["w"].astype(np.float64) - values)
    assert (error <= 0.5 * step * (1 + 1e-6)).all()                # at most half a step (plus float32 rounding)
    assert (error.max(axis=1) > 0.2 * step[:, 0])[np.arange(40) != 7].all()      # and the bound is not slack
    assert np.array_equal(loaded["w"][7], np.zeros(50, np.float32))
    # The largest entry of a row is code +-127 and comes back almost exactly.
    rows = np.arange(40)
    at_peak = np.abs(values).argmax(axis=1)
    assert np.allclose(loaded["w"][rows, at_peak], values[rows, at_peak], rtol=1e-6, atol=0.0)


def test_q8_byte_layout(tmp_path):
    values = np.array([[0.6, -1.0, 0.25], [0.0, 0.0, 0.0], [3.0, 1.0, -2.0]], dtype=np.float32)
    path = tmp_path / "m.mote"
    save_checkpoint(path, CONFIG, VOCAB, {"w": values}, {}, "q8")
    data = path.read_bytes()
    header, _, data_start = split_file(data)
    entry = header["tensors"][0]
    start = data_start + entry["offset"]
    assert entry["nbytes"] == 4 * 3 + 9 and len(data) == start + entry["nbytes"]

    scales = np.frombuffer(data, "<f4", 3, start)                  # R row scales first ...
    codes = np.frombuffer(data, np.int8, 9, start + 12).reshape(3, 3)      # ... then R*C int8 values
    assert np.array_equal(scales, np.array([1.0 / 127, 1.0, 3.0 / 127], dtype=np.float32))     # 1.0 for the zero row
    assert codes.tolist() == [[76, -127, 32], [0, 0, 0], [127, 42, -85]]


def test_q8_rounds_half_away_from_zero_and_clamps():
    # With a peak of 127 the scale is exactly 1, so the codes are the rounded values themselves.
    values = np.array([[127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5, 0.49, -0.49]], dtype=np.float32)
    scale, codes = quantize_q8(values)
    assert scale.dtype == np.float32 and codes.dtype == np.int8
    assert scale.tolist() == [1.0]
    # Rounding halves to even instead would give 0, 0, 2, -2, 2, -2, 126, -126 for the eight ties.
    assert codes.tolist() == [[127, 1, -1, 2, -2, 3, -3, 127, -127, 0, 0]]
    assert np.abs(codes).max() <= 127
    assert np.array_equal(dequantize_q8(scale, codes), codes.astype(np.float32))


def test_q8_row_too_small_to_scale_is_stored_as_zeros():
    # max|row| / 127 underflows float32 here. As for an all-zero row, the scale is 1 and every code 0.
    scale, codes = quantize_q8(np.array([[1e-44, -5e-45, 0.0]], dtype=np.float32))
    assert scale.tolist() == [1.0] and codes.tolist() == [[0, 0, 0]]


def test_q8_divides_by_the_stored_float32_scale():
    # 4.5 is exactly half of the peak 9, that is 63.5 steps of the ideal scale 9/127: a tie.
    # The scale a reader multiplies with is the float32 nearest to 9/127, which is slightly
    # larger, so measured in stored steps the value is just under 63.5 and the code is 63.
    # (Dividing by the unrounded scale would give 64.) For a peak of 1 the float32 scale is
    # slightly smaller than 1/127 and the same construction gives 64.
    scale, codes = quantize_q8(np.array([[9.0, 4.5, -4.5], [1.0, 0.5, -0.5]], dtype=np.float32))
    assert float(scale[0]) > 9 / 127 and float(scale[1]) < 1 / 127
    assert codes.tolist() == [[127, 63, -63], [127, 64, -64]]

    # The general rule, written differently: exact division in float64, halves away from zero.
    rng = np.random.default_rng(3)
    values = rng.standard_normal((20, 300)).astype(np.float32)
    scale, codes = quantize_q8(values)
    assert np.array_equal(scale, (np.abs(values).max(axis=1) / np.float32(127)).astype(np.float32))
    ratio = values.astype(np.float64) / scale.astype(np.float64)[:, None]
    expected = np.where(ratio >= 0, np.floor(ratio + 0.5), -np.floor(-ratio + 0.5))
    assert np.array_equal(codes, expected.astype(np.int8))


def test_reader_decodes_a_hand_built_file():
    # Offsets need not be tight or ascending; a missing "meta" reads as {}.
    f32 = np.array([[1.5, -2.25], [0.125, 3.0]], dtype="<f4")
    f16 = np.array([0.5, -0.75, 2.0], dtype="<f2")
    scales = np.array([0.5, 0.01], dtype="<f4")
    codes = np.array([[127, -3, 0], [-127, 64, 1]], dtype=np.int8)
    data = bytearray(96)
    data[64:64 + 16] = f32.tobytes()
    data[0:6] = f16.tobytes()
    data[24:24 + 8] = scales.tobytes()
    data[32:32 + 6] = codes.tobytes()
    header = {
        "config": CONFIG, "vocab": VOCAB,
        "tensors": [
            {"name": "a", "shape": [2, 2], "dtype": "f32", "offset": 64, "nbytes": 16},
            {"name": "b", "shape": [3], "dtype": "f16", "offset": 0, "nbytes": 6},
            {"name": "c", "shape": [2, 3], "dtype": "q8", "offset": 24, "nbytes": 14},
        ],
    }
    config, vocab, tensors, meta = parse_checkpoint(build_file(header, bytes(data)))
    assert config == CONFIG and vocab == VOCAB and meta == {}
    assert list(tensors) == ["a", "b", "c"]
    assert all(value.dtype == np.float32 for value in tensors.values())
    assert tensors["a"].tolist() == [[1.5, -2.25], [0.125, 3.0]]
    assert tensors["b"].tolist() == [0.5, -0.75, 2.0]
    assert np.array_equal(tensors["c"], np.array([[63.5, -1.5, 0.0], [-1.27, 0.64, 0.01]], dtype=np.float32))


def test_reader_rejects_malformed_files(tmp_path):
    path = tmp_path / "m.mote"
    save_checkpoint(path, CONFIG, VOCAB, example_tensors(), {})
    good = path.read_bytes()
    header, _, data_start = split_file(good)
    payload = good[data_start:]

    def entry(**changes):
        broken = json.loads(json.dumps(header))
        broken["tensors"][0].update(changes)
        return build_file(broken, payload)

    assert list(parse_checkpoint(build_file(header, payload))[2]) == list(example_tensors())   # the helper works
    cases = {
        "bad magic": build_file(header, payload, magic=b"MOTO"),
        "unsupported checkpoint version": build_file(header, payload, version=2),
        "truncated": good[:len(good) - 1],
        "header runs past": good[:40],
        "unknown dtype": entry(dtype="f64"),
        "nbytes": entry(nbytes=56),
        "offset": entry(offset=4),
        "q8 needs a 2-D tensor": build_file(
            {**header, "tensors": [{"name": "g", "shape": [7], "dtype": "q8", "offset": 0, "nbytes": 35}]}, payload),
        "duplicate tensor name": build_file({**header, "tensors": header["tensors"][:1] * 2}, payload),
        "header lacks": build_file({"config": CONFIG, "tensors": []}, b""),
    }
    for message, data in cases.items():
        with pytest.raises(ValueError, match=message):
            parse_checkpoint(data)
    with pytest.raises(ValueError, match="bad magic"):
        parse_checkpoint(b"")


def test_writer_rejects_what_it_cannot_store_faithfully(tmp_path):
    path = tmp_path / "m.mote"
    with pytest.raises(ValueError, match="dtype must be one of"):
        save_checkpoint(path, CONFIG, VOCAB, example_tensors(), {}, "f64")
    with pytest.raises(ValueError, match="strict JSON"):           # JSON.parse in the browser rejects NaN
        save_checkpoint(path, CONFIG, VOCAB, example_tensors(), {"loss": float("nan")})
    with pytest.raises(ValueError, match="NaN or infinite"):
        save_checkpoint(path, CONFIG, VOCAB, {"w": np.array([[1.0, np.inf]], dtype=np.float32)}, {}, "q8")
    assert not path.exists() and not list(tmp_path.iterdir())      # a failed save leaves nothing behind


def test_model_round_trip_through_every_dtype(tmp_path):
    config = MoteConfig(vocab_size=5, d_model=8, n_layer=2, n_head=2, mlp_hidden=12, max_seq=16)
    model = MoteModel(config, seed=4)
    idx = torch.tensor([[1, 4, 2, 0, 3, 3, 1]])
    with torch.no_grad():
        reference = model(idx)[0]

    # Live parameters (they require grad) and a MoteConfig object are accepted as they are.
    for dtype, tolerance in (("f32", 0.0), ("f16", 1e-3), ("q8", 2e-2)):
        path = tmp_path / f"model.{dtype}.mote"
        save_checkpoint(path, config, VOCAB, model.named_tensors(), {"dtype": dtype}, dtype)
        loaded_config, _, tensors, meta = load_checkpoint(path)
        assert loaded_config == config.to_dict() and meta == {"dtype": dtype}
        assert list(tensors) == list(model.named_tensors())

        restored = MoteModel(MoteConfig.from_dict(loaded_config), seed=99)
        restored.load_named_tensors(tensors)
        with torch.no_grad():
            logits = restored(idx)[0]
        assert (logits - reference).abs().max().item() <= tolerance
    sizes = {dtype: (tmp_path / f"model.{dtype}.mote").stat().st_size for dtype in ("f32", "f16", "q8")}
    assert sizes["q8"] < sizes["f16"] < sizes["f32"]


def test_web_json_wrapper(tmp_path):
    mote_path, json_path = tmp_path / "m.mote", tmp_path / "web" / "mote.json"
    save_checkpoint(mote_path, CONFIG, VOCAB, example_tensors(), {"step": 1})
    to_web_json(mote_path, json_path)
    data = mote_path.read_bytes()

    text = json_path.read_text(encoding="ascii")
    wrapper = json.loads(text)
    assert list(wrapper) == ["format", "version", "bytes", "data"]
    assert wrapper["format"] == "mote-ckpt-b64" and wrapper["version"] == 1 and wrapper["bytes"] == len(data)
    assert base64.b64decode(wrapper["data"], validate=True) == data
    assert text.startswith('{"format":"mote-ckpt-b64","version":1,"bytes":%d,"data":"' % len(data))

    (tmp_path / "junk.mote").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="bad magic"):
        to_web_json(tmp_path / "junk.mote", tmp_path / "junk.json")
    assert not (tmp_path / "junk.json").exists()


def test_fixture_checkpoints_decode_within_the_documented_bounds():
    config, vocab, exact, _ = load_checkpoint(fixtures.PARITY_DIR / "tiny.mote")
    assert config == fixtures.TINY_CONFIG.to_dict()
    assert vocab == fixtures.load_vocab() and len(vocab) == 113
    for name, value in fixtures.tiny_tensors().items():
        assert np.array_equal(exact[name], value)

    half = load_checkpoint(fixtures.PARITY_DIR / "tiny.f16.mote")
    quantized = load_checkpoint(fixtures.PARITY_DIR / "tiny.q8.mote")
    for other in (half, quantized):
        assert other[0] == config and other[1] == vocab and list(other[2]) == list(exact)
    for name, value in exact.items():
        assert np.array_equal(half[2][name], value.astype(np.float16).astype(np.float32))
        assert (np.abs(half[2][name] - value) <= 2.0 ** -11 * np.abs(value) + 2.0 ** -25).all()
        if value.ndim == 2:
            bound = np.abs(value).max(axis=1, keepdims=True) / 254.0
            assert (np.abs(quantized[2][name] - value) <= bound * (1 + 1e-6)).all()
        else:
            assert np.array_equal(quantized[2][name], value)
