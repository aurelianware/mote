"""Generate the model parity fixtures in shared/fixtures/parity/.

    python -m mote.fixtures [--out DIR]

The fixtures pin down the numerical behaviour of the Mote transformer (docs/SPEC.md
sections 6 and 7) so that the JavaScript engine can be tested against the PyTorch
reference: a tiny checkpoint in every encoding, one batch with its logits,
attention weights, loss and gradients, the parameters after three AdamW steps, and
a sequence for testing incremental decoding. `README` below describes every file
and is written into the folder as well.

Reference values are computed in float64 from the float32 weights of the fixture
model and rounded to float32 only when they are stored, so they are closer to the
true result than either float32 implementation can be. Generation is
deterministic: running the module again reproduces the files byte for byte.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from mote.checkpoint import save_checkpoint
from mote.model import MoteConfig, MoteModel

REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = REPO_ROOT / "shared" / "vocab.json"
PARITY_DIR = REPO_ROOT / "shared" / "fixtures" / "parity"

FILES = ("README.md", "after_adamw.mote", "attention.bin", "case.json", "grads.mote", "logits.bin",
         "session.json", "tiny.f16.mote", "tiny.mote", "tiny.q8.mote")

TINY_CONFIG = MoteConfig(vocab_size=113, d_model=32, n_layer=2, n_head=2, mlp_hidden=48,
                         max_seq=64, rope_base=10000.0, norm_eps=1e-5)
SEED = 2026

# A freshly initialised model is nearly linear: attention is almost uniform and the
# SiLU works in its flat region, so many bugs would change the output by less than
# a test tolerance. The fixture model is therefore made lively: every matrix is
# scaled up and the RMSNorm gains are spread around 1.
MATRIX_SCALE = 8.0
GAIN_SPREAD = 0.2

BATCH, SEQ = 3, 24
ADAMW = {"lr": 0.001, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "steps": 3}

# One complete turn (SPEC section 3), 40 tokens, for the incremental-decoding fixture.
SESSION_TOKENS = ("<bos>", "<mem>", "</mem>", "<user>", *"what is 2 + 2", "<mote>",
                  "<call>", *"calc:2+2", "</call>", "<result>", "4", "</result>", *"2+2 = 4.", "<eot>")
SESSION_PROBES = (0, 7, 23)

README = """\
# Model parity fixtures

Reference data for testing an implementation of the Mote transformer (docs/SPEC.md,
sections 6 and 7) against the PyTorch reference model in `py/mote/model.py`. Every
file here, this one included, is written by `python -m mote.fixtures`
(`py/mote/fixtures.py`); running it again reproduces them byte for byte. Do not
edit them by hand.

**Precision.** The reference values were computed in float64, starting from the
float32 weights in `tiny.mote`, and rounded to float32 only for storage (in the
JSON files: to the shortest decimal that identifies that float32). They are
therefore more exact than the output of any float32 implementation, PyTorch's own
included, and a correct float32 implementation differs from them by its own
rounding error only. For orientation: the float32 PyTorch model deviates by less
than 1e-5 from `logits.bin` (the logits reach about +-{max_logit:.0f}) and from the loss (about
{loss:.2f}, where neighbouring float32 values are already 5e-7 apart), and by less than
1e-6 from `attention.bin` and `grads.mote`. For `after_adamw.mote` see its
paragraph.

**Conventions.** Arrays are flattened in row-major order (the last index varies
fastest). The `.bin` files are raw little-endian float32 values without a header.
B = {B} is the batch size, T = {T} the sequence length, V = {V} the vocabulary size,
L = {L} the number of layers and H = {H} the number of heads.

## The model

`tiny.mote` is a checkpoint (SPEC section 7, dtype `f32`) of a small model with
random weights: vocab_size={V} (the real vocabulary of `shared/vocab.json`),
d_model={d}, n_layer={L}, n_head={H}, mlp_hidden={hidden}, max_seq={max_seq}, rope_base=10000,
norm_eps=1e-5; {n_params} parameters. It is deliberately not a standard
initialisation: all matrices are {scale:g} times larger than SPEC 6.1 prescribes and
the RMSNorm gains are drawn from N(1, {spread}^2). That takes attention far from
uniform, drives the SiLU into its nonlinear range and makes every gain matter, so
that implementation errors cannot hide behind tiny activations. The model is not
trained; its outputs mean nothing.

`tiny.f16.mote` and `tiny.q8.mote` hold the same weights saved with dtype `f16`
and `q8`, for testing checkpoint readers. Decoded, they agree with `tiny.mote`
within the precision of the encoding. f16: every value is the nearest float16, a
relative error of at most 2^-11 (values below 2^-14 in magnitude are subnormal
in float16; their absolute error is at most 2^-25). q8: the error of a value is
at most half a quantization step of its row, `max|row| / 254`; the 1-D tensors
(the gains) are stored as f32 and are exact.

## One batch: logits, attention, loss, gradients, optimizer

`case.json` describes the batch. `B` and `T` are its dimensions; `idx` holds the
B*T input token ids (`idx[b*T + t]`) and `targets` the B*T target ids, where -1
means "no loss at this position". {n_ignored} of the {n_positions} targets are ignored, in the three
patterns that real training batches have: the first 10 positions of row 0 (a
prompt), eight scattered positions of row 1 (injected tool results) and the last
11 positions of row 2 (padding; the inputs there are `<pad>`). Token ids 0 and
V-1 both occur as inputs and as supervised targets. `loss` is the mean
cross-entropy over the `count` = {n_supervised} supervised positions. `adamw` holds the
hyper-parameters of the optimizer test below and `losses` the loss before each of
its {steps} steps (`losses[0]` equals `loss`).

`logits.bin` holds the logits of the forward pass on `idx`: float32, B*T*V =
{n_logits} values, layout `[B][T][V]`, so the logit of token v after position t of
row b is value `(b*T + t)*V + v`. Positions with an ignored target are included.

`attention.bin` holds the attention weights of every layer in that forward pass:
float32, L*B*H*T*T = {n_attention} values, layout `[layer][B][head][T][T]`. The value
at `[l][b][h][t][u]` is the weight with which position t (the query) attends to
position u (the source). Each row over u sums to 1, and entries with u > t are
exactly 0.

`grads.mote` is a file in checkpoint format (dtype `f32`) whose tensors are the
gradients of `loss` with respect to each parameter of `tiny.mote`, under the same
canonical names, with the same shapes and order. Its `config` and `vocab` are
those of the model.

`after_adamw.mote` is a checkpoint (dtype `f32`) of the parameters after {steps} steps
of AdamW (SPEC 6.3) on this same batch, starting from `tiny.mote`: the gradient
is recomputed before every step, the learning rate is constant and there is no
gradient clipping. The hyper-parameters are those in `case.json` under `adamw`.
Nearly every parameter moves by about 0.003 in total. When these files were
generated, the float32 PyTorch model ended within 3e-7 of every reference value
and within 1e-8 on average. Another float32 implementation may be further off on
a few entries, though: Adam divides a gradient by its own magnitude, so where a
gradient entry is almost zero (the smallest ones here are near 1e-6, typical ones
near 1e-2), its relative rounding error turns into an absolute error of the step.
A robust test therefore bounds the largest deviation loosely (1e-5, or even 1e-4)
and the mean absolute deviation tightly (1e-6). For comparison: leaving out the
weight decay shifts the mean by 3e-5, and decaying the gains as well shifts some
of them by 5e-4 and the mean by 3e-6.

## Incremental decoding

`session.json` supports testing an incremental (KV-cache) decoder against a full
forward pass. `ids` holds {n_session} token ids, one complete turn:
`{session_text}`.
`logits_last` holds the V logits that predict the token after the last id, and
`logits_at` maps the positions "0", "7" and "23" to the V logits at that position,
that is, the prediction made once `ids[0..p]` have been fed. All of them come
from one full forward pass over the {n_session} ids with the weights of `tiny.mote`.
"""


def load_vocab() -> list[str]:
    """The token list of shared/vocab.json (token id = index)."""
    return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["tokens"]


def tiny_tensors() -> dict[str, np.ndarray]:
    """The float32 weights of the fixture model: a SPEC 6.1 initialisation, made lively."""
    model = MoteModel(TINY_CONFIG, seed=SEED)
    generator = torch.Generator().manual_seed(SEED + 1)
    tensors = {}
    for name, tensor in model.named_tensors().items():
        if tensor.dim() == 2:
            value = tensor.detach() * MATRIX_SCALE
        else:
            value = 1.0 + GAIN_SPREAD * torch.randn(tensor.shape, generator=generator, dtype=torch.float64)
        tensors[name] = value.to(torch.float32).numpy()
    return tensors


def reference_model(tensors: dict[str, np.ndarray]) -> MoteModel:
    """A float64 model that holds exactly the given float32 weights."""
    model = MoteModel(TINY_CONFIG).double()
    model.load_named_tensors(tensors)
    return model


def make_batch() -> tuple[Tensor, Tensor]:
    """Random token ids and targets `[BATCH, SEQ]`; about 40% of the targets are ignored (-1)."""
    generator = torch.Generator().manual_seed(SEED + 2)
    last = TINY_CONFIG.vocab_size - 1
    idx = torch.randint(0, last + 1, (BATCH, SEQ), generator=generator)
    targets = torch.randint(0, last + 1, (BATCH, SEQ), generator=generator)
    targets[0, :10] = -1                                    # a whole prefix, like the prompt of a turn
    targets[1, [2, 3, 4, 9, 10, 15, 16, 17]] = -1           # scattered runs, like injected tool results
    targets[2, 13:] = -1                                    # a suffix, like padding ...
    idx[2, 13:] = 0                                         # ... whose inputs are <pad>
    # Both ends of the vocabulary appear as inputs and as supervised targets: id 0 is
    # where a "target > 0" or truthiness test goes wrong, id V-1 where an off-by-one does.
    idx[1, 5] = last
    targets[0, 10] = 0
    targets[1, 23] = last
    return idx, targets


def adamw_steps(model: MoteModel, idx: Tensor, targets: Tensor) -> list[float]:
    """Take the AdamW steps of the optimizer test in place; return the loss before each step.

    SPEC 6.3 with the hyper-parameters of `ADAMW`: constant learning rate, no
    gradient clipping, the gradient recomputed on the same batch before every step.
    """
    optimizer = model.configure_optimizer(ADAMW["lr"], betas=(ADAMW["beta1"], ADAMW["beta2"]), eps=ADAMW["eps"],
                                          weight_decay=ADAMW["weight_decay"])
    losses = []
    for _ in range(ADAMW["steps"]):
        optimizer.zero_grad()
        loss = model.forward_with_attention(idx, targets)[1]
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def generate(out_dir: Path = PARITY_DIR) -> list[Path]:
    """Write all fixture files into `out_dir` and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab()
    config = TINY_CONFIG.to_dict()
    tensors = tiny_tensors()

    # The model, in every checkpoint encoding.
    about = "parity fixture: random weights (matrices scaled up, gains spread around 1), not a trained model"
    for dtype, filename in (("f32", "tiny.mote"), ("f16", "tiny.f16.mote"), ("q8", "tiny.q8.mote")):
        save_checkpoint(out_dir / filename, config, vocab, tensors, {"fixture": "tiny", "about": about}, dtype)

    # One forward and backward pass in float64, through the explicit attention path.
    idx, targets = make_batch()
    model = reference_model(tensors)
    logits, loss, attention = model.forward_with_attention(idx, targets)
    loss.backward()
    _write_f32(out_dir / "logits.bin", logits)
    _write_f32(out_dir / "attention.bin", torch.stack(attention))
    grads = {name: tensor.grad for name, tensor in model.named_tensors().items()}
    about = "gradients of the loss in case.json with respect to the tensors of tiny.mote"
    save_checkpoint(out_dir / "grads.mote", config, vocab, grads, {"fixture": "grads", "about": about})

    # A full forward pass over one turn, for testing incremental decoding.
    session_ids = [vocab.index(token) for token in SESSION_TOKENS]
    with torch.no_grad():
        session_logits = model.forward_with_attention(torch.tensor([session_ids]))[0][0]
    _write_json(out_dir / "session.json", {
        "ids": session_ids,
        "logits_last": _f32_list(session_logits[-1]),
        "logits_at": {str(position): _f32_list(session_logits[position]) for position in SESSION_PROBES},
    })

    # Three AdamW steps on the same batch.
    losses = adamw_steps(model, idx, targets)
    about = "tiny.mote after the AdamW steps described in case.json"
    save_checkpoint(out_dir / "after_adamw.mote", config, vocab, model.named_tensors(),
                    {"fixture": "after_adamw", "about": about})

    n_supervised = int((targets >= 0).sum())
    _write_json(out_dir / "case.json", {
        "B": BATCH,
        "T": SEQ,
        "idx": idx.flatten().tolist(),
        "targets": targets.flatten().tolist(),
        "loss": _f32_number(loss.item()),
        "count": n_supervised,
        "adamw": ADAMW,
        "losses": [_f32_number(value) for value in losses],
    })

    readme = README.format(
        max_logit=logits.abs().max().item(), loss=loss.item(),
        B=BATCH, T=SEQ, V=TINY_CONFIG.vocab_size, L=TINY_CONFIG.n_layer, H=TINY_CONFIG.n_head,
        d=TINY_CONFIG.d_model, hidden=TINY_CONFIG.mlp_hidden, max_seq=TINY_CONFIG.max_seq,
        n_params=f"{sum(value.size for value in tensors.values()):,}",
        scale=MATRIX_SCALE, spread=GAIN_SPREAD,
        n_positions=targets.numel(), n_supervised=n_supervised, n_ignored=targets.numel() - n_supervised,
        steps=ADAMW["steps"],
        n_logits=logits.numel(), n_attention=sum(weights.numel() for weights in attention),
        n_session=len(session_ids), session_text="".join(SESSION_TOKENS),
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return [out_dir / name for name in FILES]


def _f32_number(value: float) -> float:
    """Round to float32; the result prints as the shortest decimal that identifies that float32."""
    return float(str(np.float32(value)))


def _f32_list(tensor: Tensor) -> list[float]:
    return [_f32_number(value) for value in tensor.tolist()]


def _write_f32(path: Path, tensor: Tensor) -> None:
    """Write a tensor as raw little-endian float32 in row-major order."""
    path.write_bytes(tensor.detach().numpy().astype("<f4").tobytes())


def _write_json(path: Path, record: dict) -> None:
    """Write a JSON object with one top-level key per line (compact, yet readable in a diff)."""
    lines = [f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in record.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the model parity fixtures.")
    parser.add_argument("--out", type=Path, default=PARITY_DIR, help=f"output folder (default: {PARITY_DIR})")
    args = parser.parse_args()
    for path in generate(args.out):
        print(f"{path.stat().st_size:8d}  {path}")


if __name__ == "__main__":
    main()
