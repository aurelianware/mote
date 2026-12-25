"""PyTorch reference implementation of the Mote transformer (docs/SPEC.md, section 6).

Mote is a decoder-only transformer: pre-norm blocks with RMSNorm, rotary position
embeddings (RoPE), a SwiGLU MLP and an output layer tied to the input embedding.
There are no biases, no dropout and no absolute position embedding.

The same architecture is implemented by hand in JavaScript (web/engine/model.js).
This file is the reference that implementation is tested against, so it stays
close to the formulas of the SPEC:

    x = emb[idx]
    for each block:
        a = rmsnorm(x, n1)
        q, k, v = a @ wq^T, a @ wk^T, a @ wv^T        split into heads; RoPE on q and k
        x = x + causal_attention(q, k, v) @ wo^T
        m = rmsnorm(x, n2)
        x = x + (silu(m @ wg^T) * (m @ wu^T)) @ wd^T
    logits = rmsnorm(x, nf) @ emb^T

Attention exists in two forms that compute the same function:

* `MoteModel.forward` uses `F.scaled_dot_product_attention`, which on CPU is a
  fused, cache-blocked kernel. This is the path used for training.
* `MoteModel.forward_with_attention` spells the attention out (scores, causal
  mask, softmax) and also returns the attention weights of every layer.

Tensors are known to the rest of the project by their canonical names (`emb`,
`b0.n1`, `b0.wq`, ..., `nf`); see `param_spec`, `MoteModel.named_tensors` and
`MoteModel.load_named_tensors`. The checkpoint format stores them under those
names, in that order.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Tensors of one block, in canonical order (SPEC 6.1).
BLOCK_TENSORS = ("n1", "wq", "wk", "wv", "wo", "n2", "wg", "wu", "wd")

# The SPEC, the JS engine and the fixture files mark an unsupervised position with
# target -1. PyTorch's conventional marker is -100; the loss uses it internally.
IGNORE_INDEX = -100

INIT_STD = 0.02


@dataclass
class MoteConfig:
    """Hyper-parameters of a Mote model. The defaults are the shipped model (SPEC 6)."""

    vocab_size: int = 113
    d_model: int = 128
    n_layer: int = 6
    n_head: int = 4
    mlp_hidden: int = 352
    max_seq: int = 512
    rope_base: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        self.validate()

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def validate(self) -> None:
        """Normalise the field types and reject shapes the architecture cannot have."""
        for name in ("vocab_size", "d_model", "n_layer", "n_head", "mlp_hidden", "max_seq"):
            value = getattr(self, name)
            if isinstance(value, (bool, float)):
                raise TypeError(f"{name} must be an integer, got {value!r}")
            value = operator.index(value)
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value}")
            setattr(self, name, value)
        self.rope_base = float(self.rope_base)
        self.norm_eps = float(self.norm_eps)
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model={self.d_model} is not divisible by n_head={self.n_head}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"d_model / n_head = {self.head_dim} must be even: RoPE rotates pairs of dimensions")
        if self.rope_base <= 0 or self.norm_eps <= 0:
            raise ValueError("rope_base and norm_eps must be positive")

    def to_dict(self) -> dict:
        """The config as plain JSON-ready values (this is the `config` of a checkpoint header)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> MoteConfig:
        """Build a config from a dict such as a checkpoint header's; missing keys take the defaults."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**values)


def param_spec(config: MoteConfig) -> list[tuple[str, tuple[int, ...]]]:
    """Canonical tensor names and shapes, in canonical order (SPEC 6.1).

    Matrices are `[out, in]` (`y = W x`), exactly what `F.linear` expects.
    """
    v, d, h = config.vocab_size, config.d_model, config.mlp_hidden
    block = {
        "n1": (d,), "wq": (d, d), "wk": (d, d), "wv": (d, d), "wo": (d, d),
        "n2": (d,), "wg": (h, d), "wu": (h, d), "wd": (d, h),
    }
    spec: list[tuple[str, tuple[int, ...]]] = [("emb", (v, d))]
    for layer in range(config.n_layer):
        spec += [(f"b{layer}.{name}", block[name]) for name in BLOCK_TENSORS]
    spec.append(("nf", (d,)))
    return spec


def to_torch_targets(targets) -> Tensor:
    """Convert targets from the SPEC convention to the one the loss uses.

    Any negative target (the SPEC and the fixtures use -1) means "no loss at this
    position" and becomes `IGNORE_INDEX`; token ids are kept.
    """
    targets = torch.as_tensor(targets, dtype=torch.long)
    return targets.masked_fill(targets < 0, IGNORE_INDEX)


def rms_norm(x: Tensor, gain: Tensor, eps: float) -> Tensor:
    """RMSNorm: scale each vector to unit root-mean-square, then apply a learned per-dimension gain."""
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain


def rope_tables(max_seq: int, head_dim: int, base: float, dtype=torch.float32, device=None) -> tuple[Tensor, Tensor]:
    """Precompute the rotary-embedding tables for positions 0..max_seq-1.

    Dimensions `2i` and `2i+1` of a head form a pair that is rotated by the angle
    `t * theta_i` at position t, with `theta_i = base^(-2i / head_dim)`. Both
    tables have shape `[max_seq, 1, head_dim]` (the middle axis broadcasts over
    heads) and are laid out for `apply_rope`: each angle fills its two dimensions,
    and the sine table already carries the signs of the rotation formula.

        cos[t] = [cos a0, cos a0, cos a1, cos a1, ...]
        sin[t] = [-sin a0, sin a0, -sin a1, sin a1, ...]        a_i = t * theta_i

    The angles are computed in float64 and rounded once to `dtype`.
    """
    theta = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angle = torch.arange(max_seq, dtype=torch.float64)[:, None] * theta      # [max_seq, head_dim / 2]
    cos = angle.cos().repeat_interleave(2, dim=-1)
    sin = torch.stack((-angle.sin(), angle.sin()), dim=-1).flatten(-2)
    return (cos[:, None].to(dtype=dtype, device=device),
            sin[:, None].to(dtype=dtype, device=device))


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the dimension pairs of `x` `[..., T, H, head_dim]` by their position's angles.

    The rotation of a pair is `(a, b) -> (a cos - b sin, a sin + b cos)`, which is
    `(a, b) * cos + (b, a) * (-sin, +sin)`: one swap of neighbours and two
    multiply-adds with the tables of `rope_tables` (sliced to the T positions).
    """
    swapped = x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)       # (a, b) -> (b, a)
    return (x * cos).addcmul_(swapped, sin)


def attention_scores(q: Tensor, k: Tensor) -> Tensor:
    """Pre-softmax attention scores `s[t, u] = (q_t . k_u) / sqrt(head_dim)` for `[..., T, head_dim]` inputs."""
    return (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])


def explicit_attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Causal attention written out step by step, for `[B, H, T, head_dim]` inputs.

    Position t attends to positions u <= t only: the scores of later positions are
    set to -inf, so the softmax gives them a weight of exactly 0. Returns the
    attended values `[B, H, T, head_dim]` and the weights `[B, H, T, T]`.
    """
    seq = q.shape[-2]
    future = torch.ones(seq, seq, dtype=torch.bool, device=q.device).triu(diagonal=1)      # True where u > t
    weights = attention_scores(q, k).masked_fill(future, float("-inf")).softmax(dim=-1)
    return weights @ v, weights


class Block(nn.Module):
    """One pre-norm transformer block: causal self-attention, then a SwiGLU MLP."""

    def __init__(self, config: MoteConfig) -> None:
        super().__init__()
        d, h = config.d_model, config.mlp_hidden
        self.n_head = config.n_head
        self.norm_eps = config.norm_eps
        self.n1 = nn.Parameter(torch.empty(d))
        self.wq = nn.Parameter(torch.empty(d, d))
        self.wk = nn.Parameter(torch.empty(d, d))
        self.wv = nn.Parameter(torch.empty(d, d))
        self.wo = nn.Parameter(torch.empty(d, d))
        self.n2 = nn.Parameter(torch.empty(d))
        self.wg = nn.Parameter(torch.empty(h, d))
        self.wu = nn.Parameter(torch.empty(h, d))
        self.wd = nn.Parameter(torch.empty(d, h))

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, explicit: bool = False) -> tuple[Tensor, Tensor | None]:
        """Apply the block to the residual stream `x` `[B, T, d]`.

        `cos` and `sin` are the RoPE tables for the T positions. Returns the new
        stream and, on the explicit path, the attention weights `[B, H, T, T]`.
        """
        batch, seq, d = x.shape
        heads = (batch, seq, self.n_head, d // self.n_head)       # head j owns dims [j * Dh, (j + 1) * Dh)

        a = rms_norm(x, self.n1, self.norm_eps)
        q = apply_rope(F.linear(a, self.wq).view(heads), cos, sin).transpose(1, 2)        # [B, H, T, Dh]
        k = apply_rope(F.linear(a, self.wk).view(heads), cos, sin).transpose(1, 2)
        v = F.linear(a, self.wv).view(heads).transpose(1, 2)
        if explicit:
            o, weights = explicit_attention(q, k, v)
        else:
            o, weights = F.scaled_dot_product_attention(q, k, v, is_causal=True), None
        x = x + F.linear(o.transpose(1, 2).reshape(batch, seq, d), self.wo)

        m = rms_norm(x, self.n2, self.norm_eps)
        x = x + F.linear(F.silu(F.linear(m, self.wg)) * F.linear(m, self.wu), self.wd)
        return x, weights


class MoteModel(nn.Module):
    """The Mote transformer.

    `forward(idx, targets=None)` returns `(logits, loss)`; `forward_with_attention`
    additionally returns the attention weights. The module layout is an
    implementation detail: other code refers to tensors by their canonical names
    through `named_tensors()` and `load_named_tensors()`.
    """

    def __init__(self, config: MoteConfig | dict | None = None, seed: int = 0) -> None:
        super().__init__()
        if config is None:
            config = MoteConfig()
        elif isinstance(config, dict):
            config = MoteConfig.from_dict(config)
        self.config = replace(config)       # a validated private copy
        self.emb = nn.Parameter(torch.empty(self.config.vocab_size, self.config.d_model))
        self.blocks = nn.ModuleList(Block(self.config) for _ in range(self.config.n_layer))
        self.nf = nn.Parameter(torch.empty(self.config.d_model))
        # RoPE tables per (dtype, device), built on first use. They are not buffers on
        # purpose: `model.double()` would only widen float32 values, while a rebuild
        # gives the float64 reference model full-precision tables.
        self._rope_cache: dict[tuple[torch.dtype, torch.device], tuple[Tensor, Tensor]] = {}
        self.init_weights(seed)
        self._rope_tables(self.emb)

    @torch.no_grad()
    def init_weights(self, seed: int) -> None:
        """(Re)initialise all tensors as SPEC 6.1 prescribes, reproducibly from `seed`.

        Matrices are N(0, 0.02^2), except the two that write into the residual stream
        (`wo`, `wd`), which are N(0, (0.02 / sqrt(2 * n_layer))^2) so that the stream's
        variance does not grow with depth at the start of training. Gains are 1.
        Values are drawn in float64 and then rounded, which keeps a seed's weights
        independent of the vectorised float32 sampler of the machine at hand.
        """
        generator = torch.Generator().manual_seed(seed)
        residual_std = INIT_STD / math.sqrt(2 * self.config.n_layer)
        for name, tensor in self.named_tensors().items():
            if tensor.dim() == 1:
                tensor.fill_(1.0)
            else:
                std = residual_std if name.endswith((".wo", ".wd")) else INIT_STD
                tensor.copy_(torch.randn(tensor.shape, generator=generator, dtype=torch.float64) * std)

    def named_tensors(self) -> dict[str, nn.Parameter]:
        """The parameters under their canonical names, in canonical order (SPEC 6.1).

        The values are the live parameters (no copies): read `.grad` from them, or
        `.detach().clone()` them for a snapshot.
        """
        tensors = {"emb": self.emb}
        for layer, block in enumerate(self.blocks):
            for name in BLOCK_TENSORS:
                tensors[f"b{layer}.{name}"] = getattr(block, name)
        tensors["nf"] = self.nf
        return tensors

    @torch.no_grad()
    def load_named_tensors(self, tensors: Mapping[str, object]) -> None:
        """Copy values into the parameters from a mapping of canonical name to array or tensor.

        The mapping must contain exactly the canonical names with the right shapes
        (any order, any float dtype); nothing is modified if it does not.
        """
        own = self.named_tensors()
        missing = [name for name in own if name not in tensors]
        unexpected = [name for name in tensors if name not in own]
        if missing or unexpected:
            raise KeyError(f"tensor names do not match the model: missing {missing}, unexpected {unexpected}")
        values = {name: torch.as_tensor(tensors[name]) for name in own}
        for name, param in own.items():
            if values[name].shape != param.shape:
                raise ValueError(f"{name}: expected shape {tuple(param.shape)}, got {tuple(values[name].shape)}")
        for name, param in own.items():
            param.copy_(values[name])

    def num_params(self) -> int:
        """Number of scalar parameters (the tied embedding counts once)."""
        return sum(p.numel() for p in self.parameters())

    def configure_optimizer(self, lr: float, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
                            weight_decay: float = 0.1) -> torch.optim.AdamW:
        """AdamW as specified in SPEC 6.3: decoupled weight decay on the 2-D tensors only.

        Matrices (including the embedding) are decayed; the RMSNorm gains are not.
        `fused=True` selects PyTorch's single-pass implementation of the same update,
        which on CPU is several times faster than the default tensor-by-tensor loop.
        """
        matrices = [p for p in self.parameters() if p.dim() == 2]
        gains = [p for p in self.parameters() if p.dim() != 2]
        groups = [
            {"params": matrices, "weight_decay": weight_decay},
            {"params": gains, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=True)

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Run the model on token ids `idx` `[B, T]` (fast attention path).

        Returns `(logits, loss)`: logits `[B, T, V]` predict the token after each
        position, and `loss` is the mean cross-entropy over the supervised positions
        of `targets` `[B, T]`, or None without targets. A negative target (-1 in the
        SPEC, `IGNORE_INDEX` in PyTorch code) marks a position as unsupervised; with
        no supervised position at all the loss is NaN.
        """
        logits, loss, _ = self._run(idx, targets, explicit=False)
        return logits, loss

    def forward_with_attention(self, idx: Tensor,
                               targets: Tensor | None = None) -> tuple[Tensor, Tensor | None, list[Tensor]]:
        """Like `forward`, but through the explicit attention path.

        Returns `(logits, loss, attention)` where `attention[l]` `[B, H, T, T]` holds
        the weights of layer l: entry `[b, h, t, u]` is how much position t attends to
        position u (rows sum to 1, zero for u > t).
        """
        return self._run(idx, targets, explicit=True)

    def _run(self, idx: Tensor, targets: Tensor | None, explicit: bool) -> tuple[Tensor, Tensor | None, list[Tensor]]:
        if idx.dim() != 2:
            raise ValueError(f"idx must have shape [B, T], got {tuple(idx.shape)}")
        seq = idx.shape[1]
        if seq > self.config.max_seq:
            raise ValueError(f"sequence length {seq} exceeds max_seq={self.config.max_seq}")
        x = F.embedding(idx, self.emb)                                      # [B, T, d]
        cos, sin = (table[:seq] for table in self._rope_tables(x))
        attention = []
        for block in self.blocks:
            x, weights = block(x, cos, sin, explicit)
            if explicit:
                attention.append(weights)
        logits = F.linear(rms_norm(x, self.nf, self.config.norm_eps), self.emb)       # tied output layer
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), to_torch_targets(targets).reshape(-1),
                                   ignore_index=IGNORE_INDEX)
        return logits, loss, attention

    def _rope_tables(self, like: Tensor) -> tuple[Tensor, Tensor]:
        """The RoPE tables for all `max_seq` positions, in the dtype and on the device of `like`."""
        key = (like.dtype, like.device)
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_tables(self.config.max_seq, self.config.head_dim, self.config.rope_base,
                                                dtype=like.dtype, device=like.device)
        return self._rope_cache[key]
