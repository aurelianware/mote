"""Tests for the PyTorch reference model (docs/SPEC.md section 6) and its parity fixtures.

The model is checked against the SPEC rather than against itself: `spec_forward`
and `spec_adamw_step` below transcribe the formulas of SPEC 6.2 and 6.3 with plain
NumPy and Python loops, sharing no code with `mote.model`.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from mote import fixtures
from mote.checkpoint import load_checkpoint
from mote.model import (
    IGNORE_INDEX,
    MoteConfig,
    MoteModel,
    apply_rope,
    attention_scores,
    param_spec,
    rope_tables,
    to_torch_targets,
)

SMALL = MoteConfig(vocab_size=11, d_model=8, n_layer=2, n_head=2, mlp_hidden=12, max_seq=16)
BLOCK_ORDER = ["n1", "wq", "wk", "wv", "wo", "n2", "wg", "wu", "wd"]      # SPEC 6.1, written out


@pytest.fixture(autouse=True, scope="module")
def single_threaded():
    """Run these tests on one thread.

    The models are tiny, so threads cannot help, but they can hurt a lot: PyTorch's
    thread pool busy-waits, and on a machine that is busy with other work every small
    parallel region then stalls. One thread makes the run time independent of the load.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def lively(model: MoteModel, seed: int = 0) -> MoteModel:
    """Scale the matrices up and spread the gains, as the parity fixture does.

    A freshly initialised model is almost linear (uniform attention, SiLU in its flat
    region), which would let many mistakes pass within a tolerance.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for tensor in model.parameters():
            if tensor.dim() == 2:
                tensor.mul_(8.0)
            else:
                tensor.copy_(1.0 + 0.2 * torch.randn(tensor.shape, generator=generator, dtype=torch.float64))
    return model


def random_batch(config: MoteConfig, batch: int, seq: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random ids and targets; roughly a third of the targets are ignored (-1)."""
    generator = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, config.vocab_size, (batch, seq), generator=generator)
    targets = torch.randint(0, config.vocab_size, (batch, seq), generator=generator)
    targets[torch.rand(batch, seq, generator=generator) < 0.35] = -1
    targets[0, 0], targets[-1, -1] = -1, 0          # at least one ignored and one supervised position
    return idx, targets


def spec_forward(tensors: dict, config: MoteConfig, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SPEC 6.2, transcribed line by line in float64. Returns logits [B, T, V] and attention [L, B, H, T, T]."""
    w = {name: np.asarray(value, dtype=np.float64) for name, value in tensors.items()}
    d, n_head = config.d_model, config.n_head
    dh = d // n_head
    batch, seq = idx.shape

    def rmsnorm(x, g):
        return x * g / np.sqrt((x * x).mean(axis=-1, keepdims=True) + config.norm_eps)

    def rope(x, t):
        out = np.empty_like(x)
        for i in range(dh // 2):
            ang = t * config.rope_base ** (-2 * i / dh)
            out[2 * i] = x[2 * i] * math.cos(ang) - x[2 * i + 1] * math.sin(ang)
            out[2 * i + 1] = x[2 * i] * math.sin(ang) + x[2 * i + 1] * math.cos(ang)
        return out

    x = w["emb"][idx]
    attention = np.zeros((config.n_layer, batch, n_head, seq, seq))
    for layer in range(config.n_layer):
        n1, wq, wk, wv, wo, n2, wg, wu, wd = (w[f"b{layer}.{name}"] for name in BLOCK_ORDER)
        a = rmsnorm(x, n1)
        q, k, v = a @ wq.T, a @ wk.T, a @ wv.T
        o = np.zeros_like(x)
        for b in range(batch):
            for j in range(n_head):
                dims = slice(j * dh, (j + 1) * dh)
                qr = [rope(q[b, t, dims], t) for t in range(seq)]
                kr = [rope(k[b, t, dims], t) for t in range(seq)]
                for t in range(seq):
                    s = np.array([qr[t] @ kr[u] for u in range(t + 1)]) / math.sqrt(dh)
                    att = np.exp(s - s.max())
                    att /= att.sum()
                    attention[layer, b, j, t, :t + 1] = att
                    o[b, t, dims] = sum(att[u] * v[b, u, dims] for u in range(t + 1))
        x = x + o @ wo.T
        m = rmsnorm(x, n2)
        gate = m @ wg.T
        x = x + ((gate / (1.0 + np.exp(-gate))) * (m @ wu.T)) @ wd.T
    return rmsnorm(x, w["nf"]) @ w["emb"].T, attention


def spec_loss(logits: np.ndarray, targets: np.ndarray) -> tuple[float, int]:
    """Mean cross-entropy over the positions with target >= 0, and their count."""
    total, count = 0.0, 0
    for row, target in zip(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)):
        if target >= 0:
            total += math.log(np.exp(row - row.max()).sum()) + row.max() - row[target]
            count += 1
    return total / count, count


def spec_adamw_step(p, g, m, v, t, lr, b1, b2, eps, wd):
    """One AdamW step exactly as written in SPEC 6.3 (t is 1-based)."""
    if p.ndim == 2:
        p = p - lr * wd * p
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    p = p - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return p, m, v


def numpy_tensors(model: MoteModel) -> dict[str, np.ndarray]:
    return {name: tensor.detach().numpy().copy() for name, tensor in model.named_tensors().items()}


# --------------------------------------------------------------------------- config and parameters

def test_default_config_is_the_shipped_model():
    assert MoteConfig().to_dict() == {
        "vocab_size": 113, "d_model": 128, "n_layer": 6, "n_head": 4, "mlp_hidden": 352,
        "max_seq": 512, "rope_base": 10000.0, "norm_eps": 1e-5,
    }
    assert MoteConfig().head_dim == 32


def test_config_dict_round_trip_and_validation():
    config = MoteConfig(vocab_size=7, d_model=12, n_layer=3, n_head=3, mlp_hidden=5, max_seq=9,
                        rope_base=500.0, norm_eps=1e-6)
    assert MoteConfig.from_dict(config.to_dict()) == config
    assert MoteConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    # A header written by JavaScript has `"rope_base":10000`, an integer.
    from_js = MoteConfig.from_dict({**MoteConfig().to_dict(), "rope_base": 10000})
    assert from_js == MoteConfig() and isinstance(from_js.rope_base, float)
    assert MoteConfig.from_dict({"n_layer": 2}) == MoteConfig(n_layer=2)        # missing keys take the defaults

    with pytest.raises(ValueError, match="unknown config keys"):
        MoteConfig.from_dict({"n_layers": 2})
    with pytest.raises(ValueError, match="must be even"):                       # d_model / n_head = 3
        MoteConfig(d_model=12, n_head=4)
    with pytest.raises(ValueError, match="not divisible"):
        MoteConfig(d_model=10, n_head=4)
    with pytest.raises(ValueError, match="must be positive"):
        MoteConfig(n_layer=0)
    with pytest.raises(TypeError, match="must be an integer"):
        MoteConfig(d_model=128.0)


def test_shipped_model_shapes_and_parameter_count():
    model = MoteModel()
    spec = param_spec(model.config)
    assert len(spec) == 1 + 9 * 6 + 1
    assert spec[0] == ("emb", (113, 128)) and spec[-1] == ("nf", (128,))
    assert dict(spec[1:10]) == {
        "b0.n1": (128,), "b0.wq": (128, 128), "b0.wk": (128, 128), "b0.wv": (128, 128), "b0.wo": (128, 128),
        "b0.n2": (128,), "b0.wg": (352, 128), "b0.wu": (352, 128), "b0.wd": (128, 352),
    }
    assert [(name, tuple(tensor.shape)) for name, tensor in model.named_tensors().items()] == spec
    assert sum(math.prod(shape) for _, shape in spec) == 1_220_352
    assert model.num_params() == 1_220_352

    idx = torch.zeros(2, 5, dtype=torch.long)
    logits, loss = model(idx)
    assert logits.shape == (2, 5, 113) and logits.dtype == torch.float32 and loss is None


def test_tensors_are_in_canonical_order():
    model = MoteModel(SMALL)
    expected = ["emb"] + [f"b{layer}.{name}" for layer in range(2) for name in BLOCK_ORDER] + ["nf"]
    assert list(model.named_tensors()) == expected
    assert [name for name, _ in param_spec(SMALL)] == expected
    # The dict exposes the live parameters, each exactly once.
    assert {id(tensor) for tensor in model.named_tensors().values()} == {id(tensor) for tensor in model.parameters()}
    assert len(expected) == len(list(model.parameters()))


def test_initialisation_follows_the_spec_and_the_seed():
    model = MoteModel(seed=7)
    residual_std = 0.02 / math.sqrt(2 * 6)
    for name, tensor in model.named_tensors().items():
        if tensor.dim() == 1:
            assert torch.equal(tensor, torch.ones_like(tensor)), name
        else:
            expected = residual_std if name.endswith((".wo", ".wd")) else 0.02
            assert tensor.std().item() == pytest.approx(expected, rel=0.05), name
            assert abs(tensor.mean().item()) < 0.1 * expected, name

    same, other = MoteModel(seed=7), MoteModel(seed=8)
    for name, tensor in model.named_tensors().items():
        assert torch.equal(tensor, same.named_tensors()[name]), name
    assert not torch.equal(model.emb, other.emb)


def test_load_named_tensors():
    source, target = lively(MoteModel(SMALL, seed=1)), MoteModel(SMALL, seed=2)
    tensors = numpy_tensors(source)
    target.load_named_tensors(dict(reversed(list(tensors.items()))))            # any order, NumPy arrays
    idx, _ = random_batch(SMALL, 2, 6)
    assert torch.equal(target(idx)[0], source(idx)[0])

    before = numpy_tensors(target)
    with pytest.raises(KeyError, match="missing \\['nf'\\]"):
        target.load_named_tensors({name: value for name, value in tensors.items() if name != "nf"})
    with pytest.raises(KeyError, match="unexpected \\['extra'\\]"):
        target.load_named_tensors({**tensors, "extra": np.zeros(3)})
    with pytest.raises(ValueError, match="b1.wd: expected shape \\(8, 12\\)"):
        target.load_named_tensors({**tensors, "b1.wd": np.zeros((12, 8))})
    for name, value in numpy_tensors(target).items():                           # a failed load changes nothing
        assert np.array_equal(value, before[name]), name


# --------------------------------------------------------------------------- forward pass

THREE_HEADS = MoteConfig(vocab_size=9, d_model=12, n_layer=3, n_head=3, mlp_hidden=7, max_seq=8)


@pytest.mark.parametrize("config", [SMALL, THREE_HEADS], ids=["small", "three-heads"])
def test_forward_matches_the_spec_formulas(config):
    model = lively(MoteModel(config, seed=3)).double()
    idx, targets = random_batch(config, 2, 7, seed=4)
    expected_logits, expected_attention = spec_forward(numpy_tensors(model), config, idx.numpy())
    expected_loss, _ = spec_loss(expected_logits, targets.numpy())

    with torch.no_grad():
        fast_logits, fast_loss = model(idx, targets)
        logits, loss, attention = model.forward_with_attention(idx, targets)
    assert np.abs(expected_logits).max() > 1.0                                  # not a comparison of tiny numbers
    assert np.abs(logits.numpy() - expected_logits).max() < 1e-11
    assert np.abs(fast_logits.numpy() - expected_logits).max() < 1e-11
    assert np.abs(torch.stack(attention).numpy() - expected_attention).max() < 1e-12
    assert loss.item() == pytest.approx(expected_loss, abs=1e-12)
    assert fast_loss.item() == pytest.approx(expected_loss, abs=1e-12)


def test_fast_and_explicit_attention_paths_agree():
    # float32, as in training. The second model is the shipped architecture at its normal initialisation.
    for model in (lively(MoteModel(fixtures.TINY_CONFIG, seed=5)), MoteModel(seed=5)):
        idx, targets = random_batch(model.config, 3, 40, seed=6)
        fast_logits, fast_loss = model(idx, targets)
        fast_grads = torch.autograd.grad(fast_loss, list(model.parameters()))
        logits, loss, attention = model.forward_with_attention(idx, targets)
        grads = torch.autograd.grad(loss, list(model.parameters()))

        assert (fast_logits - logits).abs().max().item() < 1e-5
        assert abs(fast_loss.item() - loss.item()) < 1e-5
        assert max((a - b).abs().max().item() for a, b in zip(fast_grads, grads)) < 1e-5
        assert len(attention) == model.config.n_layer
        assert all(weights.shape == (3, model.config.n_head, 40, 40) for weights in attention)


def test_attention_weights_are_causal_distributions():
    model = lively(MoteModel(fixtures.TINY_CONFIG, seed=7))
    idx, _ = random_batch(model.config, 2, 20, seed=8)
    with torch.no_grad():
        attention = torch.stack(model.forward_with_attention(idx)[2])            # [L, B, H, T, T]
    assert attention.shape == (2, 2, 2, 20, 20)
    assert torch.allclose(attention.sum(dim=-1), torch.ones(2, 2, 2, 20), atol=1e-6)
    future = torch.ones(20, 20, dtype=torch.bool).triu(diagonal=1)
    assert (attention[..., future] == 0).all()                                   # exactly zero, not merely small
    assert (attention[..., ~future] > 0).all()
    assert attention.max(dim=-1).values[..., 5:].mean() > 2.0 / 20               # and far from uniform


@pytest.mark.parametrize("explicit", [False, True], ids=["fast", "explicit"])
def test_causality_a_future_token_never_changes_earlier_logits(explicit):
    model = lively(MoteModel(fixtures.TINY_CONFIG, seed=9))
    run = (lambda ids: model.forward_with_attention(ids)[0]) if explicit else (lambda ids: model(ids)[0])
    idx, _ = random_batch(model.config, 2, 24, seed=10)
    with torch.no_grad():
        reference = run(idx)
        for position in (1, 11, 23):
            changed = idx.clone()
            changed[0, position] = (changed[0, position] + 1) % model.config.vocab_size
            logits = run(changed)
            assert torch.equal(logits[0, :position], reference[0, :position])    # bit for bit
            assert not torch.equal(logits[0, position:], reference[0, position:])
            assert torch.equal(logits[1], reference[1])                          # rows do not interact
        # Hence a prefix gives the same predictions as the full sequence: what a KV cache relies on.
        assert torch.allclose(run(idx[:, :9]), reference[:, :9], atol=1e-5)


def test_inputs_may_be_views_and_have_limits():
    model = MoteModel(SMALL)
    idx, targets = random_batch(SMALL, 4, 16)
    logits, loss = model(idx[::2, ::2], targets[::2, ::2])                       # non-contiguous views
    expected = model(idx[::2, ::2].contiguous(), targets[::2, ::2].contiguous())
    assert torch.equal(logits, expected[0]) and torch.equal(loss, expected[1])

    assert model(idx)[0].shape == (4, 16, 11)                                    # T == max_seq is fine
    with pytest.raises(ValueError, match="exceeds max_seq=16"):
        model(torch.zeros(1, 17, dtype=torch.long))
    with pytest.raises(ValueError, match=r"shape \[B, T\]"):
        model(torch.zeros(5, dtype=torch.long))


# --------------------------------------------------------------------------- rotary position embedding

def test_rope_tables_hold_the_spec_angles():
    cos, sin = rope_tables(max_seq=7, head_dim=6, base=100.0, dtype=torch.float64)
    assert cos.shape == sin.shape == (7, 1, 6)
    for t in range(7):
        for i in range(3):
            angle = t * 100.0 ** (-2 * i / 6)
            assert cos[t, 0, 2 * i].item() == pytest.approx(math.cos(angle), abs=1e-15)
            assert cos[t, 0, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-15)
            assert sin[t, 0, 2 * i].item() == pytest.approx(-math.sin(angle), abs=1e-15)
            assert sin[t, 0, 2 * i + 1].item() == pytest.approx(math.sin(angle), abs=1e-15)
    # float32 tables are the float64 tables rounded once, not a float32 computation.
    cos32, sin32 = rope_tables(max_seq=7, head_dim=6, base=100.0)
    assert torch.equal(cos32, cos.float()) and torch.equal(sin32, sin.float())


def test_rope_rotates_each_pair_by_its_angle():
    # With head_dim = 2 there is one pair and theta_0 = 1: position t turns (1, 0) into (cos t, sin t).
    cos, sin = rope_tables(max_seq=5, head_dim=2, base=10000.0, dtype=torch.float64)
    x = torch.tensor([1.0, 0.0], dtype=torch.float64).expand(5, 1, 2)
    rotated = apply_rope(x, cos, sin)
    for t in range(5):
        assert rotated[t, 0].tolist() == pytest.approx([math.cos(t), math.sin(t)], abs=1e-15)

    # In general: the SPEC formula for every pair, and lengths are preserved.
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(3, 9, 2, 8, generator=generator, dtype=torch.float64)       # [B, T, H, head_dim]
    cos, sin = rope_tables(max_seq=9, head_dim=8, base=10000.0, dtype=torch.float64)
    rotated = apply_rope(x, cos, sin)
    for t in range(9):
        for i in range(4):
            angle = t * 10000.0 ** (-2 * i / 8)
            a, b = x[..., t, :, 2 * i], x[..., t, :, 2 * i + 1]
            assert torch.allclose(rotated[..., t, :, 2 * i], a * math.cos(angle) - b * math.sin(angle), atol=1e-14)
            assert torch.allclose(rotated[..., t, :, 2 * i + 1], a * math.sin(angle) + b * math.cos(angle), atol=1e-14)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-13)
    assert torch.equal(rotated[:, 0], x[:, 0])                                   # position 0 is not rotated


def test_rope_scores_depend_on_content_and_relative_position_only():
    """Prepending filler positions leaves the scores among the original positions unchanged."""
    head_dim, n_head, seq, shift = 8, 2, 6, 5
    generator = torch.Generator().manual_seed(12)
    q = torch.randn(seq, n_head, head_dim, generator=generator, dtype=torch.float64)     # content vectors, held fixed
    k = torch.randn(seq, n_head, head_dim, generator=generator, dtype=torch.float64)
    filler = torch.randn(2, shift, n_head, head_dim, generator=generator, dtype=torch.float64)
    cos, sin = rope_tables(seq + shift, head_dim, 10000.0, dtype=torch.float64)

    def scores(q_content, k_content):                                           # [T, H, Dh] -> [H, T, T]
        length = q_content.shape[0]
        rotated_q = apply_rope(q_content, cos[:length], sin[:length]).transpose(0, 1)
        rotated_k = apply_rope(k_content, cos[:length], sin[:length]).transpose(0, 1)
        return attention_scores(rotated_q, rotated_k)

    original = scores(q, k)
    shifted = scores(torch.cat((filler[0], q)), torch.cat((filler[1], k)))
    assert torch.allclose(shifted[:, shift:, shift:], original, atol=1e-12)

    # The property is not vacuous: positions do matter. The same content at another
    # distance scores differently, and without the rotation the scores are different too.
    unrotated = attention_scores(q.transpose(0, 1), k.transpose(0, 1))
    assert (original - unrotated)[:, 1:].abs().max() > 0.1
    on_diagonal = (original - unrotated).diagonal(dim1=-2, dim2=-1)             # distance 0: no relative rotation
    assert on_diagonal.abs().max() < 1e-12
    same_content = scores(q[:1].expand(seq, -1, -1), k[:1].expand(seq, -1, -1))  # one (q, k) pair at every position
    for distance in range(1, seq):
        along_diagonal = same_content.diagonal(offset=-distance, dim1=-2, dim2=-1)
        assert torch.allclose(along_diagonal, along_diagonal[..., :1].expand_as(along_diagonal), atol=1e-12)
        assert (along_diagonal[..., 0] - same_content[:, 0, 0]).abs().max() > 1e-3


def test_rope_in_the_model_first_layer_attention_is_shift_invariant():
    """In layer 0 a token's query and key content does not depend on its position.

    So after prepending filler tokens, the attention of the original tokens among
    themselves must be unchanged once it is renormalised over the original positions.
    """
    model = lively(MoteModel(fixtures.TINY_CONFIG, seed=13)).double()
    idx, _ = random_batch(model.config, 2, 12, seed=14)
    shift = 7
    filler = torch.randint(0, model.config.vocab_size, (2, shift), generator=torch.Generator().manual_seed(15))
    with torch.no_grad():
        original = model.forward_with_attention(idx)[2]
        shifted = model.forward_with_attention(torch.cat((filler, idx), dim=1))[2]

    among_original = shifted[0][..., shift:, shift:]
    renormalised = among_original / among_original.sum(dim=-1, keepdim=True)
    assert torch.allclose(renormalised, original[0], atol=1e-12)
    # Deeper layers see contextual content, which the filler does change.
    deeper = shifted[1][..., shift:, shift:]
    assert not torch.allclose(deeper / deeper.sum(dim=-1, keepdim=True), original[1], atol=1e-3)


# --------------------------------------------------------------------------- loss and gradients

def test_loss_ignores_negative_targets():
    model = lively(MoteModel(SMALL, seed=16)).double()
    idx, targets = random_batch(SMALL, 3, 10, seed=17)
    supervised = targets >= 0
    assert 0 < supervised.sum() < targets.numel()

    logits, loss = model(idx, targets)
    expected, count = spec_loss(logits.detach().numpy(), targets.numpy())
    assert count == supervised.sum().item()
    assert loss.item() == pytest.approx(expected, abs=1e-12)

    # -1 (SPEC, fixtures, JS), -100 (PyTorch) and any other negative value mean the same thing.
    for marker in (IGNORE_INDEX, -7):
        assert model(idx, targets.masked_fill(~supervised, marker))[1].item() == loss.item()
    assert model(idx, targets.to(torch.int32))[1].item() == loss.item()
    converted = to_torch_targets(targets.tolist())
    assert converted.dtype == torch.long
    assert torch.equal(converted, targets.masked_fill(~supervised, IGNORE_INDEX))
    assert targets.min().item() == -1                                            # the caller's tensor is left alone

    # Ignored positions contribute no gradient; every supervised position does.
    logits, loss = model(idx, targets)
    (logit_grad,) = torch.autograd.grad(loss, logits)
    assert (logit_grad[~supervised] == 0).all()
    assert (logit_grad[supervised].abs().sum(dim=-1) > 0).all()

    # The mean is taken over the supervised positions only: ignoring one more changes the loss.
    fewer = targets.clone()
    fewer[supervised.nonzero()[0].tolist()[0], supervised.nonzero()[0].tolist()[1]] = -1
    expected_fewer, _ = spec_loss(logits.detach().numpy(), fewer.numpy())
    assert model(idx, fewer)[1].item() == pytest.approx(expected_fewer, abs=1e-12)
    assert abs(expected_fewer - expected) > 1e-6

    assert math.isnan(model(idx, torch.full_like(targets, -1))[1].item())        # nothing to average


@pytest.mark.parametrize("explicit", [False, True], ids=["fast", "explicit"])
def test_gradcheck_of_the_whole_model(explicit):
    """Analytic gradients of the loss and of the logits match finite differences, for every parameter."""
    config = MoteConfig(vocab_size=5, d_model=8, n_layer=2, n_head=2, mlp_hidden=6, max_seq=8)
    model = lively(MoteModel(config, seed=18)).double()
    idx, targets = random_batch(config, 2, 5, seed=19)
    probe = torch.randn(2, 5, 5, generator=torch.Generator().manual_seed(20), dtype=torch.float64)
    parameters = tuple(model.parameters())
    assert sum(p.numel() for p in parameters) == 880

    def outputs(*_):        # gradcheck perturbs the parameters in place; the model reads them
        logits, loss = model.forward_with_attention(idx, targets)[:2] if explicit else model(idx, targets)
        return loss, (logits * probe).sum()

    assert torch.autograd.gradcheck(outputs, parameters, eps=1e-6, atol=1e-7, rtol=1e-5)


def test_optimizer_decays_matrices_only_and_follows_the_spec():
    model = lively(MoteModel(SMALL, seed=21)).double()
    optimizer = model.configure_optimizer(lr=3e-3)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["betas"] == (0.9, 0.95) and optimizer.defaults["eps"] == 1e-8
    decayed, plain = optimizer.param_groups
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    assert all(group["lr"] == 3e-3 for group in optimizer.param_groups)
    assert {id(p) for p in decayed["params"]} == {id(p) for p in model.parameters() if p.dim() == 2}
    assert {id(p) for p in plain["params"]} == {id(p) for p in model.parameters() if p.dim() == 1}
    assert any(p is model.emb for p in decayed["params"])                        # the embedding is a matrix

    # Three steps with arbitrary gradients against the SPEC 6.3 formulas.
    hyper = dict(lr=2e-3, b1=0.8, b2=0.9, eps=1e-6, wd=0.3)
    optimizer = model.configure_optimizer(hyper["lr"], betas=(hyper["b1"], hyper["b2"]), eps=hyper["eps"],
                                          weight_decay=hyper["wd"])
    state = {name: (value, np.zeros_like(value), np.zeros_like(value)) for name, value in numpy_tensors(model).items()}
    generator = torch.Generator().manual_seed(22)
    for step in (1, 2, 3):
        for name, tensor in model.named_tensors().items():
            tensor.grad = torch.randn(tensor.shape, generator=generator, dtype=torch.float64) * 10.0 ** (step - 3)
            state[name] = spec_adamw_step(*state[name][:1], tensor.grad.numpy(), *state[name][1:], step, **hyper)
        optimizer.step()
    for name, tensor in model.named_tensors().items():
        assert np.abs(tensor.detach().numpy() - state[name][0]).max() < 1e-14, name


# --------------------------------------------------------------------------- parity fixtures

@pytest.fixture(scope="module")
def case() -> dict:
    return json.loads((fixtures.PARITY_DIR / "case.json").read_text())


def fixture_model(dtype=torch.float32) -> MoteModel:
    config, _, tensors, _ = load_checkpoint(fixtures.PARITY_DIR / "tiny.mote")
    model = MoteModel(MoteConfig.from_dict(config)).to(dtype)
    model.load_named_tensors(tensors)
    return model


def read_f32(name: str, shape: tuple[int, ...]) -> torch.Tensor:
    data = np.fromfile(fixtures.PARITY_DIR / name, dtype="<f4")
    assert data.size == math.prod(shape)
    return torch.from_numpy(data.reshape(shape).astype(np.float64))


def test_fixtures_are_reproducible(tmp_path):
    written = fixtures.generate(tmp_path)
    assert sorted(path.name for path in written) == sorted(fixtures.FILES)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(fixtures.FILES)
    assert sorted(path.name for path in fixtures.PARITY_DIR.iterdir()) == sorted(fixtures.FILES)
    for name in fixtures.FILES:
        assert (tmp_path / name).read_bytes() == (fixtures.PARITY_DIR / name).read_bytes(), name


def test_fixture_case_is_as_documented(case):
    batch, seq, vocab_size = 3, 24, 113
    assert (case["B"], case["T"]) == (batch, seq)
    idx = np.array(case["idx"]).reshape(batch, seq)
    targets = np.array(case["targets"]).reshape(batch, seq)
    assert idx.min() == 0 and idx.max() == vocab_size - 1
    assert targets.min() == -1 and targets.max() == vocab_size - 1 and (targets == 0).any()

    ignored = targets < 0
    assert case["count"] == (~ignored).sum() == 43
    assert 0.35 < ignored.mean() < 0.45                                          # "roughly 40%"
    assert ignored[0, :10].all() and not ignored[0, 10:].any()                   # a whole prefix
    assert ignored[2, 13:].all() and not ignored[2, :13].any() and (idx[2, 13:] == 0).all()
    assert ignored[1].sum() == 8

    assert case["adamw"] == {"lr": 0.001, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "steps": 3}
    assert len(case["losses"]) == 3 and case["losses"][0] == case["loss"]
    assert case["losses"][0] > case["losses"][1] > case["losses"][2]             # the steps go downhill
    for value in (case["loss"], *case["losses"]):
        assert float(np.float32(value)) == pytest.approx(value, rel=1e-7)        # float32 values


def test_fixture_references_follow_the_spec_formulas(case):
    """The stored references equal the NumPy transcription of the SPEC, up to their float32 rounding."""
    config, _, tensors, _ = load_checkpoint(fixtures.PARITY_DIR / "tiny.mote")
    config = MoteConfig.from_dict(config)
    idx = np.array(case["idx"]).reshape(3, 24)
    targets = np.array(case["targets"]).reshape(3, 24)
    logits, attention = spec_forward(tensors, config, idx)
    loss, count = spec_loss(logits, targets)

    assert np.abs(read_f32("logits.bin", (3, 24, 113)).numpy() - logits).max() < 5e-7
    assert np.abs(read_f32("attention.bin", (2, 3, 2, 24, 24)).numpy() - attention).max() < 1e-7
    assert case["loss"] == pytest.approx(loss, abs=5e-7) and case["count"] == count

    # AdamW: gradients from autograd in float64, the update from the SPEC formula.
    hyper = case["adamw"]
    model = fixture_model(torch.float64)
    state = {name: (value.astype(np.float64), 0.0, 0.0) for name, value in tensors.items()}
    for step in range(1, hyper["steps"] + 1):
        model.load_named_tensors({name: values[0] for name, values in state.items()})
        loss = model(torch.from_numpy(idx), torch.from_numpy(targets))[1]
        grads = torch.autograd.grad(loss, list(model.named_tensors().values()))
        assert loss.item() == pytest.approx(case["losses"][step - 1], abs=5e-7)
        for (name, values), grad in zip(state.items(), grads):
            state[name] = spec_adamw_step(values[0], grad.numpy(), values[1], values[2], step, hyper["lr"],
                                          hyper["beta1"], hyper["beta2"], hyper["eps"], hyper["weight_decay"])
    after = load_checkpoint(fixtures.PARITY_DIR / "after_adamw.mote")[2]
    assert list(after) == list(tensors)
    for name, values in state.items():
        assert np.abs(after[name] - values[0]).max() < 2e-7, name


def test_float32_model_reproduces_the_fixtures_within_the_documented_tolerances(case):
    """The README of the fixture folder quotes these bounds as guidance for other implementations."""
    idx = torch.tensor(case["idx"]).reshape(3, 24)
    targets = torch.tensor(case["targets"]).reshape(3, 24)
    expected_logits = read_f32("logits.bin", (3, 24, 113))
    expected_attention = read_f32("attention.bin", (2, 3, 2, 24, 24))
    expected_grads = load_checkpoint(fixtures.PARITY_DIR / "grads.mote")[2]
    assert 3.5 < expected_logits.abs().max() < 4.5

    model = fixture_model()
    assert list(expected_grads) == list(model.named_tensors())
    for explicit in (False, True):
        if explicit:
            logits, loss, attention = model.forward_with_attention(idx, targets)
        else:
            logits, loss = model(idx, targets)
        grads = torch.autograd.grad(loss, list(model.named_tensors().values()))
        assert (logits.double() - expected_logits).abs().max().item() < 1e-5
        assert abs(loss.item() - case["loss"]) < 1e-5
        for (name, tensor), grad in zip(model.named_tensors().items(), grads):
            assert tensor.shape == expected_grads[name].shape
            assert (grad - torch.from_numpy(expected_grads[name])).abs().max().item() < 1e-6, name
        if explicit:
            assert (torch.stack(attention).double() - expected_attention).abs().max().item() < 1e-6

    # Three AdamW steps in float32: loose on the worst entry, tight on average (see the README).
    start = torch.cat([tensor.detach().flatten() for tensor in model.named_tensors().values()])
    losses = fixtures.adamw_steps(model, idx, targets)
    after = load_checkpoint(fixtures.PARITY_DIR / "after_adamw.mote")[2]
    result = torch.cat([tensor.detach().flatten() for tensor in model.named_tensors().values()])
    expected = torch.cat([torch.from_numpy(value).flatten() for value in after.values()])
    deviation = (result - expected).abs()
    assert deviation.max().item() < 1e-5 and deviation.mean().item() < 1e-6
    assert losses == pytest.approx(case["losses"], abs=1e-5)
    moved = (expected - start).abs()
    assert moved.max().item() < 0.0035 and moved.median().item() > 0.0025         # "about 0.003"


def test_fixture_session_matches_a_full_forward_pass():
    session = json.loads((fixtures.PARITY_DIR / "session.json").read_text())
    vocab = fixtures.load_vocab()
    ids = session["ids"]
    assert len(ids) == 40
    turn = "<bos><mem></mem><user>what is 2 + 2<mote><call>calc:2+2</call><result>4</result>2+2 = 4.<eot>"
    assert "".join(vocab[i] for i in ids) == turn
    assert list(session["logits_at"]) == ["0", "7", "23"]

    model = fixture_model()
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0][0]
        assert len(session["logits_last"]) == 113
        assert (logits[-1] - torch.tensor(session["logits_last"])).abs().max().item() < 1e-5
        for position, expected in session["logits_at"].items():
            assert len(expected) == 113
            assert (logits[int(position)] - torch.tensor(expected)).abs().max().item() < 1e-5
            # Feeding only ids[0..p] gives the same prediction: the property incremental decoding relies on.
            prefix = model(torch.tensor([ids[:int(position) + 1]]))[0][0, -1]
            assert (prefix - torch.tensor(expected)).abs().max().item() < 1e-5


def test_fixture_gradients_and_attention_are_well_formed():
    attention = read_f32("attention.bin", (2, 3, 2, 24, 24))
    assert (attention.sum(dim=-1) - 1).abs().max().item() < 1e-6
    assert (attention[..., torch.ones(24, 24, dtype=torch.bool).triu(diagonal=1)] == 0).all()

    config, vocab, grads, _ = load_checkpoint(fixtures.PARITY_DIR / "grads.mote")
    assert config == fixtures.TINY_CONFIG.to_dict() and vocab == fixtures.load_vocab()
    assert [(name, value.shape) for name, value in grads.items()] == param_spec(fixtures.TINY_CONFIG)
    assert all(np.abs(value).max() > 1e-3 for value in grads.values())           # no tensor is left without gradient
