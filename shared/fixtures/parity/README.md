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
than 1e-5 from `logits.bin` (the logits reach about +-4) and from the loss (about
5.27, where neighbouring float32 values are already 5e-7 apart), and by less than
1e-6 from `attention.bin` and `grads.mote`. For `after_adamw.mote` see its
paragraph.

**Conventions.** Arrays are flattened in row-major order (the last index varies
fastest). The `.bin` files are raw little-endian float32 values without a header.
B = 3 is the batch size, T = 24 the sequence length, V = 113 the vocabulary size,
L = 2 the number of layers and H = 2 the number of heads.

## The model

`tiny.mote` is a checkpoint (SPEC section 7, dtype `f32`) of a small model with
random weights: vocab_size=113 (the real vocabulary of `shared/vocab.json`),
d_model=32, n_layer=2, n_head=2, mlp_hidden=48, max_seq=64, rope_base=10000,
norm_eps=1e-5; 21,184 parameters. It is deliberately not a standard
initialisation: all matrices are 8 times larger than SPEC 6.1 prescribes and
the RMSNorm gains are drawn from N(1, 0.2^2). That takes attention far from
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
means "no loss at this position". 29 of the 72 targets are ignored, in the three
patterns that real training batches have: the first 10 positions of row 0 (a
prompt), eight scattered positions of row 1 (injected tool results) and the last
11 positions of row 2 (padding; the inputs there are `<pad>`). Token ids 0 and
V-1 both occur as inputs and as supervised targets. `loss` is the mean
cross-entropy over the `count` = 43 supervised positions. `adamw` holds the
hyper-parameters of the optimizer test below and `losses` the loss before each of
its 3 steps (`losses[0]` equals `loss`).

`logits.bin` holds the logits of the forward pass on `idx`: float32, B*T*V =
8136 values, layout `[B][T][V]`, so the logit of token v after position t of
row b is value `(b*T + t)*V + v`. Positions with an ignored target are included.

`attention.bin` holds the attention weights of every layer in that forward pass:
float32, L*B*H*T*T = 6912 values, layout `[layer][B][head][T][T]`. The value
at `[l][b][h][t][u]` is the weight with which position t (the query) attends to
position u (the source). Each row over u sums to 1, and entries with u > t are
exactly 0.

`grads.mote` is a file in checkpoint format (dtype `f32`) whose tensors are the
gradients of `loss` with respect to each parameter of `tiny.mote`, under the same
canonical names, with the same shapes and order. Its `config` and `vocab` are
those of the model.

`after_adamw.mote` is a checkpoint (dtype `f32`) of the parameters after 3 steps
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
forward pass. `ids` holds 40 token ids, one complete turn:
`<bos><mem></mem><user>what is 2 + 2<mote><call>calc:2+2</call><result>4</result>2+2 = 4.<eot>`.
`logits_last` holds the V logits that predict the token after the last id, and
`logits_at` maps the positions "0", "7" and "23" to the V logits at that position,
that is, the prediction made once `ids[0..p]` have been fed. All of them come
from one full forward pass over the 40 ids with the weights of `tiny.mote`.
