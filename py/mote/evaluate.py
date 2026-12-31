"""Exact-match accuracy, measured the way the browser exam measures it.

A sample passes when greedy decoding with the runtime's constraints (SPEC 3.1) would
produce one of the acceptable outputs. For a fixed target that is true exactly when,
with the target teacher-forced, the best *allowed* token at every position the model
has to write is the target token, so one forward pass per candidate decides it.
Generative skills (those with a ``pattern``) are decoded token by token instead.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence

import torch

from .curriculum import core
from .model import MoteModel
from .tokenizer import (
    CALL, END_CALL, END_NOTE, END_THINK, EOT, NOTE, PAD, THINK, Tokenizer, build_context,
)
from .memory import serialize

FIRST_CHAR = 17  # ids below are special tokens
_CLOSERS = {THINK: END_THINK, CALL: END_CALL, NOTE: END_NOTE}


def allowed_mask(open_span: int | None, vocab_size: int) -> torch.Tensor:
    """The tokens the runtime lets the model write: at top level, or inside a span."""
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[FIRST_CHAR:] = True
    if open_span is None:
        mask[[THINK, CALL, NOTE, EOT]] = True
    else:
        mask[_CLOSERS[open_span]] = True
    return mask


def _masks(vocab_size: int) -> dict[int | None, torch.Tensor]:
    return {span: allowed_mask(span, vocab_size) for span in (None, THINK, CALL, NOTE)}


def _candidates(sample: core.Sample, tokenizer: Tokenizer) -> list[tuple[list[int], list[int]]]:
    return [core.encode(dataclasses.replace(sample, segments=segments), tokenizer)
            for segments in (sample.accept or [sample.segments])]


@torch.no_grad()
def _forced_matches(model: MoteModel, sequences: list[tuple[list[int], list[int]]], batch_tokens: int) -> list[bool]:
    masks = _masks(model.config.vocab_size)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]))
    result = [False] * len(sequences)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end + 1 - start) * len(sequences[order[end]][0]) <= batch_tokens:
            end += 1
        chunk = order[start:end]
        width = len(sequences[chunk[-1]][0])
        idx = torch.full((len(chunk), width), PAD, dtype=torch.long)
        for row, i in enumerate(chunk):
            idx[row, : len(sequences[i][0])] = torch.tensor(sequences[i][0])
        logits = model(idx)[0]
        for row, i in enumerate(chunk):
            ids, supervised = sequences[i]
            span, ok = None, True
            for t, token in enumerate(ids):
                if supervised[t]:
                    scores = logits[row, t - 1].masked_fill(~masks[span], float("-inf"))
                    if int(scores.argmax()) != token:
                        ok = False
                        break
                if token in _CLOSERS:
                    span = token
                elif span is not None and token == _CLOSERS[span]:
                    span = None
            result[i] = ok
        start = end
    return result


@torch.no_grad()
def greedy_raw(model: MoteModel, sample: core.Sample, tokenizer: Tokenizer, max_new: int = 320) -> str:
    """Constrained greedy decoding; tool calls are answered from the sample's own results."""
    masks = _masks(model.config.vocab_size)
    results = [content for kind, content in sample.segments if kind == "result"]
    ids = build_context(tokenizer, serialize(sample.mem), sample.user, sample.calc, sample.effort)
    prompt_length = len(ids)
    span, written = None, 0
    text: list[str] = []
    while written < max_new and len(ids) < model.config.max_seq:
        logits = model(torch.tensor([ids]))[0][0, -1]
        token = int(logits.masked_fill(~masks[span], float("-inf")).argmax())
        ids.append(token)
        written += 1
        text.append(tokenizer.token(token))
        if token == EOT:
            break
        if token in _CLOSERS:
            span = token
        elif span is not None and token == _CLOSERS[span]:
            span = None
            if token == END_CALL:
                if not results:
                    break
                result = results.pop(0)
                ids += [tokenizer.id("<result>"), *tokenizer.encode_text(result), tokenizer.id("</result>")]
                text.append(f"<result>{result}</result>")
    assert len(ids) > prompt_length
    return "".join(text)


def evaluate(model: MoteModel, samples: Sequence[core.Sample], tokenizer: Tokenizer,
             batch_tokens: int = 4096) -> list[bool]:
    """Pass or fail for every sample."""
    was_training = model.training
    model.eval()
    passed = [False] * len(samples)
    sequences, owners = [], []
    for i, sample in enumerate(samples):
        if sample.pattern:
            passed[i] = re.fullmatch(sample.pattern, greedy_raw(model, sample, tokenizer)) is not None
            continue
        for candidate in _candidates(sample, tokenizer):
            sequences.append(candidate)
            owners.append(i)
    for owner, ok in zip(owners, _forced_matches(model, sequences, batch_tokens)):
        passed[owner] = passed[owner] or ok
    model.train(was_training)
    return passed
