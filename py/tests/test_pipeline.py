"""Trainer, evaluator and export, end to end on a tiny model: a few steps, one worker."""

from __future__ import annotations

import json
import signal

import torch

from mote import export, train
from mote.checkpoint import load_checkpoint
from mote.curriculum import core
from mote.evaluate import evaluate, greedy_raw
from mote.model import MoteConfig, MoteModel
from mote.tokenizer import Tokenizer

TINY = "d_model=16,n_layer=1,n_head=2,mlp_hidden=32"


def test_train_evaluate_export(tmp_path, monkeypatch):
    threads, handlers = torch.get_num_threads(), [signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)]
    run = tmp_path / "run"
    train.main(["--out", str(run), "--max-steps", "4", "--workers", "1", "--config", TINY,
                "--skills", "chat.greet,tool.dice", "--eval-per-skill", "2", "--final-eval-per-skill", "2",
                "--batch-tokens", "512"])
    torch.set_num_threads(threads)
    for number, handler in zip((signal.SIGTERM, signal.SIGINT), handlers):
        signal.signal(number, handler)
    # The full checker has its own test; a short run of it is enough here.
    check = export.check_all
    monkeypatch.setattr(export, "check_all", lambda n: check(n=20))

    config, vocab, tensors, meta = load_checkpoint(run / "model.mote")
    assert meta["steps"] == 4 and meta["skills"] == 2
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert any("loss" in r for r in records) and "eval" in records[-1]

    web = tmp_path / "web"
    export.main([str(run), "--web", str(web), "--per-skill", "1"])
    assert json.loads((web / "model" / "mote.json").read_text())["format"] == "mote-ckpt-b64"
    exam = json.loads((web / "data" / "evalset.json").read_text())["cases"]
    assert {case["skill"] for case in exam} == set(core.REGISTRY)
    for case in exam:
        assert case["accept"] or case["pattern"], case["skill"]
        assert all(raw.endswith("<eot>") for raw in case["accept"])


def test_greedy_decoding_agrees_with_teacher_forcing():
    """Once a tiny model has memorised a reply, both ways of marking it must say so."""
    tokenizer = Tokenizer()
    model = MoteModel({**MoteConfig().to_dict(), "d_model": 16, "n_layer": 1, "n_head": 2, "mlp_hidden": 32}, seed=3)
    sample = core.Sample("chat.greet", "hi", [("note", "name=Ada"), ("text", "ok.")], [])
    ids, mask = core.encode(sample, tokenizer)
    inputs = torch.tensor([ids[:-1]])
    targets = torch.tensor([[t if m else -100 for t, m in zip(ids[1:], mask[1:])]])
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-2)
    for _ in range(200):
        optimizer.zero_grad()
        model(inputs, targets)[1].backward()
        optimizer.step()

    assert greedy_raw(model, sample, tokenizer) == "<note>name=Ada</note>ok.<eot>"
    other = core.Sample("chat.greet", "hi", [("text", "no.")], [])
    assert evaluate(model, [sample, other], tokenizer) == [True, False]
