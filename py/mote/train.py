"""Train Mote from scratch on the curriculum, using every CPU core.

    python -m mote.train --out runs/mote --minutes 90

Data parallelism: each worker is a single-threaded process with its own copy of the
model. Every step the workers add up their gradients (and their loss statistics) over
a local socket and all apply the same update, so the copies never drift apart. On a
CPU this beats one multi-threaded process by a wide margin.

The learning rate follows wall-clock time: a short linear warm-up, then a cosine
decay that ends when ``--minutes`` are up. The curriculum is adaptive: every few minutes
the model answers a small probe set (drawn like training data), and the skills it still
gets wrong are sampled more often, mastered ones less.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import signal
import socket
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from .checkpoint import save_checkpoint
from .curriculum import core
from .evaluate import evaluate
from .model import MoteConfig, MoteModel
from .tokenizer import PAD, Tokenizer

IGNORE = -100
EMA_DECAY = 0.999
STATS_EVERY = 50  # steps between curriculum updates
POOL_SAMPLES = 800  # samples drawn at a time, sorted by length into batches


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--out", required=True, help="run directory, e.g. runs/mote")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps and schedule over steps")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--batch-tokens", type=int, default=6144, help="padded tokens per step, over all workers")
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--peak-lr", type=float, default=3e-3, help="AdamW learning rate")
    p.add_argument("--muon-lr", type=float, default=2e-2, help="Muon learning rate for the hidden matrices")
    p.add_argument("--init", default="", help="ckpt.pt to warm-start the weights from")
    p.add_argument("--skills", default="", help="comma-separated skill name prefixes (default: all)")
    p.add_argument("--config", default="", help="model overrides, e.g. d_model=64,n_layer=2")
    p.add_argument("--no-adaptive", action="store_true")
    p.add_argument("--probe-every-min", type=float, default=3.0, help="how often to re-steer the curriculum")
    p.add_argument("--probe-per-skill", type=int, default=10)
    p.add_argument("--eval-every-min", type=float, default=10.0)
    p.add_argument("--eval-per-skill", type=int, default=8)
    p.add_argument("--final-eval-per-skill", type=int, default=40)
    p.add_argument("--ckpt-every-min", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def model_config(overrides: str) -> MoteConfig:
    values = MoteConfig().to_dict()
    for item in filter(None, overrides.split(",")):
        key, _, value = item.partition("=")
        if key not in values:
            raise SystemExit(f"unknown model setting: {key}")
        values[key] = type(values[key])(value)
    return MoteConfig.from_dict(values)


def select_skills(prefixes: str) -> list[str]:
    wanted = [p for p in prefixes.split(",") if p]
    names = sorted(n for n in core.REGISTRY if not wanted or any(n.startswith(p) for p in wanted))
    if not names:
        raise SystemExit("no skills selected")
    return names


class Curriculum:
    """Draws training batches, and steers the sampling towards the skills that still go wrong.

    The signal is the share of probe questions answered exactly right. Average loss is no
    guide: a long fixed reply has a low loss per character even when the first character,
    which chooses the reply, is wrong.
    """

    def __init__(self, names: list[str], tokenizer: Tokenizer, rng: random.Random, max_tokens: int, adaptive: bool):
        self.names, self.tokenizer, self.rng = names, tokenizer, rng
        self.max_tokens, self.adaptive = max_tokens, adaptive
        self.index = {name: i for i, name in enumerate(names)}
        self.base = [core.REGISTRY[name].weight for name in names]
        self.weights = list(self.base)
        self.loss_ema = [math.nan] * len(names)     # for the record and for diagnosis
        self.accuracy = [math.nan] * len(names)
        self.queue: list[tuple] = []

    def update(self, loss_sum: list[float], count: list[float]) -> None:
        for i, n in enumerate(count):
            if n > 0:
                mean = loss_sum[i] / n
                self.loss_ema[i] = mean if math.isnan(self.loss_ema[i]) else 0.6 * self.loss_ema[i] + 0.4 * mean

    def probe(self, accuracy: dict[str, float]) -> None:
        """Take in the latest probe results (skill -> share right) and reweigh."""
        for name, value in accuracy.items():
            i = self.index[name]
            old = self.accuracy[i]
            self.accuracy[i] = value if math.isnan(old) else 0.3 * old + 0.7 * value
        if not self.adaptive:
            return
        raw = [b * (1.0 if math.isnan(a) else 0.3 + 3.0 * (1.0 - a)) for b, a in zip(self.base, self.accuracy)]
        total = sum(raw)
        self.weights = [max(w / total, 0.0015) for w in raw]  # no skill is ever forgotten

    def _fill(self) -> None:
        weights = dict(zip(self.names, self.weights))
        pool = []
        for _ in range(POOL_SAMPLES):
            sample = core.random_effort(core.generate(self.rng, "train", weights), self.rng)
            ids, mask = core.encode(sample, self.tokenizer)
            pool.append((ids, mask, self.index[sample.skill]))
        pool.sort(key=lambda item: len(item[0]))
        start = 0
        while start < len(pool):
            end = start + 1
            while end < len(pool) and (end + 1 - start) * (len(pool[end][0]) - 1) <= self.max_tokens:
                end += 1
            self.queue.append(pool[start:end])
            start = end
        self.rng.shuffle(self.queue)

    def batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """(inputs, targets, skill of each row, number of real tokens)."""
        if not self.queue:
            self._fill()
        rows = self.queue.pop()
        width = max(len(ids) for ids, _, _ in rows) - 1
        idx = torch.full((len(rows), width), PAD, dtype=torch.long)
        targets = torch.full((len(rows), width), IGNORE, dtype=torch.long)
        tokens = 0
        for row, (ids, mask, _) in enumerate(rows):
            n = len(ids) - 1
            tokens += n
            idx[row, :n] = torch.tensor(ids[:-1])
            targets[row, :n] = torch.tensor([t if m else IGNORE for t, m in zip(ids[1:], mask[1:])])
        return idx, targets, torch.tensor([skill for _, _, skill in rows]), tokens


def build_optimizers(model: MoteModel, args) -> list[tuple[torch.optim.Optimizer, float]]:
    """[(optimizer, peak learning rate)]; the schedule scales every peak alike."""
    if args.optimizer == "adamw":
        return [(model.configure_optimizer(args.peak_lr), args.peak_lr)]
    hidden = [t for n, t in model.named_tensors().items() if t.dim() == 2 and n != "emb"]
    gains = [t for t in model.parameters() if t.dim() == 1]
    muon = torch.optim.Muon(hidden, lr=args.muon_lr, weight_decay=0.01, momentum=0.95)
    adamw = torch.optim.AdamW(
        [{"params": [model.emb], "weight_decay": 0.1}, {"params": gains, "weight_decay": 0.0}],
        lr=args.peak_lr, betas=(0.9, 0.95), fused=True)
    return [(muon, args.muon_lr), (adamw, args.peak_lr)]


def schedule(progress: float, step: int) -> float:
    """Fraction of the peak rate: warm-up over the first 3% (at least 100 steps), cosine to 5%."""
    warmup = min(1.0, max(step / 100, progress / 0.03))
    cosine = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return warmup * cosine


def eval_set(names: list[str], per_skill: int, seed: int, split: str = "eval") -> list[core.Sample]:
    return [s for name in names for s in itertools.islice(core.stream(name, split, seed), per_skill)]


def shared_eval(model: MoteModel, samples: list[core.Sample], names: list[str], tokenizer: Tokenizer,
                rank: int, world: int) -> dict:
    """Every worker marks its share; the tallies are summed. Returns accuracy by skill and family."""
    mine = samples[rank::world]
    tally = torch.zeros(2, len(names), dtype=torch.float64)
    index = {name: i for i, name in enumerate(names)}
    for sample, ok in zip(mine, evaluate(model, mine, tokenizer)):
        tally[0, index[sample.skill]] += ok
        tally[1, index[sample.skill]] += 1
    if world > 1:
        dist.all_reduce(tally)
    by_skill = {name: float(tally[0, i] / tally[1, i]) for i, name in enumerate(names) if tally[1, i] > 0}
    families: dict[str, list[float]] = {}
    for name, accuracy in by_skill.items():
        families.setdefault(core.REGISTRY[name].family, []).append(accuracy)
    by_family = {f: round(sum(v) / len(v), 4) for f, v in sorted(families.items())}
    return {"mean": round(sum(by_skill.values()) / len(by_skill), 4), "by_family": by_family,
            "by_skill": {n: round(a, 4) for n, a in by_skill.items()}}


def worker(rank: int, args: argparse.Namespace, port: int) -> None:
    world = args.workers
    torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    out = Path(args.out)
    tokenizer = Tokenizer()
    names = select_skills(args.skills)
    config = model_config(args.config)
    model = MoteModel(config, seed=args.seed)
    history = {"step": 0, "tokens": 0.0, "seconds": 0.0}  # what these weights had before this run
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(state["ema"] if state.get("best") == "ema" else state["model"])
        history = {key: state.get(key, 0) for key in history}
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    n_params, n_skills = sum(sizes), len(names)
    optimizers = build_optimizers(model, args)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curriculum = Curriculum(names, tokenizer, random.Random(f"{args.seed}/{rank}"),
                            args.batch_tokens // world, not args.no_adaptive)
    quick_eval = eval_set(names, args.eval_per_skill, args.seed + 1)
    probe_set = eval_set(names, args.probe_per_skill, args.seed + 3, split="train")  # training-split questions only

    skill_stats = torch.zeros(2, n_skills, dtype=torch.float64)
    started = time.monotonic()
    step, total_tokens, progress = 0, 0.0, 0.0
    smooth_loss, data_seconds, last_log, last_eval, last_ckpt, last_tokens = None, 0.0, started, started, started, 0.0
    last_probe = started - args.probe_every_min * 60 + min(30.0, args.probe_every_min * 60)  # the first one comes early
    elapsed = 0.0
    log = (out / "metrics.jsonl").open("a") if rank == 0 else None

    def note(record: dict) -> None:
        log.write(json.dumps(record) + "\n")
        log.flush()

    def record_of(**values) -> dict:
        """A log line, counting from where the initial weights left off."""
        return {"t": round(history["seconds"] + elapsed, 1), "step": history["step"] + step,
                "tokens": int(history["tokens"] + total_tokens), **values}

    def save(best: str = "") -> None:
        tmp = out / "ckpt.pt.tmp"
        torch.save({"model": model.state_dict(), "ema": ema, "step": history["step"] + step,
                    "tokens": history["tokens"] + total_tokens, "seconds": history["seconds"] + elapsed,
                    "config": config.to_dict(), "skills": names, "loss_ema": curriculum.loss_ema, "best": best}, tmp)
        tmp.replace(out / "ckpt.pt")

    while True:
        t0 = time.monotonic()
        idx, targets, skills, tokens = curriculum.batch()
        data_seconds += time.monotonic() - t0

        scale = schedule(progress, step)
        for optimizer, peak in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = peak * scale
            optimizer.zero_grad(set_to_none=True)
        logits = model(idx)[0]
        losses = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="none")
        losses.sum().backward()

        with torch.no_grad():
            row_loss = losses.sum(1).double()
            row_count = (targets != IGNORE).sum(1).double()
            local = torch.zeros(2, n_skills, dtype=torch.float64)
            local[0].index_add_(0, skills, row_loss)
            local[1].index_add_(0, skills, row_count)
            elapsed = time.monotonic() - started
            stop = rank == 0 and (
                (out / "STOP").exists()
                or (args.max_steps > 0 and step + 1 >= args.max_steps)
                or (args.max_steps == 0 and elapsed >= args.minutes * 60))
            eval_now = rank == 0 and time.monotonic() - last_eval >= args.eval_every_min * 60
            probe_now = rank == 0 and time.monotonic() - last_probe >= args.probe_every_min * 60
            # One exchange carries everything the workers have to agree on.
            extras = torch.cat([
                torch.tensor([row_loss.sum(), row_count.sum(), tokens,
                              elapsed if rank == 0 else 0.0, float(stop), float(eval_now), float(probe_now)],
                             dtype=torch.float64),
                local.flatten()])
            packed = torch.cat([p.grad.flatten() for p in params])
            if world > 1:
                dist.all_reduce(packed)
                dist.all_reduce(extras)
            loss_sum, count, step_tokens, elapsed, stop, eval_now, probe_now = extras[:7].tolist()
            skill_stats += extras[7:].view(2, n_skills)
            packed /= max(count, 1.0)
            for p, grad in zip(params, packed.split(sizes)):
                p.grad = grad.view_as(p)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for optimizer, _ in optimizers:
                optimizer.step()

            step += 1
            total_tokens += step_tokens
            progress = step / args.max_steps if args.max_steps else elapsed / (args.minutes * 60)
            decay = min(EMA_DECAY, step / (step + 20))
            for key, value in model.state_dict().items():
                ema[key].lerp_(value, 1 - decay)
            if step % STATS_EVERY == 0:
                curriculum.update(skill_stats[0].tolist(), skill_stats[1].tolist())
                skill_stats.zero_()

        loss = loss_sum / max(count, 1.0)
        smooth_loss = loss if smooth_loss is None else 0.98 * smooth_loss + 0.02 * loss
        now = time.monotonic()
        if rank == 0 and (now - last_log >= 20 or step == 1 or stop):
            rate = (total_tokens - last_tokens) / max(now - last_log, 1e-9)
            record = record_of(loss=round(smooth_loss, 4), lr=round(optimizers[0][0].param_groups[0]["lr"], 6),
                               tok_per_s=round(rate), data_share=round(data_seconds / max(now - started, 1e-9), 3))
            note(record)
            print(f"{record['t']:7.0f}s step {record['step']:6d} tokens {record['tokens'] / 1e6:7.2f}M loss {smooth_loss:.4f} "
                  f"lr {record['lr']:.2e} {rate:6.0f} tok/s", flush=True)
            last_log, last_tokens = now, total_tokens

        if probe_now and not stop:
            result = shared_eval(model, probe_set, names, tokenizer, rank, world)
            curriculum.probe(result["by_skill"])
            last_probe = time.monotonic()
            if rank == 0:
                perfect = sum(a >= 1.0 for a in result["by_skill"].values())
                print(f"probe @ step {step}: mean {result['mean']:.3f}, {perfect}/{n_skills} skills all right", flush=True)

        if eval_now and not stop:
            raw = shared_eval(model, quick_eval, names, tokenizer, rank, world)
            last_eval = time.monotonic()
            if rank == 0:
                note(record_of(eval=raw))
                print(f"eval @ step {step}: mean {raw['mean']:.3f} " + " ".join(
                    f"{f}={v:.2f}" for f, v in raw["by_family"].items()), flush=True)
        if rank == 0 and time.monotonic() - last_ckpt >= args.ckpt_every_min * 60:
            save()
            last_ckpt = time.monotonic()
        if stop:
            break

    # Final exam: the current weights against their running average.
    final = eval_set(names, args.final_eval_per_skill, args.seed + 2)
    results = {"raw": shared_eval(model, final, names, tokenizer, rank, world)}
    current = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema)
    results["ema"] = shared_eval(model, final, names, tokenizer, rank, world)
    best = "ema" if results["ema"]["mean"] >= results["raw"]["mean"] else "raw"
    model.load_state_dict(current)
    if rank == 0:
        save(best)
        if best == "ema":
            model.load_state_dict(ema)
        elapsed = time.monotonic() - started
        meta = {"steps": history["step"] + step, "tokens": int(history["tokens"] + total_tokens),
                "minutes": round((history["seconds"] + elapsed) / 60, 1), "weights": best,
                "eval_mean": results[best]["mean"], "by_family": results[best]["by_family"],
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "skills": len(names)}
        save_checkpoint(out / "model.mote", config.to_dict(), tokenizer.tokens,
                        {n: t.detach().numpy() for n, t in model.named_tensors().items()}, meta, "f32")
        summary = {**meta, "eval": results}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        note(record_of(eval=results[best]))
        print(f"done: {meta['steps']} steps, {meta['tokens'] / 1e6:.1f}M tokens, raw {results['raw']['mean']:.3f} "
              f"ema {results['ema']['mean']:.3f}; saved {best} weights", flush=True)
    if world > 1:
        dist.destroy_process_group()


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"args": vars(args), "model": model_config(args.config).to_dict(),
         "skills": {n: core.REGISTRY[n].weight for n in select_skills(args.skills)}}, indent=1))
    # A polite stop: finish the step, evaluate, save.
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: (out / "STOP").touch())
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    if args.workers == 1:
        worker(0, args, port)
    else:
        mp.spawn(worker, args=(args, port), nprocs=args.workers)


if __name__ == "__main__":
    main()
