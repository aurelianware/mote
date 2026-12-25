"""Turn a finished training run into the files the web page loads.

    python -m mote.export runs/mote --dtype f16

Writes web/model/mote.json (the model), web/data/evalset.json (the held-out exam),
web/data/examples.json and web/data/trainlog.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from .checkpoint import load_checkpoint, save_checkpoint, to_web_json
from .curriculum import core
from .curriculum.check import check_all

ROOT = Path(__file__).resolve().parents[2]
EXAM_SEED = 20261225  # its own stream: not used by training or by the trainer's evaluations


def exam_cases(per_skill: int, canned: set[str]) -> list[dict]:
    """Up to ``per_skill`` different questions per skill, from the eval split."""
    cases = []
    for name in sorted(core.REGISTRY):
        seen: set[tuple] = set()
        for sample in itertools.islice(core.stream(name, "eval", EXAM_SEED), per_skill * 12):
            key = (sample.user, tuple(sample.mem), sample.calc)
            if key in seen:
                continue
            seen.add(key)
            cases.append({
                "skill": name,
                "mem": [list(entry) for entry in sample.mem],
                "calc": sample.calc,
                "user": sample.user,
                "accept": [core.raw_output(segments) for segments in (sample.accept or [sample.segments])],
                "results": [content for kind, content in sample.segments if kind == "result"],
                "pattern": sample.pattern,
                # False: a fixed question (small talk and the like) that training also saw.
                "heldout": name not in canned,
            })
            if len(seen) == per_skill:
                break
    return cases


def examples() -> list[dict]:
    """A few things to try for every skill family."""
    families: dict[str, list[str]] = {}
    for name in sorted(core.REGISTRY):
        info = core.REGISTRY[name]
        families.setdefault(info.family, []).extend(info.examples[:1])
    return [{"family": family, "examples": items} for family, items in sorted(families.items())]


def train_log(run: Path) -> dict:
    """The loss curve and the accuracy snapshots, thinned to what a chart needs."""
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    losses = [[r["step"], r["tokens"], r["loss"], r["t"]] for r in records if "loss" in r]
    evals = [{"step": r["step"], "tokens": r["tokens"], "mean": r["eval"]["mean"], "by_family": r["eval"]["by_family"]}
             for r in records if "eval" in r]
    keep = max(1, len(losses) // 240)
    return {"columns": ["step", "tokens", "loss", "seconds"], "losses": losses[::keep] + losses[-1:], "evals": evals}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("run", type=Path, help="run directory written by mote.train")
    parser.add_argument("--dtype", choices=("f32", "f16", "q8"), default="f16")
    parser.add_argument("--per-skill", type=int, default=8, help="exam questions per skill")
    parser.add_argument("--web", type=Path, default=ROOT / "web")
    args = parser.parse_args(argv)

    config, vocab, tensors, meta = load_checkpoint(args.run / "model.mote")
    (args.web / "model").mkdir(parents=True, exist_ok=True)
    (args.web / "data").mkdir(parents=True, exist_ok=True)
    meta = {**meta, "dtype": args.dtype, "params": int(sum(v.size for v in tensors.values()))}
    packed = args.run / f"model-{args.dtype}.mote"
    save_checkpoint(packed, config, vocab, tensors, meta, args.dtype)
    to_web_json(packed, args.web / "model" / "mote.json")

    reports, conflicts = check_all(n=200)
    if conflicts or any(report.problems for report in reports):
        raise SystemExit("the curriculum does not pass its checker; not exporting an exam")
    cases = exam_cases(args.per_skill, {report.name for report in reports if report.canned})

    def write(name: str, value) -> None:
        path = args.web / "data" / name
        path.write_text(json.dumps(value, separators=(",", ":")) + "\n")
        print(f"{path.relative_to(args.web.parent)}: {path.stat().st_size / 1024:.0f} KiB")

    write("evalset.json", {"version": 1, "cases": cases})
    write("examples.json", {"version": 1, "families": examples()})
    write("trainlog.json", {"version": 1, "model": meta, **train_log(args.run)})
    size = (args.web / "model" / "mote.json").stat().st_size
    print(f"web/model/mote.json: {size / 1e6:.2f} MB ({args.dtype}); exam: {len(cases)} cases, "
          f"{sum(c['heldout'] for c in cases)} of them never seen in training")


if __name__ == "__main__":
    main()
