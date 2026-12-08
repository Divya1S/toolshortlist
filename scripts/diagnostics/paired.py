"""Paired tests of differences that results/baselines.md already reports, from the per-query scores
saved by perquery.py. Two resampling units:

  queries  resample the unseen-source queries (paired); tests the query-weighted mean
  tasks    resample the 28 unseen-source tasks; tests the task-weighted mean, which is the unit the
           claim is about ("tool sources it did not see")

Prints numbers; writes nothing. usage: uv run python -I scripts/diagnostics/paired.py
"""
import json
from pathlib import Path
import numpy as np
from toolshortlist.data import load_livemcpbench, load_toolret

SRC = Path("cache/diagnostics/perquery")
RESAMPLES, SEED = 10000, 0
DEFAULT = [f"train-default-s{i}" for i in range(3)]
NOHN = ["train-no-hard-negatives-s0"]
REFS = ["bm25", "bge-small-en-v1.5", "bge-base-en-v1.5", "rrf-bm25-bge-small-en-v1.5", "rrf-bm25-bge-base-en-v1.5"]


def load(names, bench, metric):
    """Per-query scores, averaged over the runs in `names` (seeds of one config)."""
    return np.mean([json.loads((SRC / f"{n}.json").read_text())[bench][metric] for n in names], axis=0)


def by_queries(diff, rng):
    n = len(diff)
    means = diff[rng.integers(0, n, size=(RESAMPLES, n))].mean(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), (means <= 0).mean()


def by_tasks(diff, groups, rng):
    tasks = sorted(set(groups))
    per_task = np.array([diff[[g == t for g in groups]].mean() for t in tasks])
    means = per_task[rng.integers(0, len(tasks), size=(RESAMPLES, len(tasks)))].mean(axis=1)
    return per_task.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), (means <= 0).mean()


def line(label, stats):
    mean, low, high, p = stats
    verdict = "interval excludes 0" if low > 0 or high < 0 else "interval includes 0"
    return f"  {label:<58} {100*mean:+6.2f}  95% CI [{100*low:+6.2f}, {100*high:+6.2f}]  share of resamples <= 0: {p:.4f}  {verdict}"


unseen = set(json.load(open("results/data_audit.json"))["unseen_source_tasks"])
toolret = load_toolret()
keep = np.array([q.group in unseen for q in toolret.queries])
groups = [q.group for q in toolret.queries if q.group in unseen]
print(f"# paired.py: {RESAMPLES} resamples, seed {SEED}; default = per-query mean of seeds 0-2; no-hard-negatives = seed 0 only")
for metric in ("ndcg@10",):
    for label, system in (("default", DEFAULT), ("no-hard-negatives", NOHN)):
        a = load(system, "toolret", metric)[keep]
        print(f"\nunseen-source ToolRet, {metric}: {label} minus reference ({keep.sum()} queries, {len(set(groups))} tasks)")
        for ref in REFS:
            diff = a - load([ref], "toolret", metric)[keep]
            print(line(f"vs {ref}, resampling queries", by_queries(diff, np.random.default_rng(SEED))))
            print(line(f"vs {ref}, resampling tasks", by_tasks(diff, groups, np.random.default_rng(SEED))))
    diff = load(NOHN, "toolret", metric)[keep] - load(DEFAULT, "toolret", metric)[keep]
    print(f"\nunseen-source ToolRet, {metric}: no-hard-negatives minus default")
    print(line("resampling queries", by_queries(diff, np.random.default_rng(SEED))))
    print(line("resampling tasks", by_tasks(diff, groups, np.random.default_rng(SEED))))

live = load_livemcpbench()
for metric in ("ndcg@10", "recall@5"):
    for label, system in (("default", DEFAULT), ("no-hard-negatives", NOHN)):
        a = load(system, "livemcpbench", metric)
        print(f"\nLiveMCPBench, {metric}: {label} minus reference ({len(live.queries)} queries, paired)")
        for ref in ("bm25", "bge-small-en-v1.5", "bge-base-en-v1.5"):
            print(line(f"vs {ref}", by_queries(a - load([ref], "livemcpbench", metric), np.random.default_rng(SEED))))
        # how many queries would a paired comparison of this kind need? (normal approximation)
        sd = float(np.std(a - load(["bge-small-en-v1.5"], "livemcpbench", metric), ddof=1))
        widths = ", ".join(f"n={n}: {100 * 1.96 * sd / n ** 0.5:.1f}" for n in (len(live.queries), 150, 300, 600))
        print(f"  power: sd of the paired per-query difference vs bge-small-en-v1.5 is {100*sd:.1f} points; 95% half-width at {widths}")
