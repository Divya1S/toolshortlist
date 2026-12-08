"""Figures and numbers for the progress report. Reads results/*.json, results/data_audit.json and runs/*/log.jsonl;
writes PNG figures and numbers.json into the output directory. Nothing is typed by hand."""
import json, sys, glob, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.dpi": 200})

def load(name):
    return json.load(open(ROOT / "results" / f"{name}.json"))
def toolret(name, setting="query"):
    return load(name)["benchmarks"]["toolret"]["settings"][setting]
def unseen(name): return toolret(name)["splits"]["unseen_source"]["query_mean"]["ndcg@10"] * 100
def seen(name): return toolret(name)["splits"]["seen_source"]["query_mean"]["ndcg@10"] * 100
def mcp(name, m="ndcg@10"):
    e = load(name)["benchmarks"]["livemcpbench"]["settings"]["query"]["all"]
    return e["query_mean"][m] * 100, [c * 100 for c in e["ci95"][m]]
def groups(name): return toolret(name)["groups"]

audit = json.load(open(ROOT / "results" / "data_audit.json"))
seeds = {c: sorted(p.stem for p in (ROOT / "results").glob(f"train-{c}-s*.json"))
         for c in ["default", "base-minilm", "base-bge-base", "no-hard-negatives"]}
def msd(names, f):
    v = [f(n) for n in names]
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), len(v)

N = {"audit": {k: v for k, v in audit.items() if k not in ("tasks", "revisions")},
     "toolret": {k: load("bm25")["benchmarks"]["toolret"][k] for k in ("tools", "queries")},
     "livemcpbench": {**{k: load("bm25")["benchmarks"]["livemcpbench"][k] for k in ("tools", "queries")},
                      **load("bm25")["benchmarks"]["livemcpbench"]["notes"]},
     "train_data": json.load(open(ROOT / "runs" / "train-default-s0" / "summary.json"))["data"],
     "baselines": {}, "trained": {}, "seeds": seeds}
BASELINES = [("bm25", "BM25"), ("all-MiniLM-L6-v2", "all-MiniLM-L6-v2 (22M)"), ("bge-small-en-v1.5", "bge-small-en-v1.5 (33M)"),
             ("bge-base-en-v1.5", "bge-base-en-v1.5 (109M)"), ("rrf-bm25-all-MiniLM-L6-v2", "RRF: BM25 + MiniLM"),
             ("rrf-bm25-bge-small-en-v1.5", "RRF: BM25 + bge-small"), ("rrf-bm25-bge-base-en-v1.5", "RRF: BM25 + bge-base"),
             ("paper-toolret-trained-bge-base", "ToolRet authors' trained bge-base")]
for name, label in BASELINES:
    N["baselines"][name] = {"label": label, "unseen": unseen(name), "seen": seen(name), "mcp": mcp(name)[0], "mcp_ci": mcp(name)[1],
                            "mcp_r5": mcp(name, "recall@5")[0]}
for cfg, names in seeds.items():
    u, usd, n = msd(names, unseen); s, ssd, _ = msd(names, seen); m, mcsd, _ = msd(names, lambda x: mcp(x)[0])
    r5, r5sd, _ = msd(names, lambda x: mcp(x, "recall@5")[0])
    N["trained"][cfg] = {"unseen": u, "unseen_sd": usd, "seen": s, "seen_sd": ssd, "mcp": m, "mcp_sd": mcsd, "mcp_r5": r5, "mcp_r5_sd": r5sd, "seeds": n}

# ---- Figure 1: Stage 1 baselines, unseen vs seen
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
labels = [l for _, l in BASELINES]
SPL = toolret("bm25")["splits"]
for ax, split, title in [(axes[0], "unseen", f"Unseen-source: {SPL['unseen_source']['groups']} tasks, {SPL['unseen_source']['queries']:,} queries"), (axes[1], "seen", f"Seen-source: {SPL['seen_source']['groups']} tasks, {SPL['seen_source']['queries']:,} queries")]:
    vals = [N["baselines"][n][split] for n, _ in BASELINES]
    y = range(len(vals))[::-1]
    ax.barh(y, vals, height=0.55, color=BLUE)
    for yi, v in zip(y, vals): ax.text(v + 0.6, yi, f"{v:.1f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=8.5); ax.set_title(title, fontsize=8.8, loc="left")
    ax.set_xlim(0, max(vals) * 1.22); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("nDCG@10")
fig.tight_layout(); fig.savefig(OUT / "fig1_baselines.png"); plt.close(fig)

# ---- Figure 2: trained vs untrained, unseen nDCG@10
rows = [("BM25", N["baselines"]["bm25"]["unseen"], 0, BLUE), ("RRF: BM25 + bge-small", N["baselines"]["rrf-bm25-bge-small-en-v1.5"]["unseen"], 0, BLUE),
        ("bge-small, untrained", N["baselines"]["bge-small-en-v1.5"]["unseen"], 0, BLUE),
        (f"bge-small, trained (default, {N['trained']['default']['seeds']} seeds)", N["trained"]["default"]["unseen"], N["trained"]["default"]["unseen_sd"], ORANGE),
        ("bge-small, trained without hard negatives", N["trained"]["no-hard-negatives"]["unseen"], 0, ORANGE),
        ("MiniLM, untrained", N["baselines"]["all-MiniLM-L6-v2"]["unseen"], 0, BLUE), ("MiniLM, trained", N["trained"]["base-minilm"]["unseen"], 0, ORANGE),
        ("bge-base, untrained", N["baselines"]["bge-base-en-v1.5"]["unseen"], 0, BLUE), ("bge-base, trained", N["trained"]["base-bge-base"]["unseen"], 0, ORANGE),
        ("bge-base, trained by the ToolRet authors", N["baselines"]["paper-toolret-trained-bge-base"]["unseen"], 0, "#9b9a95")]
fig, ax = plt.subplots(figsize=(7.2, 3.1))
y = list(range(len(rows)))[::-1]
ax.barh(y, [r[1] for r in rows], height=0.55, color=[r[3] for r in rows], xerr=[r[2] for r in rows], error_kw={"ecolor": INK, "lw": 1, "capsize": 2})
for yi, r in zip(y, rows): ax.text(r[1] + (r[2] or 0) + 0.4, yi, f"{r[1]:.2f}" + (f" ± {r[2]:.2f}" if r[2] else ""), va="center", fontsize=8.5)
ax.axvline(N["baselines"]["bm25"]["unseen"], color=INK2, lw=0.8, ls="--"); ax.text(N["baselines"]["bm25"]["unseen"] + 0.2, len(rows) - 0.4, "BM25", fontsize=8, color=INK2)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 44); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("Unseen-source ToolRet, nDCG@10, query alone")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="untrained / lexical"), Patch(color=ORANGE, label="trained in this project"), Patch(color="#9b9a95", label="trained by others")],
          loc="lower right", frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig2_trained.png"); plt.close(fig)

# ---- Figure 3: per-task change, default (seed mean) minus untrained bge-small, unseen tasks
base = groups("bge-small-en-v1.5"); tr = [groups(n) for n in seeds["default"]]
deltas = []
for task in audit["unseen_source_tasks"]:
    t = statistics.mean(g[task]["ndcg@10"] for g in tr) * 100
    deltas.append((task, t - base[task]["ndcg@10"] * 100, base[task]["queries"]))
deltas.sort(key=lambda d: d[1])
fig, ax = plt.subplots(figsize=(7.2, 4.3))
y = range(len(deltas))
ax.barh(list(y), [d[1] for d in deltas], height=0.6, color=[BLUE if d[1] >= 0 else ORANGE for d in deltas])
for yi, d in zip(y, deltas):
    ax.text(d[1] + (0.5 if d[1] >= 0 else -0.5), yi, f"{d[1]:+.1f}", va="center", ha="left" if d[1] >= 0 else "right", fontsize=8)
ax.set_yticks(list(y)); ax.set_yticklabels([f"{d[0]}  (n={d[2]})" for d in deltas], fontsize=7.6); ax.tick_params(axis="y", length=0)
ax.axvline(0, color=INK, lw=0.8); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
lo, hi = min(d[1] for d in deltas), max(d[1] for d in deltas); ax.set_xlim(lo - 6, hi + 6)
ax.set_xlabel("Change in nDCG@10 per unseen-source task\ntrained default (mean of seeds) minus untrained bge-small")
fig.tight_layout(); fig.savefig(OUT / "fig3_pertask.png"); plt.close(fig)
N["pertask"] = {"higher": sum(d[1] > 0 for d in deltas), "lower": sum(d[1] < 0 for d in deltas), "tasks": len(deltas),
                "gorilla_queries": sum(d[2] for d in deltas if d[0].startswith("gorilla")), "unseen_queries": sum(d[2] for d in deltas)}

# ---- Figure 4: the three Gorilla tasks and t-eval-dialog across runs
tasks = ["gorilla-huggingface", "gorilla-pytorch", "gorilla-tensor", "t-eval-dialog"]
series = [("bge-small, untrained", [groups("bge-small-en-v1.5")], BLUE), ("default (hard negatives), seed mean", tr, ORANGE),
          ("no hard negatives", [groups(n) for n in seeds["no-hard-negatives"]], AQUA)]
fig, ax = plt.subplots(figsize=(7.2, 2.5))
w = 0.26
for k, (label, gs, color) in enumerate(series):
    vals = [statistics.mean(g[t]["ndcg@10"] for g in gs) * 100 for t in tasks]
    xs = [i + (k - 1) * w for i in range(len(tasks))]
    ax.bar(xs, vals, width=w - 0.03, color=color, label=label)
    for x, v in zip(xs, vals): ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(range(len(tasks))); ax.set_xticklabels([f"{t}\n(n={base[t]['queries']})" for t in tasks], fontsize=8.5)
ax.set_ylabel("nDCG@10"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
ax.set_ylim(0, 20)
fig.tight_layout(); fig.savefig(OUT / "fig4_gorilla.png"); plt.close(fig)
N["gorilla"] = {t: {label: statistics.mean(g[t]["ndcg@10"] for g in gs) * 100 for label, gs, _ in series} for t in tasks}
N["gorilla"]["bge-base"] = {"untrained": groups("bge-base-en-v1.5")["gorilla-huggingface"]["ndcg@10"] * 100,
                            "trained": groups("train-base-bge-base-s0")["gorilla-huggingface"]["ndcg@10"] * 100}

# ---- Figure 5: LiveMCPBench with 95% CI
items = [("BM25", "bm25", BLUE), ("bge-small, untrained", "bge-small-en-v1.5", BLUE), ("bge-base, untrained", "bge-base-en-v1.5", BLUE)]
items += [(f"default, seed {n[-1]}", n, ORANGE) for n in seeds["default"]]
items += [("MiniLM, trained", seeds["base-minilm"][0], ORANGE), ("bge-base, trained", seeds["base-bge-base"][0], ORANGE),
          ("no hard negatives", seeds["no-hard-negatives"][0], ORANGE)]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
y = list(range(len(items)))[::-1]
for yi, (label, name, color) in zip(y, items):
    v, (lo, hi) = mcp(name)
    ax.plot([lo, hi], [yi, yi], color=color, lw=2, solid_capstyle="round"); ax.plot(v, yi, "o", color=color, ms=6)
    ax.text(hi + 0.8, yi, f"{v:.1f}", va="center", fontsize=8.5)
ax.set_yticks(y); ax.set_yticklabels([i[0] for i in items], fontsize=8.5); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(20, 60)
ax.set_xlabel("LiveMCPBench, nDCG@10 with bootstrap 95% confidence interval (94 queries)")
fig.tight_layout(); fig.savefig(OUT / "fig5_livemcp.png"); plt.close(fig)

# ---- Figure 6: validation curves
fig, ax = plt.subplots(figsize=(7.2, 2.4))
curves = [("default (bge-small)", "train-default-s0", BLUE), ("no hard negatives", "train-no-hard-negatives-s0", AQUA),
          ("MiniLM", "train-base-minilm-s0", ORANGE), ("bge-base", "train-base-bge-base-s0", "#6250d6")]
for label, run, color in curves:
    pts = [(r["step"], r["validation"]["ndcg@10"]) for r in map(json.loads, open(ROOT / "runs" / run / "log.jsonl")) if "validation" in r]
    ax.plot([p[0] for p in pts], [p[1] * 100 for p in pts], color=color, lw=2, marker="o", ms=3.5, label=label)
    dy = {"MiniLM": 0.28, "default (bge-small)": -0.28}.get(label, 0)
    ax.text(pts[-1][0] + 40, pts[-1][1] * 100 + dy, label, fontsize=8, va="center", color=INK)
STEPS = json.load(open(ROOT / "runs" / "train-default-s0" / "summary.json"))
ax.set_xlabel(f"training step (one epoch = {STEPS['steps']:,} steps of {STEPS['config']['training']['batch_size']} queries)"); ax.set_ylabel("validation nDCG@10")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(300, 3900)
fig.tight_layout(); fig.savefig(OUT / "fig6_curves.png"); plt.close(fig)
N["best_steps"] = {run: json.load(open(ROOT / "runs" / run / "summary.json"))["best"] for _, run, _ in curves}
N["minutes"] = {run: json.load(open(ROOT / "runs" / run / "summary.json"))["minutes"] for _, run, _ in curves}

json.dump(N, open(OUT / "numbers.json", "w"), indent=1)
print(json.dumps({k: N[k] for k in ("audit", "toolret", "livemcpbench", "train_data", "pertask", "gorilla", "best_steps", "minutes")}, indent=1))
print(json.dumps(N["trained"], indent=1)); print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "label"} for k, v in N["baselines"].items()}, indent=1))
