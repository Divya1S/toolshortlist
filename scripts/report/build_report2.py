"""Second progress report: figures and HTML from results/*.json and results/diagnostics/*.txt.

No number is typed by hand, and every sentence that depends on the sign or size of a number is guarded
by an assert, so the script fails instead of printing a claim the files no longer support.

usage: python3 scripts/report/build_report2.py <repo root> <out dir> <out.html>
"""
import json, re, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, OUT, HTML = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
DIAG = ROOT / "results" / "diagnostics"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # categorical slots 1-4, in order
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.dpi": 200})


# ---------------------------------------------------------------- result files
def load(name):
    return json.load(open(ROOT / "results" / f"{name}.json"))
def unseen(name, agg, metric="ndcg@10"):
    return load(name)["benchmarks"]["toolret"]["settings"]["query"]["splits"]["unseen_source"][agg][metric] * 100
def groups(name):
    return load(name)["benchmarks"]["toolret"]["settings"]["query"]["groups"]
def live(name, metric):
    return load(name)["benchmarks"]["livemcpbench"]["settings"]["query"]["all"]["query_mean"][metric] * 100
def msd(names, f):
    v = [f(n) for n in names]
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
def pm(pair):
    return f"{pair[0]:.2f} ± {pair[1]:.2f}" if pair[1] else f"{pair[0]:.2f}"

audit = json.load(open(ROOT / "results" / "data_audit.json"))
UNSEEN = audit["unseen_source_tasks"]
SEEDS = {c: sorted(p.stem for p in (ROOT / "results").glob(f"train-{c}-s*.json"))
         for c in ["default", "base-minilm", "base-bge-base", "no-hard-negatives"]}
n_seeds = lambda c: f"{len(SEEDS[c])} seed" + ("s" if len(SEEDS[c]) > 1 else "")
SYSTEMS = [("BM25", ["bm25"], BLUE), ("bge-small, untrained", ["bge-small-en-v1.5"], BLUE),
           ("bge-base, untrained", ["bge-base-en-v1.5"], BLUE),
           ("Hybrid: BM25 + bge-small", ["rrf-bm25-bge-small-en-v1.5"], BLUE),
           ("Hybrid: BM25 + bge-base", ["rrf-bm25-bge-base-en-v1.5"], BLUE),
           (f"Trained default: bge-small, hard negatives ({n_seeds('default')})", SEEDS["default"], ORANGE),
           (f"Trained MiniLM, hard negatives ({n_seeds('base-minilm')})", SEEDS["base-minilm"], ORANGE),
           (f"Trained bge-base, hard negatives ({n_seeds('base-bge-base')})", SEEDS["base-bge-base"], ORANGE),
           (f"Trained bge-small, no hard negatives ({n_seeds('no-hard-negatives')})", SEEDS["no-hard-negatives"], AQUA)]
W = {label: {"q": msd(names, lambda n: unseen(n, "query_mean")), "t": msd(names, lambda n: unseen(n, "group_mean"))}
     for label, names, _ in SYSTEMS}
LBL = {key: next(l for l, n, _ in SYSTEMS if n == SEEDS[key]) for key in SEEDS}
DEF, NOHN, HYB, BGEB, BGES, BM = (W[LBL["default"]], W[LBL["no-hard-negatives"]], W["Hybrid: BM25 + bge-base"],
                                  W["bge-base, untrained"], W["bge-small, untrained"], W["BM25"])
best_ref = {a: max(W[l][a][0] for l, _, c in SYSTEMS if c == BLUE) for a in ("q", "t")}

# validation ranks the configurations in the reverse of their unseen-source order (first report); checked here
summaries = {c: [json.load(open(ROOT / "runs" / n / "summary.json")) for n in SEEDS[c]] for c in SEEDS}
val = {c: statistics.mean(x["best"]["validation"]["ndcg@10"] for x in summaries[c]) for c in SEEDS}
assert sorted(SEEDS, key=lambda c: val[c]) == sorted(SEEDS, key=lambda c: W[LBL[c]]["q"][0])[::-1]
gpu_hours = (2 * statistics.mean(x["minutes"] for x in summaries["no-hard-negatives"])
             + 3 * statistics.mean(x["minutes"] for x in summaries["default"])) / 60  # the five runs proposed in section 8

sizes = {t: groups("bm25")[t]["queries"] for t in UNSEEN}
n_unseen = sum(sizes.values())
top4 = sorted(sizes.values(), reverse=True)[:4]
small_tasks = sum(s <= 50 for s in sizes.values())
def task_score(names, t):
    return statistics.mean(groups(n)[t]["ndcg@10"] for n in names) * 100
def wins(names, ref):
    d = [task_score(names, t) - task_score([ref], t) for t in UNSEEN]
    return sum(x > 0 for x in d), sum(x < 0 for x in d), statistics.median(d)
WIN = {(k, r): wins(SEEDS[k], r) for k in ("default", "no-hard-negatives")
       for r in ("bge-small-en-v1.5", "rrf-bm25-bge-base-en-v1.5")}
gor = {t: {"untrained": task_score(["bge-small-en-v1.5"], t),
           "default": [groups(n)[t]["ndcg@10"] * 100 for n in SEEDS["default"]],
           "minilm": task_score(SEEDS["base-minilm"], t), "bgebase": task_score(SEEDS["base-bge-base"], t),
           "minilm_untrained": task_score(["all-MiniLM-L6-v2"], t), "bgebase_untrained": task_score(["bge-base-en-v1.5"], t),
           "nohn": task_score(SEEDS["no-hard-negatives"], t)}
       for t in ("gorilla-huggingface", "gorilla-pytorch", "gorilla-tensor", "t-eval-dialog")}
gorilla_queries = sum(sizes[t] for t in sizes if t.startswith("gorilla"))


# the ToolRet authors' checkpoint against its own base model, like for like (same query format on both sides)
def part(name, split):
    return load(name)["benchmarks"]["toolret"]["settings"]["query"]["splits"][split]["query_mean"]["ndcg@10"] * 100
AUTH = {fmt: {sp: part(trained, sp) - part(base, sp) for sp in ("unseen_source", "seen_source")}
        for fmt, base, trained in (("plain", "paper-bge-base-en-v1.5", "paper-toolret-trained-bge-base"),
                                   ("prefix", "paper-codeprefix-bge-base-en-v1.5", "paper-codeprefix-toolret-trained-bge-base"))}
auth_trained_plain = part("paper-toolret-trained-bge-base", "unseen_source")
assert all(AUTH[f]["seen_source"] > AUTH[f]["unseen_source"] + 3 for f in AUTH)   # the gain falls mostly on seen sources
assert AUTH["plain"]["unseen_source"] < 0 < AUTH["prefix"]["unseen_source"]       # its sign on unseen sources depends on the format


# ---------------------------------------------------------------- saved diagnostics
def text(name):
    return (DIAG / name).read_text()
def num(txt, pattern, cast=float):
    m = re.search(pattern, txt)
    assert m, pattern
    return cast(m.group(1).replace(",", ""))

# local re-scoring of systems that already have a results file
rescored = {m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
            for m in re.finditer(r"^(\S+)\s+unseen nDCG@10 here ([\d.]+) vs results file ([\d.]+) \| LiveMCPBench here ([\d.]+) vs ([\d.]+)",
                                 text("local-rescoring.txt"), re.M)}
trained_rescored = {k: v for k, v in rescored.items() if k.startswith("train-")}
base_rescored = {k: v for k, v in rescored.items() if not k.startswith("train-")}
max_diff_trained = max(abs(a - b) for a, b, c, d in trained_rescored.values())      # unseen-source nDCG@10
max_diff_trained_live = max(abs(c - d) for a, b, c, d in trained_rescored.values())  # LiveMCPBench nDCG@10
WORD = {4: "four", 5: "five", 6: "six", 7: "seven"}
max_diff_base = max(max(abs(a - b), abs(c - d)) for a, b, c, d in base_rescored.values())

# censuses
render = text("render-census.txt")
fallback_before = num(render, r"before the fix: raw-json fallback for (\d+)", int)
render_pool = num(render, r"training pool: (\d+) distinct documents", int)
fallback_after_train = sum(int(x) for x in re.search(r"raw-json fallback\s+ever-positive\s+(\d+)\s+never-positive\s+(\d+)", render).groups())
corpus_line = re.search(r"ToolRet corpus \((\d+) tools\): (.*)", render)
assert "raw-json fallback" not in corpus_line.group(2)
negpool = text("negpool-census.txt")
pool_docs, pool_pos, pool_neg = (int(x) for x in re.search(r"training pool after exclusion: (\d+) documents; (\d+) ever positive; (\d+) negative-only", negpool).groups())
unseen_in_pool = num(negpool, r"unseen-source queries with a gold tool that is a negative-only training document: (\d+) of", int)
assert unseen_in_pool == 0
api_eval_tools = num(negpool, r"evaluation tools with one: (\d+)", int)
assert "all from gorilla sources: True" in negpool
assert sum(audit["tasks"][t].get("queries_duplicating_a_training_query", 0) for t in UNSEEN) == 0
fmt = text("format-census.txt")
fmt_rows = {m.group(1): float(m.group(2)) for m in re.finditer(r"^  (\S+)\s+\d+\s+[\d.]+%\s+([\d.]+)%$", fmt, re.M)}
novel_tasks = sum(fmt_rows[t] == 100.0 for t in UNSEEN)

# mined hard negatives
mined = text("mined-negatives.txt")
api_pool = num(mined, r"; (\d+) have a top-level api_\* key", int)
api_pool_pos = num(mined, r"of which ever a positive: (\d+)", int)
never_share = num(mined, r"never a positive in the training set: \d+ \(([\d.]+)%\)")
api_share = num(mined, r"with a top-level api_\* key: \d+ \(([\d.]+)%\)")
drawn_never = num(mined, r"never-positive ([\d.]+)%, api_")
drawn_api = num(mined, r"api_\* key ([\d.]+)%\n")
heldout_share = num(mined, r"held-out validation tools: \d+ \(([\d.]+)%\)")
assert api_pool_pos == 0

# key-name probe
probe = {}
for block in re.split(r"\n(?=== )", text("gorilla-key-probe.txt")):
    if not block.startswith("== "):
        continue
    label = block.splitlines()[0][3:]
    probe[label] = {m.group(1).strip(): (float(m.group(2)), int(m.group(3)))
                    for m in re.finditer(r"^  (.+?)\s+gold cos\s+(-?[\d.]+) \| gold top-1 among these \d+ docs\s+(\d+)%", block, re.M)}
V_RAW, V_DROP = "gorilla: raw", "gorilla: drop api_call, api_arguments (values removed)"
V_REN, V_EMPTY = "gorilla: rename api_call->call, api_arguments->arguments (values kept)", "gorilla: keep both api_ keys, values emptied"
C_RAW, C_API = "control ultratool: raw", "control ultratool: rename name->api_name, description->api_description"
C_TOOL = "control ultratool: rename name->tool_name, description->tool_description"
seeds_p = [probe[f"trained default bge-small, seed {i} (hard negatives)"] for i in range(3)]
P = {"bge-base, hard negatives": probe["trained bge-base (hard negatives)"],
     "bge-small default, hard negatives (mean of 3 seeds)": {v: (statistics.mean(s[v][0] for s in seeds_p), 0) for v in seeds_p[0]},
     "MiniLM, hard negatives": probe["trained MiniLM (hard negatives)"],
     "bge-small, no hard negatives": probe["trained bge-small WITHOUT hard negatives"],
     "bge-small, untrained": probe["untrained bge-small"]}
PB, PD, PN, PU = (P["bge-base, hard negatives"], P["bge-small default, hard negatives (mean of 3 seeds)"],
                  P["bge-small, no hard negatives"], P["bge-small, untrained"])
PM = P["MiniLM, hard negatives"]
ctrl_drop = {k: (v[C_RAW][0] - v[C_API][0], v[C_RAW][0] - v[C_TOOL][0]) for k, v in P.items()}

# key-name counterfactual on the full corpus
rerank = {m.group(1): tuple(float(x) for x in m.groups()[1:])
          for m in re.finditer(r"^(\S+)\s+gorilla-huggingface\s+([\d.]+) ->\s+([\d.]+) \| gorilla-pytorch\s+([\d.]+) ->\s+([\d.]+) \| "
                               r"gorilla-tensor\s+([\d.]+) ->\s+([\d.]+) \| all unseen\s+([\d.]+) ->\s+([\d.]+)", text("gorilla-key-rerank.txt"), re.M)}

# paired tests
paired = {}
section = None
for row in text("paired-tests.txt").splitlines():
    if row and not row.startswith(" ") and not row.startswith("#"):
        section = row
    m = re.match(r"^  (.+?)\s+([+-][\d.]+)\s+95% CI \[\s*([+-][\d.]+),\s*([+-][\d.]+)\]", row)
    if m:
        paired[(section.split(" (")[0], m.group(1).strip())] = tuple(float(x) for x in m.groups()[1:])
def pt(system, ref, unit, bench="unseen-source ToolRet, ndcg@10"):
    key = (f"{bench}: {system} minus reference", f"vs {ref}, resampling {unit}" if unit else f"vs {ref}")
    return paired[key]
def ci(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
def cell(t):
    return f'<td class="n{"" if t[1] > 0 or t[2] < 0 else " dim"}">{ci(t)}</td>'
power = re.findall(r"power: sd of the paired per-query difference vs bge-small-en-v1.5 is ([\d.]+) points; 95% half-width at n=(\d+): ([\d.]+), n=150: ([\d.]+), n=300: ([\d.]+), n=600: ([\d.]+)", text("paired-tests.txt"))
PW = [dict(zip(("sd", "n", "w_n", "w150", "w300", "w600"), (float(x) for x in row))) for row in power]
pw, pw_r5 = PW[1], PW[3]  # no hard negatives against untrained bge-small: nDCG@10, Recall@5

REFS = [("bm25", "BM25"), ("bge-small-en-v1.5", "untrained bge-small"), ("bge-base-en-v1.5", "untrained bge-base"),
        ("rrf-bm25-bge-small-en-v1.5", "hybrid of BM25 and bge-small"), ("rrf-bm25-bge-base-en-v1.5", "hybrid of BM25 and bge-base")]
nohn_vs_default = (paired[("unseen-source ToolRet, ndcg@10: no-hard-negatives minus default", "resampling queries")],
                   paired[("unseen-source ToolRet, ndcg@10: no-hard-negatives minus default", "resampling tasks")])


# ---------------------------------------------------------------- claims the prose makes
hyb_ref = "rrf-bm25-bge-base-en-v1.5"
assert DEF["q"][0] > best_ref["q"] and DEF["t"][0] < best_ref["t"]            # default: ahead by queries, behind by tasks
assert NOHN["q"][0] > best_ref["q"] and NOHN["t"][0] > best_ref["t"]          # no hard negatives: ahead by both
assert pt("default", hyb_ref, "queries")[1] > 0                                 # ... and the query-level interval excludes 0
d_task_hyb = pt("default", hyb_ref, "tasks")
assert d_task_hyb[1] < 0 < d_task_hyb[2]                                        # default vs best hybrid by tasks: includes 0
assert all(pt("default", r, "queries")[1] > 0 for r, _ in REFS)                 # default: ahead of every baseline over queries
assert all(pt("default", r, "tasks")[1] < 0 < pt("default", r, "tasks")[2] for r, _ in REFS)  # ... of none over tasks
assert all(pt("no-hard-negatives", r, u)[1] > 0 for r, _ in REFS[:4] for u in ("queries", "tasks"))
n_task_hyb = pt("no-hard-negatives", hyb_ref, "tasks")
assert pt("no-hard-negatives", hyb_ref, "queries")[1] > 0 and n_task_hyb[0] > 0 and n_task_hyb[1] < 0   # borderline over tasks
assert all(t[1] > 0 for t in nohn_vs_default)
assert all(v[V_REN][0] - v[V_RAW][0] > 0.05 for v in (PB, PD))                  # renaming keys helps the hard-negative models
assert abs(PN[V_REN][0] - PN[V_RAW][0]) < 0.02 and abs(PU[V_REN][0] - PU[V_RAW][0]) < 0.02
assert abs(PM[V_REN][0] - PM[V_RAW][0]) < 0.02                                  # MiniLM: no reaction on Gorilla documents
gp = gor["gorilla-pytorch"]
assert gor["gorilla-huggingface"]["minilm"] > 0.6 * gor["gorilla-huggingface"]["minilm_untrained"] and gp["minilm"] > gp["minilm_untrained"]  # MiniLM does not collapse
assert max(gor["gorilla-huggingface"]["default"]) < 0.5 * gor["gorilla-huggingface"]["untrained"]   # the 33M default does
assert abs(PB[V_REN][0] - PB[V_DROP][0]) < 0.02 and PB[V_EMPTY][0] < 0.15       # bge-base: key names, not values
live_tests = {(s, r, m): pt(s, r, None, f"LiveMCPBench, {m}") for s in ("default", "no-hard-negatives")
              for r in ("bm25", "bge-small-en-v1.5", "bge-base-en-v1.5") for m in ("ndcg@10", "recall@5")}
LT = lambda sysname, ref, metric: live_tests[(sysname, ref, metric)]
assert all(LT("default", r, m)[1] < 0 < LT("default", r, m)[2] for r in ("bm25", "bge-small-en-v1.5", "bge-base-en-v1.5") for m in ("ndcg@10", "recall@5"))
assert LT("no-hard-negatives", "bm25", "ndcg@10")[1] > 0 and LT("no-hard-negatives", "bm25", "recall@5")[1] > 0
assert LT("no-hard-negatives", "bge-small-en-v1.5", "recall@5")[1] > 0 > LT("no-hard-negatives", "bge-small-en-v1.5", "ndcg@10")[1]
assert all(LT("no-hard-negatives", "bge-base-en-v1.5", m)[1] < 0 < LT("no-hard-negatives", "bge-base-en-v1.5", m)[2] for m in ("ndcg@10", "recall@5"))
live_r1 = {k: msd(SEEDS[k], lambda n: live(n, "recall@1"))[0] for k in SEEDS}
assert live_r1["no-hard-negatives"] < live("bge-small-en-v1.5", "recall@1")
exact_zero = [k for k in ("bgebase",) if all(gor[t][k] == 0 for t in ("gorilla-huggingface", "gorilla-pytorch", "gorilla-tensor"))]
assert exact_zero == ["bgebase"] and min(gor["gorilla-huggingface"]["default"]) > 0


# ---------------------------------------------------------------- figure 1: two averages
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
y = list(range(len(SYSTEMS)))[::-1]
for ax, agg, title in ((axes[0], "q", f"Mean over {n_unseen:,} queries"), (axes[1], "t", f"Mean over {len(UNSEEN)} tasks")):
    vals = [W[l][agg][0] for l, _, _ in SYSTEMS]
    errs = [W[l][agg][1] for l, _, _ in SYSTEMS]
    ax.barh(y, vals, height=0.58, color=[c for _, _, c in SYSTEMS], xerr=errs, error_kw={"ecolor": INK, "lw": 1, "capsize": 2})
    for yi, v, e in zip(y, vals, errs):
        ax.text(v + e + 0.5, yi, f"{v:.1f}", va="center", fontsize=8.3, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.axvline(best_ref[agg], color=INK2, lw=0.9, zorder=1)
    ax.text(best_ref[agg] + 0.25, len(SYSTEMS) - 0.42, "best baseline", fontsize=7.6, color=INK2)
    ax.set_ylim(-0.6, len(SYSTEMS) - 0.1)
    ax.set_title(title, fontsize=8.6, loc="left")
    ax.set_xlim(0, 35); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Unseen-source nDCG@10")
axes[0].set_yticks(y); axes[0].set_yticklabels([l for l, _, _ in SYSTEMS], fontsize=7.9)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label="untrained or lexical baseline"), Patch(color=ORANGE, label="trained with hard negatives"),
                    Patch(color=AQUA, label="trained without hard negatives")], loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "r2_fig1_averages.png"); plt.close(fig)

# ---------------------------------------------------------------- figure 2: key-name probe
variants = [(V_RAW, "document as released", BLUE), (V_DROP, "the two api_ fields deleted", ORANGE),
            (V_REN, "keys renamed, values kept", AQUA), (V_EMPTY, "keys kept, values emptied", YELLOW)]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
w = 0.2
for k, (v, label, color) in enumerate(variants):
    xs = [i + (k - 1.5) * w for i in range(len(P))]
    vals = [p[v][0] for p in P.values()]
    ax.bar(xs, vals, width=w - 0.025, color=color, label=label)
ax.axhline(0, color=INK, lw=0.6)
short = {"bge-base, hard negatives": "109M bge-base\nhard negatives", "bge-small default, hard negatives (mean of 3 seeds)": "33M default\nhard negatives\n(mean of 3 seeds)",
         "MiniLM, hard negatives": "22M MiniLM\nhard negatives", "bge-small, no hard negatives": "33M bge-small\nno hard negatives", "bge-small, untrained": "33M bge-small\nuntrained"}
ax.set_xticks(range(len(P))); ax.set_xticklabels([short[l] for l in P], fontsize=7.8)
ax.set_ylabel("cosine: query to its correct tool"); ax.set_ylim(-0.06, 0.82)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.8, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(OUT / "r2_fig2_keys.png"); plt.close(fig)


# ---------------------------------------------------------------- html
img = lambda name: (OUT / name).resolve().as_uri()
f1, f2 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}")
gh = gor["gorilla-huggingface"]
default_rr = [rerank[n] for n in SEEDS["default"]]
bb_rr, nohn_rr, un_rr = rerank["train-base-bge-base-s0"], rerank["train-no-hard-negatives-s0"], rerank["bge-small-en-v1.5"]
assert bb_rr[0] == 0 and bb_rr[1] > 0.5 * gh["bgebase_untrained"]                 # 109M: from zero to most of the untrained level
assert all(1.5 * r[0] < r[1] < gh["untrained"] for r in default_rr)             # 33M default: about doubles, stays below untrained
assert abs(nohn_rr[1] - nohn_rr[0]) < 1 and abs(un_rr[1] - un_rr[0]) < 1          # models that did not collapse do not move
rr_rows = "".join(
    f'<tr><td class="l">{label}</td><td class="n">{r[0]:.2f} → {r[1]:.2f}</td><td class="n">{r[2]:.2f} → {r[3]:.2f}</td>'
    f'<td class="n">{r[4]:.2f} → {r[5]:.2f}</td><td class="n">{r[6]:.2f} → {r[7]:.2f}</td></tr>'
    for label, r in [(lab, rerank[n]) for n, lab in (
        [("train-base-bge-base-s0", "109M bge-base, hard negatives")]
        + [(n, f"33M default, hard negatives, seed {n[-1]}") for n in SEEDS["default"]]
        + [("train-base-minilm-s0", "22M MiniLM, hard negatives"),
           ("train-no-hard-negatives-s0", "33M bge-small, no hard negatives"), ("bge-small-en-v1.5", "33M bge-small, untrained")]) if n in rerank])
paired_rows = "".join(
    f'<tr><td class="l">{who} − {lab}</td>{cell(pt(sysname, ref, "queries"))}{cell(pt(sysname, ref, "tasks"))}</tr>'
    for sysname, who in (("default", "Default"), ("no-hard-negatives", "No hard negatives")) for ref, lab in REFS)
paired_rows += f"<tr><td>No hard negatives − default</td>{cell(nohn_vs_default[0])}{cell(nohn_vs_default[1])}</tr>"
live_rows = "".join(
    f'<tr><td class="l">{who} − {lab}</td>{cell(live_tests[(sysname, ref, "ndcg@10")])}{cell(live_tests[(sysname, ref, "recall@5")])}</tr>'
    for sysname, who in (("default", "Default"), ("no-hard-negatives", "No hard negatives"))
    for ref, lab in (("bm25", "BM25"), ("bge-small-en-v1.5", "untrained bge-small"), ("bge-base-en-v1.5", "untrained bge-base")))
wd, wn = WIN[("default", "bge-small-en-v1.5")], WIN[("no-hard-negatives", "bge-small-en-v1.5")]
wdh, wnh = WIN[("default", hyb_ref)], WIN[("no-hard-negatives", hyb_ref)]

CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #0b0b0b; font-size: 10.2pt; line-height: 1.4; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 4px; letter-spacing: -0.01em; }
.sub { color: #52514e; font-size: 10.5pt; margin: 0 0 14px; }
h2 { font-size: 13pt; margin: 18px 0 6px; padding-top: 6px; border-top: 1px solid #e6e5e1; break-after: avoid; }
p { margin: 0 0 7px; }
ul, ol { margin: 0 0 8px 0; padding-left: 18px; } li { margin-bottom: 4px; }
table { border-collapse: collapse; width: 100%; font-size: 9.4pt; margin: 6px 0 10px; }
tr { break-inside: avoid; }
thead { display: table-header-group; }
table.keep { break-inside: avoid; }
h2.pb { break-before: page; border-top: none; padding-top: 0; margin-top: 0; }
td.l { white-space: nowrap; }
th, td { padding: 4px 6px; border-bottom: 1px solid #e6e5e1; text-align: left; vertical-align: top; }
th { color: #52514e; font-weight: 600; border-bottom: 1px solid #b9b8b2; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.dim { color: #8a8984; }
td.ok { color: #18794e; font-weight: 600; white-space: nowrap; } td.warn { color: #b3541e; font-weight: 600; white-space: nowrap; }
figure { margin: 10px 0 12px; break-inside: avoid; }
figure img { width: 100%; height: auto; display: block; }
figcaption { font-size: 9.2pt; color: #52514e; margin-top: 4px; }
code { font-family: Menlo, Consolas, monospace; font-size: 9.2pt; background: #f1f0ec; padding: 0 3px; border-radius: 2px; }
.lead { font-size: 11pt; }
.box { background: #f6f5f2; border-left: 3px solid #2a78d6; padding: 8px 12px; margin: 8px 0 10px; break-inside: avoid; }
.note { font-size: 9.2pt; color: #52514e; }
"""

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ToolShortlist second progress report</title><style>{CSS}</style></head>
<body>
<h1>ToolShortlist: second progress report</h1>
<p class="sub">Review of Stages 0 to 2 and updates since 2 November &nbsp;·&nbsp; Divya Rajput &nbsp;·&nbsp; 17 November 2026</p>

<h2>1. Summary</h2>
<p class="lead">ToolShortlist trains a small text-embedding model to shortlist the right tools for an AI agent out of a large catalogue, and tests whether it beats a lexical search engine (BM25) and off-the-shelf embedding models on tool sources it has never seen. The first report covered the evaluation harness, the baselines and six training runs. <b>No training run has been added since.</b> This period went into a review of the whole project (code, protocol and every reported number) and into re-analysing the existing checkpoints. Two results of the first report read differently afterwards.</p>
<ul>
<li><b>The measurements hold up.</b> The {WORD[len(trained_rescored)]} saved checkpoints were re-scored on a second machine and reproduce the reported unseen-source scores to within {f2(max_diff_trained)} points; the {WORD[len(base_rescored)]} baselines reproduce exactly. No tool from an unseen-source task appears anywhere in the training data, as a positive or as a negative.</li>
<li><b>The headline result depends on how tasks are weighted.</b> Averaged over queries, the default trained model scores {pm(DEF["q"])} nDCG@10 and beats every baseline, as reported. Averaged over the {len(UNSEEN)} tasks, so that each tool source counts once, it scores {pm(DEF["t"])}, below the best baseline ({f2(best_ref["t"])}). The first report gave only the first average for trained models.</li>
<li><b>The model trained without hard negatives is the one that supports the project's claim.</b> It scores {f2(NOHN["q"][0])} over queries and {f2(NOHN["t"][0])} over tasks. Its lead over BM25 and over both untrained embedding models is outside the resampling noise at both levels; over the strongest hybrid it is clear over queries and borderline over tasks. It is a single seed; confirming it is the first priority.</li>
<li><b>The collapse on the Gorilla tasks has a located cause, and it is not the one the first report gave.</b> In the training data, every document with a key starting with <code>api_</code> is one that is never a correct answer. The two BGE models trained with hard negatives learned that cue; Gorilla tools are the only evaluation tools that carry such keys. Renaming two keys in the Gorilla documents, with every value left in place, lifts the 109M model from {f2(bb_rr[0])} to {f2(bb_rr[1])} on the largest Gorilla task and about doubles the score of the 33M default.</li>
<li><b>LiveMCPBench is no longer blank.</b> Under a paired test the model without hard negatives is ahead of BM25 and, on Recall@5, ahead of the untrained model it started from; it is level with an untrained model three times its size. The default model is ahead of nothing (Section 6).</li>
<li><b>Five statements in the first report are corrected</b> (Section 3), and the next steps are re-ordered (Section 8).</li>
</ul>

<h2>2. What the review checked</h2>
<table>
<tr><th style="width:21%">Area</th><th>Check</th><th style="width:13%">Result</th></tr>
<tr><td>Metrics</td><td>nDCG@10, Recall@k and Completeness@10 read against the trec_eval definitions the benchmark uses; the unit tests compare them with <code>pytrec_eval</code> on hand-computed cases</td><td class="ok">sound</td></tr>
<tr><td>Baseline scores</td><td>{len(base_rescored)} baselines re-scored from scratch with the same harness; largest difference from the result files {f2(max_diff_base)} points</td><td class="ok">sound</td></tr>
<tr><td>Trained-model scores</td><td>{len(trained_rescored)} checkpoints trained on Kaggle re-scored on a laptop (different GPU, different library versions); largest difference {f2(max_diff_trained)} points on unseen-source nDCG@10 and {f2(max_diff_trained_live)} on LiveMCPBench nDCG@10</td><td class="ok">sound</td></tr>
<tr><td>Leakage through queries</td><td>The audit removes {audit["train"]["rows_to_exclude"]:,} training rows whose query duplicates an evaluation query; no unseen-source query has a duplicate in training</td><td class="ok">sound</td></tr>
<tr><td>Leakage through tools</td><td>New check. The audit compared evaluation tools with training <i>positives</i> only, but hard negatives are mined from a pool that also holds {pool_neg:,} negative-only documents. {unseen_in_pool} of the {n_unseen:,} unseen-source queries have a correct tool anywhere in that pool</td><td class="ok">sound</td></tr>
<tr><td>How hard the unseen split is</td><td>{novel_tasks} of the {len(UNSEEN)} unseen-source tasks describe their tools in a document layout that never occurs in training, so the split tests new formats, not only new tools</td><td class="ok">strong test</td></tr>
<tr><td>Tool-text renderer</td><td>Before the fix, {fallback_before:,} training documents fell through to raw JSON in the two shortened text modes; after it, {fallback_after_train} of {render_pool:,} do, and none of the {int(corpus_line.group(1)):,} evaluation tools. The two affected ablations can be re-run</td><td class="ok">fixed</td></tr>
<tr><td>Validation split</td><td>Validation tools are held out of the training positives, but they stay in the pool hard negatives are mined from: {f2(heldout_share)}% of mined negatives are validation tools. This touches checkpoint choice within a run only</td><td class="warn">minor flaw</td></tr>
<tr><td>Result files</td><td>They store averages only, so paired tests were impossible without re-scoring. Per-query scores should be stored from now on</td><td class="warn">gap</td></tr>
<tr><td>Text of the first report</td><td>Compared sentence by sentence with the result files</td><td class="warn">5 corrections</td></tr>
</table>

<h2>3. Corrections to the first report</h2>
<ol>
<li><b>"Every run trained with hard negatives scores exactly zero on the three Gorilla tasks."</b> Only the 109M model does (from {f2(gh["bgebase_untrained"])} untrained on gorilla-huggingface, {sizes["gorilla-huggingface"]} queries). The three seeds of the 33M default score {", ".join(f2(x) for x in gh["default"])} there, against {f2(gh["untrained"])} untrained: a collapse, not a zero. The MiniLM run was compared with the wrong reference. Against its own untrained base it moves from {f2(gh["minilm_untrained"])} to {f2(gh["minilm"])} on gorilla-huggingface and from {f2(gp["minilm_untrained"])} to {f2(gp["minilm"])} on gorilla-pytorch, so it does not collapse. Likewise "t-eval-dialog is zero in every trained run": one seed scores {f2(max(gor["t-eval-dialog"]["default"]))}.</li>
<li><b>"The cause is the code-like text in two fields."</b> The code-like text is not the trigger; the names of the two keys are (Section 5).</li>
<li><b>"Each query is pushed from the other 63 tools in the batch plus one hard negative."</b> Every query is scored against all 64 mined negatives in its batch, its own and the other queries', so it sees 63 in-batch negatives and 64 mined ones: 64 of the 128 documents in every training step are mined negatives.</li>
<li><b>"The claim holds on the unseen-source tasks."</b> For the default model this holds under one of two reasonable averages (Section 4).</li>
<li><b>"The ToolRet authors' own checkpoint scores {f1(auth_trained_plain)} on unseen sources, below the untrained version of its base model ({f1(BGEB["q"][0])})."</b> The two numbers use different query formats: the checkpoint was scored on the plain query, the base model with the retrieval prompt its model card recommends. Like for like, the checkpoint changes the unseen-source score by {AUTH["plain"]["unseen_source"]:+.2f} with the plain query and by {AUTH["prefix"]["unseen_source"]:+.2f} in the query format it was trained on, against {AUTH["plain"]["seen_source"]:+.2f} and {AUTH["prefix"]["seen_source"]:+.2f} on seen sources. That its gain falls mostly on sources it has seen stands; that it loses on unseen ones does not.</li>
</ol>

<h2 class="pb">4. The headline under two averages</h2>
<p>The {len(UNSEEN)} unseen-source tasks differ widely in size: the four largest hold {sum(top4) / n_unseen * 100:.0f}% of the {n_unseen:,} queries, and {small_tasks} tasks have 50 queries or fewer. A mean over queries therefore mostly measures a few large sources. The project's claim is about tool <i>sources</i> the model has not seen, which makes the task the natural unit. Figure 1 shows both averages.</p>
<figure><img src="{img("r2_fig1_averages.png")}" alt="Unseen-source nDCG@10 under two averages"><figcaption>Figure 1. Unseen-source nDCG@10 with the query alone, averaged over queries (left, as in the first report) and over tasks (right, each tool source counting once). The vertical line marks the best baseline in each panel. Error bars are the standard deviation over seeds.</figcaption></figure>
<p>The default model gains on large tasks and loses on many small ones. Against the untrained model it started from, it is better on {wd[0]} tasks and worse on {wd[1]} (median change {wd[2]:+.2f}); against the best hybrid, better on {wdh[0]} and worse on {wdh[1]}. The model trained without hard negatives is better than its starting point on {wn[0]} of {len(UNSEEN)} tasks (median {wn[2]:+.2f}) and better than the best hybrid on {wnh[0]}.</p>
<p>Table 1 tests each difference by resampling: queries for the left column, whole tasks for the right. Resampling tasks asks the question the claim poses, whether the difference would survive a different set of tool sources, and with {len(UNSEEN)} tasks it is the stricter test.</p>
<table class="keep">
<tr><th>Difference in unseen-source nDCG@10</th><th class="n">Mean over queries [95% interval]</th><th class="n">Mean over tasks [95% interval]</th></tr>
{paired_rows}
</table>
<p class="note">Table 1. Paired bootstrap, 10,000 resamples. Grey intervals include zero. "Default" is the default configuration, trained with hard negatives, as the per-query mean of its three seeds; "no hard negatives" is one seed, so its intervals do not include seed-to-seed variation (the default's standard deviation over seeds is {f2(DEF["q"][1])}).</p>
<div class="box"><b>Reading.</b> Over queries the default model is ahead of every baseline. Over tasks it cannot be told apart from any of them, including BM25 ({ci(pt("default", "bm25", "tasks"))}) and the untrained model it started from ({ci(pt("default", "bge-small-en-v1.5", "tasks"))}). The model without hard negatives is ahead of BM25, of both untrained embedding models and of the smaller hybrid in both columns; against the strongest hybrid it is ahead over queries and borderline over tasks ({ci(n_task_hyb)}). The claim names BM25 and off-the-shelf embedding models. On present evidence it is <b>supported by the configuration without hard negatives, on one seed, and not robustly by the default</b>.</div>

<h2>5. Why hard negatives hurt: a key-name shortcut</h2>
<p>Hard negatives are plausible wrong tools, mined before training, that each query is pushed away from. In-batch negatives are other queries' correct tools, so a document that is never correct for any query can reach the model only as a mined negative. The mining pool holds {pool_docs:,} documents, of which {pool_neg:,} are never a positive. Of those, {api_pool:,} are ToolBench tools whose layout is identical to that of the positive ToolBench tools except for two key names: <code>api_name</code> and <code>api_description</code> where the positives have <code>name</code> and <code>description</code>. No positive document has a top-level key containing "api". Of the mined negatives, {f1(never_share)}% are never-positive documents and {f1(api_share)}% carry an <code>api_</code> key.</p>
<p>So a model trained with these negatives is repeatedly shown that a key starting with <code>api_</code> marks a wrong answer. In the evaluation corpus the only tools with such keys are the {api_eval_tools:,} tools of the three Gorilla sources (<code>api_call</code>, <code>api_arguments</code>). Figure 2 tests the cue directly on 60 Gorilla queries and their correct tools, by editing the tool documents and re-encoding them.</p>
<figure><img src="{img("r2_fig2_keys.png")}" alt="Effect of renaming two keys in Gorilla documents"><figcaption>Figure 2. Cosine similarity between 60 gorilla-huggingface queries and their correct tools, for four versions of the tool document. Renaming <code>api_call</code> and <code>api_arguments</code> to <code>call</code> and <code>arguments</code> leaves every value, including the code, in place.</figcaption></figure>
<ul>
<li><b>109M model.</b> Renaming the two keys restores the similarity from {PB[V_RAW][0]:.3f} to {PB[V_REN][0]:.3f}, the same as deleting the fields ({PB[V_DROP][0]:.3f}). Keeping the keys and emptying their values does not ({PB[V_EMPTY][0]:.3f}). The trigger is the key names, not the code.</li>
<li><b>33M default.</b> Renaming recovers most of what deleting does ({PD[V_RAW][0]:.2f} to {PD[V_REN][0]:.2f}, against {PD[V_DROP][0]:.2f}), but the documents stay well below the model without hard negatives ({PN[V_RAW][0]:.2f}). The cue is part of the cause here, not all of it.</li>
<li><b>MiniLM.</b> This run did not collapse on the Gorilla tasks (correction 1), and renaming the keys changes nothing for it ({PM[V_RAW][0]:.2f} to {PM[V_REN][0]:.2f}).</li>
<li><b>Controls.</b> The model without hard negatives and the untrained model do not react to any edit. Giving unrelated tools the keys <code>api_name</code> and <code>api_description</code> lowers their similarity in every model trained with hard negatives (by {ctrl_drop["bge-base, hard negatives"][0]:.2f} for the 109M model, {ctrl_drop["bge-small default, hard negatives (mean of 3 seeds)"][0]:.2f} for the 33M default and {ctrl_drop["MiniLM, hard negatives"][0]:.2f} for MiniLM), while a neutral renaming costs {ctrl_drop["bge-base, hard negatives"][1]:.2f}, {ctrl_drop["bge-small default, hard negatives (mean of 3 seeds)"][1]:.2f} and {ctrl_drop["MiniLM, hard negatives"][1]:.2f}.</li>
</ul>
<p>Table 2 repeats the test at full scale: the two keys are renamed in all Gorilla documents, nothing else is touched, and the unseen-source queries are ranked again against the whole corpus.</p>
<table class="keep">
<tr><th>Model</th><th class="n">gorilla-huggingface</th><th class="n">gorilla-pytorch</th><th class="n">gorilla-tensor</th><th class="n">All unseen-source</th></tr>
{rr_rows}
</table>
<p class="note">Table 2. nDCG@10 before → after renaming two keys in the Gorilla documents. A diagnostic, not a system: the edit targets test documents by name and is not a fair way to raise a score.</p>
<p>The 109M model goes from zero to {f2(bb_rr[1])} on gorilla-huggingface, where its untrained base scores {f2(gh["bgebase_untrained"])}. The three seeds of the 33M default about double ({", ".join(f2(r[1]) for r in default_rr)}) but stay below the untrained {f2(gh["untrained"])}. The models that did not collapse do not move.</p>
<div class="box"><b>What is and is not shown.</b> Shown: the cue exists in the data, the two models that collapsed are sensitive to it, the models that did not collapse are not, and removing it restores part of the lost score. Not shown: that mining hard negatives only from tools that are a positive somewhere would prevent it. That needs one training run and is proposed in Section 8. Until then the accurate statement is that hard negatives <i>drawn from this pool</i> hurt, not that hard negatives hurt.</div>

<h2>6. LiveMCPBench</h2>
<p>The first report compared the confidence intervals of separate systems and concluded that nothing could be told apart on this benchmark. A paired test on the same {int(pw["n"])} queries is sharper, because the difficulty of each query cancels out (Table 3).</p>
<table class="keep">
<tr><th>Difference on LiveMCPBench</th><th class="n">nDCG@10 [95% interval]</th><th class="n">Recall@5 [95% interval]</th></tr>
{live_rows}
</table>
<p class="note">Table 3. Paired bootstrap over queries, 10,000 resamples. Grey intervals include zero.</p>
<p>Two things can now be said. The model trained without hard negatives retrieves better than BM25 on both measures, and better than the untrained model it started from on Recall@5 ({ci(LT("no-hard-negatives", "bge-small-en-v1.5", "recall@5"))}); on nDCG@10 the same comparison falls just short ({ci(LT("no-hard-negatives", "bge-small-en-v1.5", "ndcg@10"))}). It cannot be told apart from the untrained 109M model, which is three times its size. The default model is not ahead of any embedding baseline. The gain is in the shortlist, not at the top: Recall@1 is {f1(live_r1["no-hard-negatives"])} without hard negatives against {f1(live("bge-small-en-v1.5", "recall@1"))} untrained.</p>
<p>These are twelve comparisons on {int(pw["n"])} queries and one seed, so they need confirming. The per-query differences have a standard deviation of {f1(pw["sd"])} points on nDCG@10, so a paired comparison resolves about ±{f1(pw["w_n"])} points with {int(pw["n"])} queries, ±{f1(pw["w150"])} with 150 and ±{f1(pw["w300"])} with 300; on Recall@5 the figure for 150 queries is ±{f1(pw_r5["w150"])}. The hand-written set planned at 150 queries could confirm a gain of the size seen here on Recall@5, but not one of the size seen on nDCG@10.</p>

<h2>7. Where the project stands</h2>
<p><b>Strengths.</b> The benchmark was audited before it was trusted, with thresholds fixed in advance, and the split it produced is a hard one. Published numbers were reproduced, and the benchmark authors' own trained model was shown to gain mostly on sources it had seen. Every number regenerates from result files, and the checkpoints reproduce on a second machine. Unexpected results were traced to a mechanism.</p>
<p><b>Weaknesses.</b></p>
<ul>
<li>The claim rests on one seed of one configuration.</li>
<li>The configuration that ships cannot be chosen on the validation split, which ranks the runs in reverse, and the test results of every run have been looked at. No rule for the choice is written down yet.</li>
<li>The evidence on real MCP tools, which the package is for, is one benchmark of {int(pw["n"])} queries with labels this project had to define. On it the best trained model is level with an untrained model three times its size.</li>
<li>The tool text is the raw JSON document. Section 5 shows that a model can latch onto its key names, and the package will index tools in a layout of its own, different from every training layout.</li>
<li>All work since 11 October is uncommitted. Training runs clone the public repository, so the renderer fix has not reached them, and the public history does not yet show the order in which decisions were taken.</li>
<li>Six weeks in, the project is in Stage 2, planned for weeks 2 to 3. The shipping stage is the largest one left.</li>
</ul>

<h2>8. Decisions and next steps</h2>
<ol>
<li><b>Publish the current state</b> (commit and push), so that training runs use the fixed renderer.</li>
<li><b>Write the rule for choosing the shipped configuration before any further result is seen</b> (proposed here; to be fixed in the project brief before the runs below). Both averages are reported for every run. A configuration supports the claim only if it leads every baseline under both. Among configurations with three seeds, the one with the highest mean over queries ships, the measure fixed in Stage 1; LiveMCPBench is reported and never used to choose. Unseen-source ToolRet thereby becomes the selection set, is labelled so, and the hand-written set, frozen first and scored once, is the unbiased number.</li>
<li><b>Closing batch of Stage 2</b>, about {gpu_hours:.1f} GPU-hours of training plus evaluation: seeds 1 and 2 without hard negatives; the two text ablations (name only; name and description), which also test whether plain text removes the key-name cue; and one new run with hard negatives mined only from tools that are a positive somewhere in training, the direct test of Section 5.</li>
<li><b>Store per-query scores</b> with every result file, so that Tables 1 and 3 come out of the standard evaluation.</li>
<li><b>Hand-written MCP set.</b> Keep it outside the evaluated folder until the configuration is frozen, and analyse it with paired tests. At 150 queries it resolves about ±{f1(pw["w150"])} nDCG points; decide whether that is enough or whether a larger public MCP set should be added.</li>
<li><b>Stages 3 and 4</b> as planned, with the shipping stage ordered so that the package, the model card and the browser demo come first.</li>
</ol>
<p class="note">Every number in this report is read from the project's result files or from diagnostic output saved in <code>results/diagnostics/</code>, by the script that drew the figures; sentences that depend on a number are checked against it when the report is built. Unseen-source means the task shares no tool source with the training data under the audit rule of the first report. nDCG@10 is on a 0 to 100 scale throughout.</p>
</body></html>"""
html = re.sub(r"(<table[^>]*>\n)(<tr><th.*?</tr>)", r"\1<thead>\2</thead>", html)
HTML.write_text(html)
print(f"wrote {HTML}")
