"""Two-page summary of the progress report, from numbers.json (figures.py) and the saved diagnostics.
usage: python3 build_summary.py <repo root> <figures dir> <out.html> [font-size-pt]"""
import json, re, sys
from pathlib import Path

ROOT, FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FONT = sys.argv[4] if len(sys.argv) > 4 else "9.9"
N = json.load(open(FIG / "numbers.json"))
A, T, B = N["audit"], N["trained"], N["baselines"]
TD, MCP, PT, G = N["train_data"], N["livemcpbench"], N["pertask"], N["gorilla"]

rank_txt = (ROOT / "results/diagnostics/gorilla-rankings.txt").read_text()
probe_txt = (ROOT / "results/diagnostics/gorilla-probe.txt").read_text()
def block(txt, label):
    return re.search(rf"== {re.escape(label)}.*?(?=\n== |\Z)", txt, re.S).group(0)
def grab(txt, pattern):
    m = re.search(pattern, txt); assert m, pattern; return float(m.group(1))
gh = lambda blk: re.search(r"-- gorilla-huggingface.*?(?=\n-- |\Z)", blk, re.S).group(0)
cos_trained = grab(gh(block(rank_txt, "trained-bge-base")), r"mean gold ([-\d.]+)")
cos_untrained = grab(gh(block(rank_txt, "untrained-bge-base")), r"mean gold ([-\d.]+)")
pb = block(probe_txt, "trained-bge-base")
drop_cos = grab(pb, r"drop api_call, api_arguments\s+gold cos\s+([-\d.]+)")

def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pm(cfg, key):
    t = T[cfg]; return f"{t[key]:.2f} ± {t[key + '_sd']:.2f}" if t["seeds"] > 1 else f"{t[key]:.2f}"
best_hybrid = max(B[k]["unseen"] for k in B if k.startswith("rrf"))
best_untrained_dense = max(B[k]["unseen"] for k in ("all-MiniLM-L6-v2", "bge-small-en-v1.5", "bge-base-en-v1.5"))
gain_default = T["default"]["unseen"] - B["bge-small-en-v1.5"]["unseen"]
gain_bgebase = T["base-bge-base"]["unseen"] - B["bge-base-en-v1.5"]["unseen"]
gor_share = PT["gorilla_queries"] / PT["unseen_queries"] * 100
seed_mcp = ", ".join(f1(json.load(open(ROOT / "results" / f"{n}.json"))["benchmarks"]["livemcpbench"]["settings"]["query"]["all"]["query_mean"]["ndcg@10"] * 100) for n in N["seeds"]["default"])
img = lambda name: (FIG / name).resolve().as_uri()

CSS = """
@page { size: A4; margin: 15mm 15mm 15mm 15mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #0b0b0b; font-size: FONTpt; line-height: 1.38; margin: 0; }
h1 { font-size: 15pt; margin: 0 0 2px; letter-spacing: -0.01em; }
.sub { color: #52514e; font-size: 10.5pt; margin: 0 0 10px; }
h2 { font-size: 11.5pt; margin: 8px 0 3px; padding-top: 4px; border-top: 1px solid #e6e5e1; break-after: avoid; }
p { margin: 0 0 5px; }
ul { margin: 0 0 5px 0; padding-left: 16px; } li { margin-bottom: 2px; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 4px 0 6px; }
th, td { padding: 2.5px 5px; border-bottom: 1px solid #e6e5e1; text-align: left; vertical-align: top; }
th { color: #52514e; font-weight: 600; border-bottom: 1px solid #b9b8b2; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
figure { margin: 4px auto 6px; break-inside: avoid; }
figure img { width: 100%; height: auto; display: block; }
figcaption { font-size: 8.8pt; color: #52514e; margin-top: 3px; }
.box { background: #f6f5f2; border-left: 3px solid #2a78d6; padding: 6px 10px; margin: 6px 0 8px; break-inside: avoid; }
.note { font-size: 8.6pt; color: #52514e; }
.pb { break-before: page; }
""".replace("FONT", FONT)

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ToolShortlist summary</title><style>{CSS}</style></head>
<body>
<h1>ToolShortlist: a small trained retriever that shortlists tools for AI agents</h1>
<p class="sub">Divya Rajput</p>

<h2>What the project is</h2>
<p>An AI agent that can call hundreds or thousands of tools must first find the few that fit its request. ToolShortlist trains a small text-embedding model (22 to 110 million parameters) to do that shortlisting on a CPU, and tests the claim that such a model beats a lexical search engine (BM25) and off-the-shelf embedding models on tool sources it has never seen. Of the five stages, Stages 0 and 1 (evaluation harness, leakage audit, baselines) are complete and Stage 2 (training) is in progress with six runs finished. Evaluation runs on a laptop and training on Kaggle GPU sessions.</p>

<h2>Data and protocol</h2>
<ul>
<li><b>ToolRet</b>, the main benchmark: {N["toolret"]["queries"]:,} queries across 35 tasks, each searched against the same {N["toolret"]["tools"]:,} tools. Its training set ({A["train"]["rows"]:,} rows) shares sources with the evaluation set, so a fixed audit rule classified every task before training: {len(A["seen_source_tasks"])} tasks are <i>seen-source</i>, {len(A["unseen_source_tasks"])} are <i>unseen-source</i>, and {A["train"]["rows_to_exclude"]:,} training rows that duplicate evaluation data were removed. All headline numbers use the unseen-source tasks only ({PT["unseen_queries"]:,} queries).</li>
<li><b>LiveMCPBench</b>, a secondary benchmark of real agent tasks over live tool servers: {MCP["queries"]} usable queries, {MCP["tools"]} tools, with bootstrap 95% confidence intervals.</li>
<li><b>Metric:</b> nDCG@10 with the query alone, averaged over queries. Test data never touches training, negative mining, checkpoint selection or hyper-parameter choice.</li>
</ul>

<h2>Stage 1: baselines</h2>
<p>On the unseen-source tasks BM25 scores {f1(B["bm25"]["unseen"])}, the best untrained embedding model {f1(best_untrained_dense)} and the best BM25-plus-embedding hybrid {f1(best_hybrid)}. The checkpoint the ToolRet authors trained themselves scores {f1(B["paper-toolret-trained-bge-base"]["unseen"])}, <i>below</i> the untrained version of its own base model ({f1(B["bge-base-en-v1.5"]["unseen"])}); it gains {f1(B["paper-toolret-trained-bge-base"]["seen"] - B["bge-base-en-v1.5"]["seen"])} points on seen sources and loses {f1(B["bge-base-en-v1.5"]["unseen"] - B["paper-toolret-trained-bge-base"]["unseen"])} on unseen ones, the signature of a model that memorised its training sources. The published BM25 and MiniLM numbers were reproduced to within 0.2 points.</p>

<h2>Stage 2: training</h2>
<p>Contrastive (InfoNCE) training, batches of 64 queries, each pushed from the other 63 tools in the batch plus one mined <i>hard negative</i>; one epoch over {TD["train_rows"]:,} queries; checkpoint chosen on {TD["validation_rows"]:,} validation queries whose tools are held out. Each ablation changes one thing from the default.</p>
<table>
<tr><th>Run</th><th>Base model</th><th>Change</th><th class="n">Seeds</th><th class="n">Unseen nDCG@10</th><th class="n">Seen nDCG@10</th><th class="n">LiveMCPBench nDCG@10</th></tr>
<tr><td>default</td><td>bge-small (33M)</td><td>—</td><td class="n">{T["default"]["seeds"]}</td><td class="n">{pm("default", "unseen")}</td><td class="n">{pm("default", "seen")}</td><td class="n">{pm("default", "mcp")}</td></tr>
<tr><td>base-minilm</td><td>all-MiniLM-L6-v2 (22M)</td><td>smaller base</td><td class="n">{T["base-minilm"]["seeds"]}</td><td class="n">{pm("base-minilm", "unseen")}</td><td class="n">{pm("base-minilm", "seen")}</td><td class="n">{pm("base-minilm", "mcp")}</td></tr>
<tr><td>base-bge-base</td><td>bge-base (109M)</td><td>larger base</td><td class="n">{T["base-bge-base"]["seeds"]}</td><td class="n">{pm("base-bge-base", "unseen")}</td><td class="n">{pm("base-bge-base", "seen")}</td><td class="n">{pm("base-bge-base", "mcp")}</td></tr>
<tr><td>no-hard-negatives</td><td>bge-small (33M)</td><td>no hard negatives</td><td class="n">{T["no-hard-negatives"]["seeds"]}</td><td class="n">{pm("no-hard-negatives", "unseen")}</td><td class="n">{pm("no-hard-negatives", "seen")}</td><td class="n">{pm("no-hard-negatives", "mcp")}</td></tr>
<tr><td>BM25</td><td>—</td><td>untrained</td><td class="n"></td><td class="n">{f2(B["bm25"]["unseen"])}</td><td class="n">{f2(B["bm25"]["seen"])}</td><td class="n">{f2(B["bm25"]["mcp"])}</td></tr>
<tr><td>best hybrid</td><td>BM25 + bge-base (RRF)</td><td>untrained</td><td class="n"></td><td class="n">{f2(best_hybrid)}</td><td class="n">{f2(B["rrf-bm25-bge-base-en-v1.5"]["seen"])}</td><td class="n">{f2(B["rrf-bm25-bge-base-en-v1.5"]["mcp"])}</td></tr>
</table>

<h2>Key findings</h2>
<ul>
<li><b>The central claim holds on unseen sources.</b> Training lifts the 33M model by {f1(gain_default)} points to {pm("default", "unseen")}, above BM25, every untrained model and every hybrid; the standard deviation over three seeds is {f2(T["default"]["unseen_sd"])}. Seen-source scores rise far more ({pm("default", "seen")} against {f2(B["bge-small-en-v1.5"]["seen"])}), as expected where sources overlap with training. The gain is uneven: {PT["higher"]} of the {PT["tasks"]} unseen-source tasks improve and {PT["lower"]} get worse.</li>
<li><b>A three-times larger base model did not help.</b> bge-base gains only {f1(gain_bgebase)} points ({pm("base-bge-base", "unseen")}) and ends below the 33M model. The 22M MiniLM gains the most and lands within one standard deviation of the default.</li>
<li><b>Validation cannot choose between configurations.</b> Validation nDCG@10 ranks the runs in the reverse of their unseen-source order, because the validation split comes from the training distribution. It picks the checkpoint within a run only; the rule for which configuration ships will be written down before any further test data is examined.</li>
<li><b>Removing hard negatives improved the unseen score</b> to {pm("no-hard-negatives", "unseen")} (one seed so far; two confirmation seeds are queued). Tracing why led to the finding below.</li>
</ul>
<figure style="width:72%"><img src="{img("fig2_trained.png")}" alt="Trained versus untrained models on unseen-source tasks"><figcaption>Figure 1. Unseen-source nDCG@10 before and after training; the error bar is the standard deviation over {T["default"]["seeds"]} seeds.</figcaption></figure>
<div class="box"><p><b>Negative finding: mined hard negatives collapse one family of tools.</b> Every run trained with hard negatives scores exactly zero on three tasks whose tools come from the Gorilla benchmark ({PT["gorilla_queries"]} of {PT["unseen_queries"]:,} unseen queries, {gor_share:.1f}%), where the untrained models score {f1(G["gorilla-huggingface"]["bge-small, untrained"])}, {f1(G["gorilla-pytorch"]["bge-small, untrained"])} and {f1(G["gorilla-tensor"]["bge-small, untrained"])}. Rebuilding the rankings shows the gold tools are ignored rather than narrowly beaten: their cosine similarity to the query averages {cos_trained:.3f} after training against {cos_untrained:.3f} before. Re-encoding edited documents with the trained weights isolates the cause to the two fields holding the code-like API call and its arguments; deleting them restores the similarity to {drop_cos:.2f}. It is not a length effect (cutting documents to 128 tokens changes nothing); code-like text occurs in only 61 of the {TD["tools"]:,} training tools. The run without hard negatives does not collapse (Figure 2). A standard training practice taught the model to reject a whole document format on unseen sources, and the validation split could not detect it.</p></div>
<figure style="width:68%"><img src="{img("fig4_gorilla.png")}" alt="The collapsed tasks across runs"><figcaption>Figure 2. nDCG@10 on the three Gorilla tasks and t-eval-dialog. t-eval-dialog is zero in every trained run for a different reason: near-duplicate tools from a seen training source crowd out its gold tools.</figcaption></figure>
<p><b>LiveMCPBench is inconclusive.</b> The three default seeds score {seed_mcp} nDCG@10, the untrained bge-base {f1(B["bge-base-en-v1.5"]["mcp"])}, and every 95% interval overlaps every other; with 94 queries the benchmark can only detect differences of roughly ten points.</p>

<h2>What comes next</h2>
<ul>
<li><b>Finish Stage 2:</b> two more seeds without hard negatives, two ablations on how much of each tool's text is embedded, a written rule for which configuration ships.</li>
<li><b>Stage 3:</b> error analysis with failure categories fixed in advance, a small hand-written test set, a hosted language model as reference judge.</li>
<li><b>Stages 4 and 5:</b> a CPU package and demo on the frozen model with measured laptop latency, then the write-up including the negative results.</li>
</ul>
</body></html>
"""
OUT.write_text(html)
print("wrote", OUT, len(html), "chars")
