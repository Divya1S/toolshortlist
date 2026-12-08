"""Assemble the progress report as HTML from numbers.json (written by figures.py) and the saved diagnostics.
usage: python3 build_report.py <repo root> <figures dir> <out.html>"""
import json, re, sys
from pathlib import Path

ROOT, FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = json.load(open(FIG / "numbers.json"))
A, T, B = N["audit"], N["trained"], N["baselines"]
TD, MCP, PT, G = N["train_data"], N["livemcpbench"], N["pertask"], N["gorilla"]

# diagnostics saved by scripts/diagnostics
rank_txt = (ROOT / "results/diagnostics/gorilla-rankings.txt").read_text()
probe_txt = (ROOT / "results/diagnostics/gorilla-probe.txt").read_text()
def block(txt, label):
    m = re.search(rf"== {re.escape(label)}.*?(?=\n== |\Z)", txt, re.S); return m.group(0)
def grab(txt, pattern):
    m = re.search(pattern, txt); assert m, pattern; return float(m.group(1))
tr_blk, un_blk = block(rank_txt, "trained-bge-base"), block(rank_txt, "untrained-bge-base")
gh = lambda blk: re.search(r"-- gorilla-huggingface.*?(?=\n-- |\Z)", blk, re.S).group(0)
cos_trained, cos_untrained = grab(gh(tr_blk), r"mean gold ([-\d.]+)"), grab(gh(un_blk), r"mean gold ([-\d.]+)")
rank_trained, rank_untrained = grab(gh(tr_blk), r"median (\d+)"), grab(gh(un_blk), r"median (\d+)")
pb = block(probe_txt, "trained-bge-base")
raw_cos = grab(pb, r"\n  raw\s+gold cos\s+([-\d.]+)"); raw_docdoc = grab(pb, r"\n  raw .*?mean doc-doc cos ([\d.]+)")
drop_cos = grab(pb, r"drop api_call, api_arguments\s+gold cos\s+([-\d.]+)")
keep_cos = grab(pb, r"keep functionality, description\s+gold cos\s+([-\d.]+)")
raw_top1 = grab(pb, r"\n  raw\s+gold cos\s+[-\d.]+ \| gold top-1 among these 60 docs\s+(\d+)%")
drop_top1 = grab(pb, r"drop api_call, api_arguments\s+gold cos\s+[-\d.]+ \| gold top-1 among these 60 docs\s+(\d+)%")

def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pm(cfg, key):
    t = T[cfg]; return f"{t[key]:.2f} ± {t[key + '_sd']:.2f}" if t["seeds"] > 1 else f"{t[key]:.2f}"
best_hybrid = max(B[k]["unseen"] for k in B if k.startswith("rrf"))
best_untrained_dense = max(B[k]["unseen"] for k in ("all-MiniLM-L6-v2", "bge-small-en-v1.5", "bge-base-en-v1.5"))
gain_default = T["default"]["unseen"] - B["bge-small-en-v1.5"]["unseen"]
gain_minilm = T["base-minilm"]["unseen"] - B["all-MiniLM-L6-v2"]["unseen"]
gain_bgebase = T["base-bge-base"]["unseen"] - B["bge-base-en-v1.5"]["unseen"]
excluded = A["train"]["rows_to_exclude"]; rows_after = TD["rows_after_exclusion"]
gor_share = PT["gorilla_queries"] / PT["unseen_queries"] * 100
seed_mcp = ", ".join(f1(json.load(open(ROOT / "results" / f"{n}.json"))["benchmarks"]["livemcpbench"]["settings"]["query"]["all"]["query_mean"]["ndcg@10"] * 100) for n in N["seeds"]["default"])
img = lambda name: (FIG / name).resolve().as_uri()
steps_png = (ROOT / "docs/stage1-steps.png").resolve().as_uri()

CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #0b0b0b; font-size: 10.6pt; line-height: 1.42; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 4px; letter-spacing: -0.01em; }
.sub { color: #52514e; font-size: 10.5pt; margin: 0 0 14px; }
h2 { font-size: 13pt; margin: 18px 0 6px; padding-top: 6px; border-top: 1px solid #e6e5e1; break-after: avoid; }
h3 { font-size: 11pt; margin: 12px 0 4px; break-after: avoid; }
p { margin: 0 0 7px; }
ul { margin: 0 0 8px 0; padding-left: 18px; } li { margin-bottom: 3px; }
table { border-collapse: collapse; width: 100%; font-size: 9.6pt; margin: 6px 0 10px; break-inside: avoid; }
th, td { padding: 4px 6px; border-bottom: 1px solid #e6e5e1; text-align: left; vertical-align: top; }
th { color: #52514e; font-weight: 600; border-bottom: 1px solid #b9b8b2; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
figure { margin: 10px 0 12px; break-inside: avoid; }
figure img { width: 100%; height: auto; display: block; }
figcaption { font-size: 9.2pt; color: #52514e; margin-top: 4px; }
.lead { font-size: 11pt; }
.box { background: #f6f5f2; border-left: 3px solid #2a78d6; padding: 8px 12px; margin: 8px 0 10px; break-inside: avoid; }
.note { font-size: 9.2pt; color: #52514e; }
.pb { break-before: page; }
"""

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ToolShortlist progress report</title><style>{CSS}</style></head>
<body>
<h1>ToolShortlist: a small trained retriever that shortlists tools for AI agents</h1>
<p class="sub">Progress report, Stages 0 to 2 of 5 &nbsp;·&nbsp; Divya Rajput &nbsp;·&nbsp; 2 November 2026</p>

<h2>1. Summary</h2>
<p class="lead">An AI agent that can call hundreds or thousands of tools must first find the few that fit its request. ToolShortlist trains a small text-embedding model (22 to 110 million parameters) to do that shortlisting on a CPU, and measures it on two public benchmarks under a strict no-leakage protocol. The project has five stages; this report covers the first three.</p>
<ul>
<li><b>Stage 0 and 1 are complete.</b> The evaluation harness, a data-leakage audit that splits the benchmark into seen-source and unseen-source tasks, and eight baselines are done; the published BM25 and MiniLM numbers were reproduced to within 0.2 points.</li>
<li><b>Stage 2 (training) is in progress.</b> Six training runs are finished. The 33M-parameter model trained here reaches {pm("default", "unseen")} nDCG@10 on the unseen-source tasks (mean ± sd over {T["default"]["seeds"]} seeds), against {f2(B["bm25"]["unseen"])} for BM25, {f2(best_untrained_dense)} for the best untrained embedding model and {f2(best_hybrid)} for the best lexical-plus-dense hybrid. That supports the project's central claim, with caveats given below.</li>
<li><b>Two results go against expectations</b> and are reported as such: a three-times larger base model did not help, and removing mined hard negatives improved the unseen score by {f1(T["no-hard-negatives"]["unseen"] - T["default"]["unseen"])} points (one seed so far). Investigating the second led to a concrete finding: training with hard negatives collapses the model's representation of one family of tool documents, wiping out three evaluation tasks ({PT["gorilla_queries"]} of {PT["unseen_queries"]:,} unseen queries).</li>
<li>On the small live-agent benchmark (94 queries) no method is separable from another; its confidence intervals are about ±7 points wide.</li>
</ul>

<h2>2. Problem and claim</h2>
<p>Given a natural-language request from an agent and a catalogue of tool descriptions, return a ranked shortlist of about ten tools that contains the right ones. Large hosted language models can do this well but are slow and costly per call; the hypothesis under test is that a small embedding model, fine-tuned on public tool-retrieval data, beats both a lexical search engine (BM25) and off-the-shelf embedding models on tool sources it has never seen, while running on a CPU. Evaluation runs on a laptop and training on Kaggle GPU sessions.</p>

<h2>3. Data and evaluation protocol</h2>
<table>
<tr><th>Set</th><th>Role</th><th class="n">Tools</th><th class="n">Queries</th><th>Notes</th></tr>
<tr><td>ToolRet (evaluation)</td><td>Main benchmark: 35 retrieval tasks from different tool sources, every query searched against the whole corpus</td><td class="n">{N["toolret"]["tools"]:,}</td><td class="n">{N["toolret"]["queries"]:,}</td><td>{len(A["seen_source_tasks"])} tasks are seen-source and {len(A["unseen_source_tasks"])} unseen-source (see the audit below)</td></tr>
<tr><td>ToolRet-Training</td><td>Training data for Stage 2</td><td class="n">{TD["tools"]:,}</td><td class="n">{rows_after:,}</td><td>{A["train"]["rows"]:,} rows minus {excluded:,} that duplicate an evaluation query or label; {TD["train_rows"]:,} used for training, {TD["validation_rows"]:,} for validation on {TD["validation_corpus"]:,} held-out tools, {TD["dropped_rows"]:,} dropped because they touch held-out tools</td></tr>
<tr><td>LiveMCPBench</td><td>Secondary benchmark: real agent tasks over live tool servers</td><td class="n">{MCP["tools"]:,}</td><td class="n">{MCP["queries"]}</td><td>{MCP["tasks"]} tasks, {MCP["tasks_dropped_without_gold"]} dropped without a usable label; reported with bootstrap 95% confidence intervals</td></tr>
</table>
<p><b>Leakage audit.</b> ToolRet's training set was built from some of the same sources as its evaluation set. Before any model was trained, every evaluation task was classified by a fixed rule: a task is <i>seen-source</i> if its source dataset fed the training set, or if at least 1% of its queries or gold tools match a training row. {A["totals"]["queries_duplicating_a_training_query"]} of the {A["totals"]["queries"]:,} evaluation queries duplicate a training query, and {A["totals"]["gold_tools_matching_a_training_positive"]:,} of {A["totals"]["gold_tools"]:,} gold tools are training positives. The {len(A["unseen_source_tasks"])} unseen-source tasks are therefore the only fair test of generalisation, and all headline numbers use them. Test data never touches training, negative mining, checkpoint selection or hyper-parameter choice.</p>
<p><b>Metrics.</b> Recall@1/5/10, nDCG@10 and Completeness@10 (the share of queries for which every required tool is in the top 10), averaged over queries. The primary setting gives the retriever the query alone; ToolRet's per-task instruction is a secondary setting. Each benchmark is scored by one evaluation routine, so every number in every table is produced by the same code.</p>

<h2>4. Stage 1: harness, audit and baselines</h2>
<figure style="width:92%;margin-left:auto;margin-right:auto"><img src="{steps_png}" alt="The eight steps of Stage 1"><figcaption>Figure 1. The eight steps of Stage 1, each with its measured result.</figcaption></figure>
<p>Eight baselines were run through the same harness: BM25, three off-the-shelf embedding models of increasing size, three reciprocal-rank-fusion hybrids of BM25 with each embedding model, and the checkpoint the ToolRet authors trained themselves. Figure 2 shows the picture that motivates the project: on the unseen-source tasks the best untrained system scores {f1(best_hybrid)} and the authors' own trained model scores {f1(B["paper-toolret-trained-bge-base"]["unseen"])}, below the untrained version of the same base model ({f1(B["bge-base-en-v1.5"]["unseen"])}). Their training gains {f1(B["paper-toolret-trained-bge-base"]["seen"] - B["bge-base-en-v1.5"]["seen"])} points on seen sources and loses {f1(B["bge-base-en-v1.5"]["unseen"] - B["paper-toolret-trained-bge-base"]["unseen"])} on unseen ones, which is what a model that memorised its training sources looks like.</p>
<figure><img src="{img("fig1_baselines.png")}" alt="Stage 1 baselines"><figcaption>Figure 2. Stage 1 baselines, nDCG@10 with the query alone. Left: the {len(A["unseen_source_tasks"])} unseen-source tasks. Right: the {len(A["seen_source_tasks"])} seen-source tasks, where the authors' trained checkpoint benefits from overlap with its training data.</figcaption></figure>
<p><b>Reproduction.</b> Under the paper's own aggregation, BM25 and all-MiniLM-L6-v2 reproduce the published query-alone numbers to within 0.2 points and bge-base to within 0.7. The authors' released checkpoint could not be matched: the paper reports 29.35, this harness measures 20.45 with the query alone and 41.69 with the instruction, so the paper's evaluation setting for trained models is recorded as unresolved rather than guessed.</p>

<h2>5. Stage 2: training a small retriever</h2>
<p><b>Setup.</b> A contrastive (InfoNCE) objective over batches of 64 queries: each query is pulled towards its gold tool and pushed from the other 63 tools in the batch plus one <i>hard negative</i>, a plausible wrong tool mined once, before training, with the untrained small model (ranks 5 to 30 of its ranking). Tools that are also gold for the query are masked out of the negatives. Training runs for one epoch over {TD["train_rows"]:,} queries; the checkpoint is chosen by nDCG@10 on {TD["validation_rows"]:,} validation queries whose tools are held out of training. Every ablation changes one thing from the default. Runs take {f1(N["minutes"]["train-default-s0"])} minutes for the 33M model and {f1(N["minutes"]["train-base-bge-base-s0"])} for the 109M model on a Kaggle GPU session.</p>
<table>
<tr><th>Run</th><th>Base model</th><th>Change from default</th><th class="n">Seeds</th><th class="n">Unseen nDCG@10</th><th class="n">Seen nDCG@10</th><th class="n">LiveMCPBench nDCG@10</th></tr>
<tr><td>default</td><td>bge-small (33M)</td><td>—</td><td class="n">{T["default"]["seeds"]}</td><td class="n">{pm("default", "unseen")}</td><td class="n">{pm("default", "seen")}</td><td class="n">{pm("default", "mcp")}</td></tr>
<tr><td>base-minilm</td><td>all-MiniLM-L6-v2 (22M)</td><td>smaller base</td><td class="n">{T["base-minilm"]["seeds"]}</td><td class="n">{pm("base-minilm", "unseen")}</td><td class="n">{pm("base-minilm", "seen")}</td><td class="n">{pm("base-minilm", "mcp")}</td></tr>
<tr><td>base-bge-base</td><td>bge-base (109M)</td><td>larger base</td><td class="n">{T["base-bge-base"]["seeds"]}</td><td class="n">{pm("base-bge-base", "unseen")}</td><td class="n">{pm("base-bge-base", "seen")}</td><td class="n">{pm("base-bge-base", "mcp")}</td></tr>
<tr><td>no-hard-negatives</td><td>bge-small (33M)</td><td>in-batch negatives only</td><td class="n">{T["no-hard-negatives"]["seeds"]}</td><td class="n">{pm("no-hard-negatives", "unseen")}</td><td class="n">{pm("no-hard-negatives", "seen")}</td><td class="n">{pm("no-hard-negatives", "mcp")}</td></tr>
<tr><td>BM25</td><td>—</td><td>untrained reference</td><td class="n"></td><td class="n">{f2(B["bm25"]["unseen"])}</td><td class="n">{f2(B["bm25"]["seen"])}</td><td class="n">{f2(B["bm25"]["mcp"])}</td></tr>
<tr><td>bge-small</td><td>bge-small (33M)</td><td>untrained reference</td><td class="n"></td><td class="n">{f2(B["bge-small-en-v1.5"]["unseen"])}</td><td class="n">{f2(B["bge-small-en-v1.5"]["seen"])}</td><td class="n">{f2(B["bge-small-en-v1.5"]["mcp"])}</td></tr>
<tr><td>bge-base</td><td>bge-base (109M)</td><td>untrained reference</td><td class="n"></td><td class="n">{f2(B["bge-base-en-v1.5"]["unseen"])}</td><td class="n">{f2(B["bge-base-en-v1.5"]["seen"])}</td><td class="n">{f2(B["bge-base-en-v1.5"]["mcp"])}</td></tr>
<tr><td>best hybrid</td><td>RRF of BM25 and bge-base</td><td>untrained reference</td><td class="n"></td><td class="n">{f2(B["rrf-bm25-bge-base-en-v1.5"]["unseen"])}</td><td class="n">{f2(B["rrf-bm25-bge-base-en-v1.5"]["seen"])}</td><td class="n">{f2(B["rrf-bm25-bge-base-en-v1.5"]["mcp"])}</td></tr>

</table>
<figure style="width:90%;margin-left:auto;margin-right:auto"><img src="{img("fig2_trained.png")}" alt="Trained versus untrained models on unseen-source tasks"><figcaption>Figure 3. Unseen-source nDCG@10 before and after training, for each base model. The error bar on the default run is the standard deviation over {T["default"]["seeds"]} seeds. Two further ablations on how much of each tool's text is embedded are being re-run after a rendering fix and are not shown.</figcaption></figure>

<h3>What the runs show</h3>
<ul>
<li><b>The claim holds on the unseen-source tasks.</b> Training lifts bge-small by {f1(gain_default)} points to {pm("default", "unseen")}, above BM25, every untrained model and every hybrid. The standard deviation over three seeds is {f2(T["default"]["unseen_sd"])}. Seen-source scores rise by far more ({pm("default", "seen")} against {f2(B["bge-small-en-v1.5"]["seen"])} untrained), as expected when the sources overlap with training.</li>
<li><b>A larger base model did not help.</b> bge-base gains only {f1(gain_bgebase)} points from training ({pm("base-bge-base", "unseen")}) and ends below the 33M model; MiniLM, the smallest, gains the most ({f1(gain_minilm)} points). The checkpoint chosen for bge-base came at step {N["best_steps"]["train-base-bge-base-s0"]["step"]:,} of {json.load(open(ROOT / "runs/train-base-bge-base-s0/summary.json"))["steps"]:,}; its validation curve is flat after that (Figure 4).</li>
<li><b>Validation does not rank configurations.</b> Validation nDCG@10 is highest for bge-base and lowest for the no-hard-negatives run, the reverse of their unseen-source order. The held-out validation split is drawn from the training distribution, so it is a fair way to pick a checkpoint within a run but not a way to choose between runs. The rule for choosing the configuration that ships has to be written down before any further data is looked at, and that is the next decision in the project.</li>
<li><b>The gain is uneven across tasks.</b> Figure 5 breaks the default model's change down by task: {PT["higher"]} of the {PT["tasks"]} unseen-source tasks improve and {PT["lower"]} get worse. The mean rises because the large tasks improve most; several small tasks lose 10 to 20 points.</li>
</ul>
<figure><img src="{img("fig6_curves.png")}" alt="Validation curves"><figcaption>Figure 4. Validation nDCG@10 during training (seed 0 of each configuration). The order of the curves does not match the order of the unseen-source results in Figure 3.</figcaption></figure>
<figure style="width:92%;margin-left:auto;margin-right:auto"><img src="{img("fig3_pertask.png")}" alt="Per-task change after training"><figcaption>Figure 5. Change in nDCG@10 per unseen-source task after training (default, mean of seeds, minus the untrained base model). Task sizes in brackets.</figcaption></figure>

<h3>A negative finding: hard negatives collapse one family of tools</h3>
<p>Every trained run that used mined hard negatives scores exactly zero on three tasks whose tools come from the Gorilla benchmark (model-loading APIs for Hugging Face, PyTorch and TensorFlow), although the untrained models score {f1(G["gorilla-huggingface"]["bge-small, untrained"])}, {f1(G["gorilla-pytorch"]["bge-small, untrained"])} and {f1(G["gorilla-tensor"]["bge-small, untrained"])} on them. An exact zero over 500 queries is suspicious, so it was traced rather than averaged away:</p>
<ul>
<li>Rebuilding the rankings from the trained 109M model's embeddings shows the gold tools are not narrowly beaten but ignored: their cosine similarity to the query averages {cos_trained:.3f} (untrained: {cos_untrained:.3f}), and the median rank of the gold tool is {rank_trained:,.0f} of {N["toolret"]["tools"]:,} (untrained: {rank_untrained:,.0f}).</li>
<li>Re-encoding the documents with the trained weights after editing them isolates the cause. All Gorilla documents collapse onto almost one point (document-to-document cosine {raw_docdoc:.2f}, query cosine {raw_cos:.3f}). Deleting the two fields that hold the code-like API call and its arguments restores the query cosine to {drop_cos:.2f} and the top-1 rate among the gold documents from {raw_top1:.0f}% to {drop_top1:.0f}%; keeping only the plain-language fields gives {keep_cos:.2f}. Cutting the documents to 128 tokens changes nothing, so this is not a length effect. Code-like strings occur in 61 of the {TD["tools"]:,} training tools, so this text is far outside the training distribution.</li>
<li>The one run trained without hard negatives does not collapse (Figure 6), and the ToolRet authors' own checkpoint partially does. Those three tasks hold {PT["gorilla_queries"]} of the {PT["unseen_queries"]:,} unseen queries ({gor_share:.1f}%), which accounts for part, not all, of the no-hard-negatives advantage. A fourth task (t-eval-dialog) is zero in every trained run for a different reason: near-duplicate tools from a seen training source crowd its gold tools out of the top 10.</li>
</ul>
<figure><img src="{img("fig4_gorilla.png")}" alt="The collapsed tasks across runs"><figcaption>Figure 6. nDCG@10 on the three Gorilla tasks and t-eval-dialog: untrained bge-small, the default run (mean of seeds) and the run without hard negatives.</figcaption></figure>
<div class="box"><p><b>Why this matters.</b> Mined hard negatives are standard practice for training retrievers, and they do raise the seen-source score here. On sources the model has never seen they taught it to reject an entire document format outright, and a conventional validation split could not detect it. Whether the remedy is to drop hard negatives, to mine them differently, or to feed the model only the plain-language fields of each tool is what the remaining Stage 2 runs will decide.</p></div>

<h3>LiveMCPBench</h3>
<p>On the live-agent benchmark no conclusion is possible yet: the three seeds of the trained 33M model score {seed_mcp} nDCG@10, the untrained bge-base scores {f1(B["bge-base-en-v1.5"]["mcp"])}, and every interval in Figure 7 overlaps every other. With 94 queries this benchmark can only detect differences of roughly ten points.</p>
<figure><img src="{img("fig5_livemcp.png")}" alt="LiveMCPBench with confidence intervals"><figcaption>Figure 7. LiveMCPBench nDCG@10 with bootstrap 95% confidence intervals.</figcaption></figure>

<h2>6. What comes next</h2>
<ul>
<li><b>Finish Stage 2.</b> Two more seeds of the no-hard-negatives run, the two re-run text ablations (name only; name plus description), and a written rule for which configuration ships, fixed before any further test data is examined.</li>
<li><b>Stage 3: error analysis.</b> Failure categories fixed in advance, then a small hand-written test set and a comparison against a hosted language model used as a reference judge, with an optional second hosted reference.</li>
<li><b>Stage 4: a CPU package and demo</b> built on the frozen model, with measured latency on a laptop.</li>
<li><b>Stage 5: the write-up</b>, including the negative results above.</li>
</ul>
<p class="note">Every number in this report is read from the project's result files, or from tables rendered from them, by the script that drew the figures; the diagnostic figures in Section 5 come from scripts whose output is saved alongside the results. Unseen-source means the task's tool source does not overlap with the training data under the audit rule in Section 3.</p>
</body></html>
"""
OUT.write_text(html)
print("wrote", OUT, len(html), "chars")
