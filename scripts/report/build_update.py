"""A shorter report for one update: selected sections of the full second report under its own summary.

It runs build_report2.py first and reuses its numbers, figures, tables and guards, so a short report
cannot disagree with the full one (docs/Report2-full.pdf).

  part 1  docs/Report2.pdf  the review, the corrections to the first report, the headline under two averages
  part 2  docs/Report3.pdf  why hard negatives hurt: the key-name shortcut

usage: python3 scripts/report/build_update.py <repo root> <out dir> <out.html> [part, default 1]
"""
import re, runpy, sys
from pathlib import Path

ROOT, OUT, HTML = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PART = sys.argv[4] if len(sys.argv) > 4 else "1"
DATE = {"1": "17 November 2026", "2": "1 December 2026"}[PART]  # the day each report was sent
OUT.mkdir(parents=True, exist_ok=True)
sys.argv = ["build_report2.py", str(ROOT), str(OUT), str(OUT / "report2-full.html")]
N = runpy.run_path(str(Path(__file__).with_name("build_report2.py")))
f1, f2, pm, WORD = N["f1"], N["f2"], N["pm"], N["WORD"]

head, *parts = re.split(r"(?=<h2[ >])", N["html"])
sections = {re.search(r"<h2[^>]*>\d+\. (.*?)</h2>", part).group(1): part for part in parts}


def swap(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old)
    return text.replace(old, new)


head = swap(head, "Review of Stages 0 to 2 and updates since 2 November &nbsp;·&nbsp; ", "")  # author and date only
head = swap(head, "17 November 2026", DATE)

if PART == "1":
    DEF, NOHN, best_ref, UNSEEN = N["DEF"], N["NOHN"], N["best_ref"], N["UNSEEN"]
    corrections = swap(sections["Corrections to the first report"],
                       "The code-like text is not the trigger; the names of the two keys are (Section 5).",
                       "A follow-up test does not support this explanation. The cause is the subject of the next update.")
    summary = f"""<h2>1. Summary</h2>
<p class="lead">ToolShortlist trains a small text-embedding model to shortlist the right tools for an AI agent out of a large catalogue, and tests whether it beats a lexical search engine (BM25) and off-the-shelf embedding models on tool sources it has never seen. The first report covered the evaluation harness, the baselines and six training runs. <b>No training run has been added since.</b> Before running more experiments, the first results were checked end to end: the code, the protocol and every reported number. This report gives what that check found about the measurements and about the headline result. The cause of the hard-negative result and the live-agent benchmark follow in later updates.</p>
<ul>
<li><b>The measurements hold up.</b> The {WORD[len(N["trained_rescored"])]} saved checkpoints were re-scored on a second machine and reproduce the reported unseen-source scores to within {f2(N["max_diff_trained"])} points; the {WORD[len(N["base_rescored"])]} baselines reproduce exactly. No tool from an unseen-source task appears anywhere in the training data, as a positive or as a negative.</li>
<li><b>The headline result depends on how tasks are weighted.</b> Averaged over queries, the default trained model scores {pm(DEF["q"])} nDCG@10 and beats every baseline, as reported. Averaged over the {len(UNSEEN)} tasks, so that each tool source counts once, it scores {pm(DEF["t"])}, below the best baseline ({f2(best_ref["t"])}). The first report gave only the first average for trained models.</li>
<li><b>The model trained without hard negatives is the one that supports the project's claim.</b> It scores {f2(NOHN["q"][0])} over queries and {f2(NOHN["t"][0])} over tasks. Its lead over BM25 and over both untrained embedding models is outside the resampling noise at both levels; over the strongest hybrid it is clear over queries and borderline over tasks. It is a single seed; confirming it is the first priority.</li>
<li><b>Five statements in the first report are corrected</b> (Section 3).</li>
</ul>

"""
    next_steps = """<h2>5. Next steps</h2>
<ol>
<li><b>Publish the current state</b> of the repository, so that training runs use the fixed renderer.</li>
<li><b>Write down the rule for choosing the final configuration</b> before any further result is seen. Both averages will be reported for every run, and a configuration will be said to support the claim only if it leads every baseline under both.</li>
<li><b>Confirm the result without hard negatives</b> with seeds 1 and 2, and re-run the two text ablations (name only; name and description).</li>
<li><b>Store per-query scores</b> with every result file, so that Table 1 comes out of the standard evaluation.</li>
</ol>
"""
    html = (head + summary + sections["What the review checked"] + corrections
            + sections["The headline under two averages"] + next_steps + "\n</body></html>")
    assert "Section 5" not in html.replace("5. Next steps", "")

else:  # part 2: the cause of the hard-negative result
    gh, bb, seeds_rr, nohn_rr, un_rr = N["gh"], N["bb_rr"], N["default_rr"], N["nohn_rr"], N["un_rr"]
    head = swap(head, "ToolShortlist: second progress report", "ToolShortlist: third progress report")
    head = swap(head, "ToolShortlist second progress report", "ToolShortlist third progress report")
    after = sorted(r[1] for r in seeds_rr)
    assert bb[1] < gh["bgebase_untrained"] and after[-1] < gh["untrained"]      # the renaming restores part, not all
    assert max(abs(nohn_rr[1] - nohn_rr[0]), abs(un_rr[1] - un_rr[0])) < 1       # models that did not collapse do not move

    body = sections["Why hard negatives hurt: a key-name shortcut"]
    body = swap(body, "<h2>5. Why hard negatives hurt", "<h2>2. Why hard negatives hurt")
    body = swap(body, "Figure 2", "Figure 1", 2)
    body = swap(body, "Table 2", "Table 1", 2)
    body = swap(body, "(correction 1)", "(second report, Section 3)")
    body = swap(body, "is proposed in Section 8", "is proposed in Section 3")
    body = swap(body, "<figure><img", '<figure style="width:86%;margin-left:auto;margin-right:auto"><img')  # page 2 then holds figure, bullets and table

    summary = f"""<h2>1. Summary</h2>
<p class="lead">The first report found that models trained with mined hard negatives lose three evaluation tasks whose tools come from the Gorilla benchmark. On the largest of them, gorilla-huggingface, the 109M model fell from {f2(gh["bgebase_untrained"])} to {f2(gh["bgebase"])} nDCG@10, and the three seeds of the 33M default from {f2(gh["untrained"])} to between {f2(min(gh["default"]))} and {f2(max(gh["default"]))}. The first report put this down to the code-like text in those tool documents, and the second report noted that this explanation did not hold up. This report gives the cause. <b>No training run has been added since the first report.</b></p>
<ul>
<li><b>The training data contains a cue.</b> In the pool that hard negatives are mined from, all {N["api_pool"]:,} documents with a key starting with <code>api_</code> are never a correct answer, and no correct document has such a key. Of the mined negatives, {f1(N["api_share"])}% carry one. In the evaluation corpus the only tools with such keys are the {N["api_eval_tools"]:,} Gorilla tools.</li>
<li><b>The models that collapsed learned it.</b> Renaming two keys in the Gorilla documents, with every value left in place, lifts the 109M model from {f2(bb[0])} to {f2(bb[1])} on gorilla-huggingface and about doubles the score of the 33M default. A model trained without hard negatives does not react to the renaming, and neither does an untrained one.</li>
<li><b>It is part of the cause, not all of it.</b> After the renaming the 109M model is still below its untrained level ({f2(bb[1])} against {f2(gh["bgebase_untrained"])}), and so is the 33M default ({f2(after[0])} to {f2(after[-1])} across seeds, against {f2(gh["untrained"])}).</li>
<li><b>The finding is narrower than the first report's.</b> Hard negatives drawn from this pool hurt. Whether hard negatives hurt once the pool is cleaned is open, and one training run answers it (Section 3).</li>
</ul>

"""
    next_steps = """<h2>3. What this changes</h2>
<ol>
<li><b>One training run is added.</b> Hard negatives will be mined only from tools that are a correct answer somewhere in training, so that no document reaches the model only as a negative. If the cue is the cause, the collapse should not appear in this run.</li>
<li><b>The two text ablations become a second test.</b> They show the model a tool's name, or its name and description, as plain text, so no key name reaches it at all.</li>
<li><b>The tool text for the final model is an open choice.</b> A tool catalogue in use carries whatever key names its author chose. Whether the final model should read plain text instead of the raw JSON document will be decided on the text ablations.</li>
</ol>
<p>These runs, and the two further seeds without hard negatives listed in the second report, are still to be made.</p>
"""
    html = head + summary + body + next_steps + "\n</body></html>"
    assert not re.search(r"Figure 2|Table [23]|Section [5-8]|correction 1", html)

HTML.write_text(html)
print(f"wrote {HTML}")
