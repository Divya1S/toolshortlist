"""Read-only check: after the tooltext fix, which tool documents still render badly
in the name / name_description modes? Prints counts; writes nothing.

A document "falls back" when fields() finds neither a name nor a description,
so render_tool() returns the raw JSON while every other tool is a short string.
"""
import json
from collections import Counter, defaultdict

from toolshortlist.data import iter_toolret_train, load_toolret, load_livemcpbench
from toolshortlist.tooltext import fields


def status(doc):
    name, desc = fields(doc)
    if not name and not desc:
        return "raw-json fallback"
    if not name:
        return "no name (desc only)"
    if not desc:
        return "no description (name only)"
    return "ok"


def signature(doc):
    try:
        d = json.loads(doc)
    except ValueError:
        return "<not json>"
    return "<not dict>" if not isinstance(d, dict) else ",".join(sorted(d)[:6])


# ---- training pool: every distinct document, split by ever-positive vs never-positive
pool, positive = set(), set()
for _, _, positives, negatives in iter_toolret_train():
    pool.update(positives)
    positive.update(positives)
    pool.update(negatives)
print(f"training pool: {len(pool)} distinct documents, {len(positive)} ever a positive")
table = Counter()
bad_sigs = Counter()
for doc in pool:
    s = status(doc)
    table[(s, doc in positive)] += 1
    if s != "ok":
        bad_sigs[(s, signature(doc), doc in positive)] += 1
for s in ("ok", "no description (name only)", "no name (desc only)", "raw-json fallback"):
    print(f"  {s:<28} ever-positive {table[(s, True)]:>6}   never-positive {table[(s, False)]:>6}")
print("  most common non-ok formats (status | first keys | ever-positive? | count):")
for (s, sig, pos), n in bad_sigs.most_common(8):
    print(f"    {s:<28} {sig[:60]:<60} {'pos' if pos else 'neg-only':<8} {n:>6}")

# the same pool under the key lists as they were before the fix
OLD_NAME = ("name", "api_call", "name_for_human")
OLD_DESCRIPTION = ("description", "functionality", "description_for_human", "func_description")
before = [d for d in pool if not any(json.loads(d).get(k) for k in OLD_NAME + OLD_DESCRIPTION)]
print(f"before the fix: raw-json fallback for {len(before)} training documents, of which ever a positive: {sum(d in positive for d in before)}")

# ---- evaluation corpus: per task, share of gold tools that do not render as name + description
audit = json.load(open("results/data_audit.json"))
bench = load_toolret()
index = dict(zip(bench.tool_ids, bench.tool_texts))
corpus = Counter(status(t) for t in bench.tool_texts)
print(f"\nToolRet corpus ({len(bench.tool_texts)} tools): " + ", ".join(f"{k}={v}" for k, v in corpus.most_common()))
per_task = defaultdict(Counter)
for q in bench.queries:
    for g in q.gold:
        per_task[q.group][status(index[g])] += 1
print("tasks whose gold tools do not all render as 'name: description':")
for task, c in sorted(per_task.items(), key=lambda kv: -(sum(kv[1].values()) - kv[1]["ok"]) / sum(kv[1].values())):
    total = sum(c.values())
    if c["ok"] < total:
        print(f"  {task:<26} gold {total:>5} | " + ", ".join(f"{k} {v}" for k, v in c.items() if k != "ok"))

live = load_livemcpbench()
print(f"\nLiveMCPBench ({len(live.tool_texts)} tools): "
      + ", ".join(f"{k}={v}" for k, v in Counter(status(t) for t in live.tool_texts).most_common()))
