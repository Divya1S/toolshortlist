"""Which document formats (JSON key signatures) are in the training pool only as negatives,
and which evaluation tasks have gold tools in those formats?"""
import json
from collections import Counter, defaultdict
from toolshortlist.data import load_toolret, iter_toolret_train

def signature(doc):
    try:
        d = json.loads(doc)
    except Exception:
        return "<not json>"
    return "<not dict>" if not isinstance(d, dict) else ",".join(sorted(d)[:6])

tools, positive_ids = {}, set()  # keyed by the document text: the training set carries no tool ids
for _, _, positives, negatives in iter_toolret_train():
    for doc in positives:
        tools[doc] = doc; positive_ids.add(doc)
    for doc in negatives:
        tools.setdefault(doc, doc)
print(f"training pool: {len(tools)} tools, {len(positive_ids)} ever a positive")
n_tools, n_pos = Counter(), Counter()
for tid, doc in tools.items():
    s = signature(doc); n_tools[s] += 1; n_pos[s] += tid in positive_ids
print("\ntraining formats (first 6 keys) | tools | ever positive | never positive")
never = set()
for s, n in n_tools.most_common(14):
    print(f"  {s[:70]:<70} {n:>6} {n_pos[s]:>6} {n-n_pos[s]:>6}")
    if n_pos[s] == 0: never.add(s)
never |= {s for s in n_tools if n_pos[s] == 0}
print(f"\n{len(never)} formats appear only as negatives, covering {sum(n_tools[s] for s in never)} tools")

bench = load_toolret()
index = dict(zip(bench.tool_ids, bench.tool_texts))
rows = defaultdict(Counter)
for q in bench.queries:
    for g in q.gold:
        s = signature(index[g])
        rows[q.group]["gold"] += 1
        rows[q.group]["never-positive format"] += s in never
        rows[q.group]["format absent from training"] += s not in n_tools
print("\neval task | gold labels | in a never-positive training format | in a format absent from training")
for task, c in sorted(rows.items(), key=lambda kv: -kv[1]["never-positive format"] / kv[1]["gold"]):
    print(f"  {task:<24} {c['gold']:>5} {c['never-positive format']/c['gold']*100:6.1f}% {c['format absent from training']/c['gold']*100:6.1f}%")
print("\nexample never-positive formats:")
for s in sorted(never, key=lambda s: -n_tools[s])[:5]:
    print(f"  {n_tools[s]:>6} tools: {s}")
