"""How often do code-like strings (dotted calls such as foo.bar(...)) occur in training documents,
split by whether the document is ever a positive?"""
import re
from collections import Counter
from toolshortlist.data import load_toolret, iter_toolret_train
CALL = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*\(")  # e.g. torch.hub.load(  AutoModel.from_pretrained(
docs, positive = {}, set()
for _, _, pos, neg in iter_toolret_train():
    for d in pos: docs[d] = 1; positive.add(d)
    for d in neg: docs.setdefault(d, 1)
c = Counter()
for d in docs:
    code = bool(CALL.search(d))
    c[("positive" if d in positive else "never positive", "code-like" if code else "plain")] += 1
print("training pool documents:")
for k in sorted(c): print(f"  {k[0]:<15} {k[1]:<10} {c[k]:>6}")
rows = Counter()
for _, _, pos, neg in iter_toolret_train():
    rows["rows"] += 1
    rows["rows with a code-like positive"] += any(CALL.search(d) for d in pos)
    rows["rows with a code-like dataset negative"] += any(CALL.search(d) for d in neg)
print({k: v for k, v in rows.items()})
bench = load_toolret()
idx = dict(zip(bench.tool_ids, bench.tool_texts))
by_task = Counter(); n = Counter()
for q in bench.queries:
    n[q.group] += 1
    by_task[q.group] += any(CALL.search(idx[g]) for g in q.gold)
print("\neval tasks whose gold tools contain code-like calls:")
for t in sorted(by_task, key=lambda t: -by_task[t] / n[t]):
    if by_task[t]: print(f"  {t:<24} {by_task[t]/n[t]*100:5.1f}% of {n[t]} queries")
print("unseen queries in gorilla tasks:", sum(n[t] for t in n if t.startswith("gorilla")), "of", sum(n[t] for t in bench.splits["code"] + bench.splits["web"] + bench.splits["customized"] if False) or "see audit")
