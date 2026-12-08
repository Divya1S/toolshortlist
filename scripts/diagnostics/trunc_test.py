"""Does the document length cap explain the collapse? Encode gold docs at several max_lengths with real weights.

usage: uv run python -I trunc_test.py <label> <model_dir_or_name> <revision_or_-> <query_template> <tasks,comma> <lengths,comma>
"""
import sys
import numpy as np
from toolshortlist.data import load_toolret
from toolshortlist.retrievers import DenseRetriever

label, model, revision, template, tasks, lengths = sys.argv[1:7]
revision = None if revision == "-" else revision
tasks, lengths = tasks.split(","), [int(x) for x in lengths.split(",")]
bench = load_toolret()
index = {t: i for i, t in enumerate(bench.tool_ids)}
per_task = {}
for task in tasks:
    qs = [q for q in bench.queries if q.group == task][:60]
    docs = sorted({index[g] for q in qs for g in q.gold})
    per_task[task] = (qs, docs)
all_docs = sorted({d for qs, docs in per_task.values() for d in docs})
pos = {d: i for i, d in enumerate(all_docs)}
print(f"== {label}: {len(all_docs)} gold docs, {sum(len(qs) for qs, _ in per_task.values())} queries")
for L in lengths:
    r = DenseRetriever(model, revision=revision, pooling="cls", max_length=L, query_template=template,
                       batch_size=16, cache_dir="cache/diagnostics")
    D = r.encode([bench.tool_texts[d] for d in all_docs])
    line = []
    for task, (qs, docs) in per_task.items():
        Q = r.encode([template.format(query=q.text) for q in qs])
        S_ = Q @ D.T
        gold = np.mean([max(S_[i, pos[index[g]]] for g in q.gold) for i, q in enumerate(qs)])
        # how often the best gold beats every non-gold doc of this small pool
        wins = np.mean([max(S_[i, pos[index[g]]] for g in q.gold) >= np.max(S_[i]) for i, q in enumerate(qs)])
        line.append(f"{task}: gold cos {gold:.3f}, gold top-1 in pool {wins*100:.0f}%")
    print(f"  max_length {L:>3} | " + " | ".join(line))
