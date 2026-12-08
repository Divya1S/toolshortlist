"""Counterfactual for the Gorilla collapse: rename two keys in the Gorilla documents and re-rank.

Every Gorilla document in the evaluation corpus has the keys `api_call` and `api_arguments`. This
re-encodes those documents with the keys renamed to `call` and `arguments` (values untouched, all other
documents untouched), puts them back into the full corpus and re-scores the three Gorilla tasks.

This is a diagnostic of the mechanism, not a system: the edit targets test documents by name.
Prints numbers; writes nothing. Needs the corpus embeddings that perquery.py caches.

usage: uv run python -I scripts/diagnostics/key_rerank.py <result name> [...]
"""
import json, sys
import numpy as np
from toolshortlist.data import load_toolret
from toolshortlist.evaluate import DEPTH, build_retriever, load_config, ranked_keys
from toolshortlist.metrics import score_query

TASKS = ["gorilla-huggingface", "gorilla-pytorch", "gorilla-tensor"]
RENAME = {"api_call": "call", "api_arguments": "arguments"}


def spec_for(name):
    if name.startswith("train-"):
        spec = load_config(f"runs/{name}/eval.toml")["retriever"]
        spec["model"] = f"runs/{name}/model"
        return spec
    return load_config(f"configs/{name}.toml")["retriever"]


bench = load_toolret()
unseen = set(json.load(open("results/data_audit.json"))["unseen_source_tasks"])
gorilla = [i for i, doc in enumerate(bench.tool_texts) if bench.tool_ids[i].startswith("gorilla_")]
renamed = [json.dumps({RENAME.get(k, k): v for k, v in json.loads(bench.tool_texts[i]).items()}) for i in gorilla]
queries = [q for q in bench.queries if q.group in unseen]
print(f"# key_rerank.py: {len(gorilla)} Gorilla documents re-encoded with {RENAME}; {len(queries)} unseen-source queries re-ranked over {len(bench.tool_texts)} tools")


def scores_by_task(retriever):
    positions = retriever.search([q.text for q in queries], DEPTH, None)
    per_task, everything = {t: [] for t in TASKS}, []
    for q, row in zip(queries, positions):
        s = score_query(ranked_keys(row, bench.tool_keys), q.gold)["ndcg@10"]
        everything.append(s)
        if q.group in per_task:
            per_task[q.group].append(s)
    return {t: 100 * float(np.mean(v)) for t, v in per_task.items()}, 100 * float(np.mean(everything))


for name in sys.argv[1:]:
    retriever = build_retriever(spec_for(name))
    retriever.index(bench.tool_texts)  # cached by perquery.py
    before, before_all = scores_by_task(retriever)
    edited = retriever.doc_embeddings.copy()
    edited[gorilla] = retriever.encode(renamed)
    retriever.doc_embeddings = edited
    after, after_all = scores_by_task(retriever)
    cells = " | ".join(f"{t} {before[t]:5.2f} -> {after[t]:5.2f}" for t in TASKS)
    print(f"{name:<30} {cells} | all unseen {before_all:5.2f} -> {after_all:5.2f}", flush=True)
