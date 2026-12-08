"""Why do trained models score exactly 0 on some ToolRet tasks?

usage: uv run python -I zero_diag.py <label> <docs.npy> <queries.npy> <results.json> [task ...]
       uv run python -I zero_diag.py <label> config:<eval.toml> <results.json> [task ...]
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from toolshortlist.data import load_toolret
from toolshortlist.evaluate import load_config, build_retriever, ranked_keys
from toolshortlist.metrics import score_query, mean
from toolshortlist.retrievers import format_queries

label, src = sys.argv[1], sys.argv[2]
bench = load_toolret()
if src.startswith("config:"):
    r = build_retriever(load_config(src[7:])["retriever"])
    def cached(texts):
        digest = hashlib.sha256(json.dumps([r.model_name, r.revision, r.pooling, r.max_length, r.precision, texts]).encode()).hexdigest()
        f = r.cache_dir / f"{digest[:32]}.npy"
        assert f.exists(), f"cache miss for {len(texts)} texts"
        return np.load(f)
    D = cached(bench.tool_texts)
    Q = cached(format_queries([q.text for q in bench.queries], None, r.query_template, r.query_template_inst))
    results, tasks = sys.argv[3], sys.argv[4:]
else:
    D, Q = np.load(src), np.load(sys.argv[3])
    results, tasks = sys.argv[4], sys.argv[5:]
ref = json.load(open(results))["benchmarks"]["toolret"]["settings"]["query"]["groups"]

scores = Q @ D.T  # (queries, docs)
top = np.argsort(-scores, axis=1)[:, :100]
ids = bench.tool_ids
print(f"== {label}: docs {D.shape}, queries {Q.shape}")

# global hubness
top10 = top[:, :10]
print(f"all queries: distinct docs in union of top-10 = {len(set(top10.ravel().tolist()))} of {len(ids)}; "
      f"most common top-1 doc appears {Counter(top[:, 0].tolist()).most_common(1)[0][1]} times")

for task in tasks:
    qi = [i for i, q in enumerate(bench.queries) if q.group == task]
    ndcg = mean([score_query(ranked_keys(top[i], bench.tool_keys), bench.queries[i].gold)["ndcg@10"] for i in qi])
    gold_ranks, gold_cos, top1_cos, hits = [], [], [], Counter()
    for i in qi:
        gold = bench.queries[i].gold
        gidx = [ids.index(g) for g in gold]
        order = np.argsort(-scores[i])
        rank = {int(d): int(p) + 1 for p, d in enumerate(order)}
        gold_ranks.append(min(rank[g] for g in gidx))
        gold_cos.append(max(scores[i, g] for g in gidx))
        top1_cos.append(scores[i, order[0]])
        hits.update(top10[i].tolist())
    gr = np.array(gold_ranks)
    print(f"\n-- {task}: {len(qi)} queries | nDCG@10 here {ndcg*100:.2f} vs results.json {ref[task]['ndcg@10']*100:.2f}")
    print(f"   best gold rank: median {np.median(gr):.0f}, <=10: {(gr<=10).mean()*100:.1f}%, <=100: {(gr<=100).mean()*100:.1f}%, >1000: {(gr>1000).mean()*100:.1f}%")
    print(f"   cosine: mean gold {np.mean(gold_cos):.3f}, mean top-1 {np.mean(top1_cos):.3f}; distinct docs in top-10 union {len(hits)}; top-1 shared by {Counter(top[qi,0].tolist()).most_common(1)[0][1]} queries")
    common = hits.most_common(3)
    for d, c in common:
        print(f"   frequent top-10 doc ({c}x): id={ids[d]} | {bench.tool_texts[d][:160]!r}")
    for i in qi[:2]:
        g = next(iter(bench.queries[i].gold))
        print(f"   q: {bench.queries[i].text[:150]!r}")
        print(f"     gold id={g} rank={gold_ranks[qi.index(i)]} | {bench.tool_texts[ids.index(g)][:160]!r}")
        print(f"     top1 id={ids[top[i,0]]} | {bench.tool_texts[top[i,0]][:160]!r}")
