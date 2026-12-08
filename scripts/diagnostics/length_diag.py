"""Gold cosine and rank by gold-document token length, for one model's cached embeddings.

usage: uv run python -I length_diag.py <label> <docs.npy> <queries.npy> <results.json> <tokenizer.json>
       uv run python -I length_diag.py <label> config:<eval.toml> <results.json> <tokenizer.json>
"""
import hashlib, json, sys
from collections import defaultdict
import numpy as np
from tokenizers import Tokenizer
from toolshortlist.data import load_toolret
from toolshortlist.evaluate import load_config, build_retriever
from toolshortlist.retrievers import format_queries

label, src = sys.argv[1], sys.argv[2]
bench = load_toolret()
if src.startswith("config:"):
    r = build_retriever(load_config(src[7:])["retriever"])
    def cached(texts):
        digest = hashlib.sha256(json.dumps([r.model_name, r.revision, r.pooling, r.max_length, r.precision, texts]).encode()).hexdigest()
        return np.load(r.cache_dir / f"{digest[:32]}.npy")
    D = cached(bench.tool_texts)
    Q = cached(format_queries([q.text for q in bench.queries], None, r.query_template, r.query_template_inst))
    results, tok_path = sys.argv[3], sys.argv[4]
else:
    D, Q = np.load(src), np.load(sys.argv[3])
    results, tok_path = sys.argv[4], sys.argv[5]
ref = json.load(open(results))["benchmarks"]["toolret"]["settings"]["query"]["groups"]
tok = Tokenizer.from_file(tok_path); tok.no_truncation(); tok.no_padding()
lengths = []
for start in range(0, len(bench.tool_texts), 500):  # chunked: 44k Encoding objects at once exhausts memory
    lengths.extend(len(e.ids) for e in tok.encode_batch(bench.tool_texts[start:start + 500]))
lengths = np.array(lengths)
print(f"== {label}: corpus token lengths: median {np.median(lengths):.0f}, >256: {(lengths>256).mean()*100:.1f}%, >512: {(lengths>512).mean()*100:.1f}%")

index = {t: i for i, t in enumerate(bench.tool_ids)}
scores = Q @ D.T
bins = [(0, 128), (129, 256), (257, 512), (513, 10**9)]
stats = defaultdict(list)
per_task = defaultdict(lambda: {"n": 0, "long256": 0, "long512": 0, "cos": []})
for i, q in enumerate(bench.queries):
    gidx = [index[g] for g in q.gold]
    g = max(gidx, key=lambda d: scores[i, d])  # best-scoring gold
    cos = scores[i, g]
    rank = int((scores[i] > cos).sum()) + 1
    L = lengths[g]
    for lo, hi in bins:
        if lo <= L <= hi:
            stats[(lo, hi)].append((cos, rank))
    t = per_task[q.group]
    t["n"] += 1; t["long256"] += L > 256; t["long512"] += L > 512; t["cos"].append(cos)
print("gold length bin | queries | mean gold cos | median gold rank | gold in top-10")
for b in bins:
    rows = stats[b]
    if not rows: continue
    c = np.array([r[0] for r in rows]); k = np.array([r[1] for r in rows])
    print(f"{b[0]:>4}-{min(b[1],9999):<4} | {len(rows):>5} | {c.mean():.3f} | {np.median(k):>6.0f} | {(k<=10).mean()*100:5.1f}%")
print("\ntask | queries | gold >256 tok | gold >512 tok | mean gold cos | nDCG@10")
for task, t in sorted(per_task.items(), key=lambda kv: -kv[1]["long256"] / kv[1]["n"]):
    print(f"{task:<24} {t['n']:>5} {t['long256']/t['n']*100:6.1f}% {t['long512']/t['n']*100:6.1f}% {np.mean(t['cos']):.3f} {ref[task]['ndcg@10']*100:6.2f}")
