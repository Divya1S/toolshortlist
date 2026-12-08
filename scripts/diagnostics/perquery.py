"""Per-query scores for systems that already have a results file, so differences can be tested on paired queries.

results/*.json hold averages only. This re-scores the same systems (baselines from configs/, trained
checkpoints from runs/<name>/model) with the same harness, checks the averages against the results file,
and saves the per-query scores under cache/diagnostics/perquery/. It scores no new system.

usage: uv run python -I scripts/diagnostics/perquery.py <result name> [...]
"""
import json, sys, time
from pathlib import Path
import numpy as np
from toolshortlist.data import load_livemcpbench, load_toolret
from toolshortlist.evaluate import DEPTH, build_retriever, load_config, ranked_keys
from toolshortlist.metrics import score_query

OUT = Path("cache/diagnostics/perquery")
OUT.mkdir(parents=True, exist_ok=True)


def spec_for(name):
    if name.startswith("train-"):
        spec = load_config(f"runs/{name}/eval.toml")["retriever"]
        spec["model"] = f"runs/{name}/model"  # eval.toml holds the Kaggle path of the checkpoint
        return spec
    return load_config(f"configs/{name}.toml")["retriever"]


unseen = set(json.load(open("results/data_audit.json"))["unseen_source_tasks"])
benches = {"toolret": load_toolret(), "livemcpbench": load_livemcpbench()}
for name in sys.argv[1:]:
    out = OUT / f"{name}.json"
    if out.exists():
        print(f"{name}: already saved", flush=True)
        continue
    started = time.time()
    retriever = build_retriever(spec_for(name))
    saved = {}
    for bench_name, bench in benches.items():
        retriever.index(bench.tool_texts)
        positions = retriever.search([q.text for q in bench.queries], DEPTH, None)
        scores = [score_query(ranked_keys(row, bench.tool_keys), q.gold) for q, row in zip(bench.queries, positions)]
        saved[bench_name] = {m: [s[m] for s in scores] for m in ("ndcg@10", "recall@10", "recall@5")}
    out.write_text(json.dumps(saved))
    ref = json.load(open(f"results/{name}.json"))["benchmarks"]
    here = np.mean([s for s, q in zip(saved["toolret"]["ndcg@10"], benches["toolret"].queries) if q.group in unseen])
    there = ref["toolret"]["settings"]["query"]["splits"]["unseen_source"]["query_mean"]["ndcg@10"]
    live_here = np.mean(saved["livemcpbench"]["ndcg@10"])
    live_there = ref["livemcpbench"]["settings"]["query"]["all"]["query_mean"]["ndcg@10"]
    print(f"{name:<34} unseen nDCG@10 here {100*here:.2f} vs results file {100*there:.2f} | "
          f"LiveMCPBench here {100*live_here:.2f} vs {100*live_there:.2f} | {time.time()-started:.0f}s", flush=True)
