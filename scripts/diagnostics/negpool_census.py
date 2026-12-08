"""Read-only check: are evaluation tools from UNSEEN-source tasks present in the training
pool (the tool table train.py mines hard negatives from) as negative-only documents?

The audit matches evaluation gold tools against training POSITIVES only. train.py's tool
table also holds every released negative, and mine_hard_negatives() indexes the whole table.
Prints counts; writes nothing.
"""
import json
import re
from collections import Counter, defaultdict

from toolshortlist.audit import parse_tool
from toolshortlist.data import iter_toolret_train, load_toolret

audit = json.load(open("results/data_audit.json"))
unseen_tasks, seen_tasks = set(audit["unseen_source_tasks"]), set(audit["seen_source_tasks"])
exclude = set(json.load(open("results/train_exclude_ids.json")))

# the pool exactly as train.py builds it (rows after exclusion)
pool, positive = set(), set()
for row_id, _, positives, negatives in iter_toolret_train():
    if row_id in exclude:
        continue
    pool.update(positives); positive.update(positives); pool.update(negatives)
never = pool - positive
canon = lambda doc: parse_tool(doc)[0]
never_canon = {canon(d) for d in never}
pos_canon = {canon(d) for d in positive}
print(f"training pool after exclusion: {len(pool)} documents; {len(positive)} ever positive; {len(never)} negative-only")

bench = load_toolret()
text = dict(zip(bench.tool_ids, bench.tool_texts))
source = lambda tool_id: re.sub(r"_tool_\d+$", "", tool_id)

by_source = defaultdict(Counter)
for tool_id, doc in text.items():
    c = canon(doc)
    by_source[source(tool_id)]["tools"] += 1
    by_source[source(tool_id)]["negative-only in training pool"] += c in never_canon and c not in pos_canon
    by_source[source(tool_id)]["training positive"] += c in pos_canon
print("\ncorpus tools by id prefix | tools | identical to a training positive | identical to a negative-only training doc")
for s, c in sorted(by_source.items(), key=lambda kv: -kv[1]["negative-only in training pool"]):
    if c["negative-only in training pool"] or c["training positive"]:
        print(f"  {s:<28} {c['tools']:>6} {c['training positive']:>6} {c['negative-only in training pool']:>6}")
print(f"  (sources with neither: {sum(1 for c in by_source.values() if not c['negative-only in training pool'] and not c['training positive'])})")

# per evaluation task: gold tools that are negative-only training documents
rows = defaultdict(Counter)
gold_sets = defaultdict(set)
for q in bench.queries:
    hit = [canon(text[g]) in never_canon and canon(text[g]) not in pos_canon for g in q.gold]
    rows[q.group]["queries"] += 1
    rows[q.group]["queries with a gold tool that is a negative-only training doc"] += any(hit)
    rows[q.group]["queries whose every gold tool is one"] += all(hit)
    for g, h in zip(q.gold, hit):
        gold_sets[q.group].add(g)
        if h:
            gold_sets[q.group + "|hit"].add(g)
print("\ntask | split | queries | queries with >=1 gold tool negative-only in training pool | all gold | distinct gold tools | of which in pool")
tot = Counter()
for task, c in sorted(rows.items(), key=lambda kv: -kv[1]["queries with a gold tool that is a negative-only training doc"] / kv[1]["queries"]):
    split = "unseen" if task in unseen_tasks else "seen"
    a = c["queries with a gold tool that is a negative-only training doc"]
    tot[split + " queries"] += c["queries"]; tot[split + " affected"] += a
    if a:
        print(f"  {task:<24} {split:<6} {c['queries']:>5} {a:>5} ({100*a/c['queries']:5.1f}%) {c['queries whose every gold tool is one']:>5} "
              f"{len(gold_sets[task]):>5} {len(gold_sets[task + '|hit']):>5}")
print(f"\nunseen-source queries with a gold tool that is a negative-only training document: {tot['unseen affected']} of {tot['unseen queries']}")
print(f"seen-source queries with one: {tot['seen affected']} of {tot['seen queries']}")

# which evaluation sources have documents with a top-level api_* key (the keys of the negative-only toolbench format)?
api_pool = sum(any(k.startswith("api_") for k in json.loads(d)) for d in never)
api_pos = sum(any(k.startswith("api_") for k in json.loads(d)) for d in positive)
print(f"\ntraining pool documents with a top-level api_* key: {api_pool} negative-only, {api_pos} ever positive")
with_api = Counter()
for tool_id, doc in text.items():
    try:
        keys = json.loads(doc)
    except ValueError:
        continue
    if isinstance(keys, dict) and any(k.startswith("api_") for k in keys):
        with_api[source(tool_id)] += 1
print("evaluation sources with a top-level api_* key: " + ", ".join(f"{s} {n}/{by_source[s]['tools']}" for s, n in sorted(with_api.items())))
print(f"evaluation tools with one: {sum(with_api.values())}, all from gorilla sources: {all(s.startswith('gorilla') for s in with_api)}")
