"""What do the mined hard negatives consist of? Training data only.

Repeats train.py's mining (same rows, same split, same miner, same ranks) and counts how many of the
mined negatives are documents that are never a positive anywhere in the training set, and how many
carry a top-level `api_*` key. In-batch negatives are other queries' positives, so a negative-only
document can reach the model only through this list.

Prints numbers; writes nothing to results/. The training-query embeddings go to the directory given
as the first argument (about 300 MB), not to cache/.

usage: uv run python -I scripts/diagnostics/negatives_census.py <scratch dir for query embeddings>
"""
import json, sys
from pathlib import Path
from toolshortlist.audit import parse_tool
from toolshortlist.retrievers import DenseRetriever
from toolshortlist.train import MINE_RANKS, MINER, NEGATIVES_PER_QUERY, load_rows, pick_negatives, split

rows, tools = load_rows()
train_rows, validation, corpus, dropped = split(rows, tools)
ever_positive = {p for row in rows for p in row.positives}
train_positive = {p for row in train_rows for p in row.positives}
held_out = {p for row in validation for p in row.positives}
api_key = {t for t, doc in enumerate(tools) if any(k.startswith("api_") for k in json.loads(doc))}
print(f"# negatives_census.py: {len(train_rows)} training rows, {len(tools)} tools in the mining pool")
print(f"pool: {len(tools) - len(ever_positive)} tools are never a positive ({100*(len(tools)-len(ever_positive))/len(tools):.1f}%); "
      f"{len(api_key)} have a top-level api_* key ({100*len(api_key)/len(tools):.1f}%), of which ever a positive: {len(api_key & ever_positive)}")

miner = DenseRetriever(cache_dir="cache", batch_size=64, **MINER)
miner.index(tools)  # the tool embeddings are cached under cache/
miner.cache_dir = Path(sys.argv[1])
ranked = miner.search([row.query for row in train_rows], MINE_RANKS[1])
keys = [parse_tool(document)[1:] for document in tools]

listed = never = api = heldout = rows_with = 0
expected_never = expected_api = 0.0  # one negative is drawn uniformly per row per step
for row, candidates in zip(train_rows, ranked):
    negatives = pick_negatives(candidates, row.positives, keys)
    if not negatives:
        continue
    rows_with += 1
    n_never = sum(t not in ever_positive for t in negatives)
    n_api = sum(t in api_key for t in negatives)
    listed += len(negatives); never += n_never; api += n_api
    heldout += sum(t in held_out for t in negatives)
    expected_never += n_never / len(negatives); expected_api += n_api / len(negatives)
print(f"rows with at least one mined negative: {rows_with} of {len(train_rows)}; negatives listed: {listed} (up to {NEGATIVES_PER_QUERY} per row, ranks {MINE_RANKS[0]+1}-{MINE_RANKS[1]})")
print(f"listed negatives that are never a positive in the training set: {never} ({100*never/listed:.1f}%)")
print(f"listed negatives with a top-level api_* key: {api} ({100*api/listed:.1f}%)")
print(f"expected share of the negatives drawn in one epoch (one per row, uniform over its list): "
      f"never-positive {100*expected_never/rows_with:.1f}%, api_* key {100*expected_api/rows_with:.1f}%")
print(f"listed negatives that are held-out validation tools: {heldout} ({100*heldout/listed:.2f}%)")
print(f"documents per training step with hard negatives on: 64 positives + 64 mined negatives, every query scored against all 128")
