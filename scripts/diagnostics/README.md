# Stage 2 diagnostics

One-off scripts behind the per-task analysis of the trained runs. Each prints numbers; none writes to `results/`.
Run from the repository root with `uv run python -I scripts/diagnostics/<script> ...`.

- `per_task2.py <result names...>` — per-task nDCG@10 of several `results/*.json`, with last-minus-first.
- `zero_diag.py` — rebuilds a model's rankings from cached embeddings (the Kaggle `cache/*.npy` or the local cache) and shows gold ranks, cosines and the documents that crowd the top 10.
- `length_diag.py` — gold cosine and rank binned by gold-document token length.
- `trunc_test.py` — re-encodes gold documents with real weights at several `max_length` values.
- `probe.py` — perturbs Gorilla documents (drop or rename fields) and re-encodes them.
- `format_census.py`, `code_census.py` — which document formats and code-like strings occur in the training pool, split by positive versus never-positive, joined to the evaluation tasks.

Added for the second report (17 Nov 2026); their saved output is in `results/diagnostics/`:

- `render_census.py` — which documents still fall back to raw JSON in the `name` / `name_description` text modes, before and after the `tooltext` fix (`render-census.txt`).
- `negpool_census.py` — whether any tool of an unseen-source task is in the training pool as a negative-only document, and which evaluation sources carry a top-level `api_*` key (`negpool-census.txt`).
- `negatives_census.py <scratch dir>` — repeats `train.py`'s mining and counts how many mined negatives are never-positive documents or carry an `api_*` key (`mined-negatives.txt`). Writes about 300 MB of query embeddings to the scratch directory.
- `probe_keys.py` — renames keys in Gorilla documents with every value left in place, and adds `api_*` keys to control documents (`gorilla-key-probe.txt`).
- `perquery.py <result names...>` — per-query scores for systems that already have a results file, checked against that file (`local-rescoring.txt`); scores go to `cache/diagnostics/perquery/`. It caches each model's corpus embeddings under `cache/`.
- `key_rerank.py <result names...>` — renames two keys in all Gorilla documents and re-ranks the unseen-source queries over the whole corpus (`gorilla-key-rerank.txt`). A diagnostic, not a system.
- `paired.py` — paired bootstrap of the differences already reported, resampling queries and resampling tasks (`paired-tests.txt`). Needs `perquery.py` first.

Findings from these scripts are summarised in the Stage 2 report and in `docs/Report2.pdf`. Embeddings they compute go to `cache/diagnostics/`.
