"""Is it the code-like VALUES of a Gorilla document that a trained model rejects, or the KEY NAMES?

In ToolRet's training pool every document with an `api_name` / `api_description` key is negative-only
(11,602 toolbench documents), and no positive document has a key containing "api". Gorilla documents
carry `api_call` and `api_arguments`. This probe renames keys while leaving every value in place, and
adds `api_*` keys to unrelated control documents (ultratool), then re-encodes.

usage: uv run python -I probe_keys.py <label> <model_dir> <pooling> <max_length> <query_template> [revision]
"""
import json, sys
import numpy as np
from toolshortlist.data import load_toolret
from toolshortlist.retrievers import DenseRetriever

label, model, pooling, max_length, template = sys.argv[1:6]
revision = sys.argv[6] if len(sys.argv) > 6 else None
bench = load_toolret()
index = {t: i for i, t in enumerate(bench.tool_ids)}
qs = [q for q in bench.queries if q.group == "gorilla-huggingface"][:60]
gold_docs = [bench.tool_texts[index[next(iter(q.gold))]] for q in qs]
ctrl_qs = [q for q in bench.queries if q.group == "ultratool"][:60]
ctrl_docs = [bench.tool_texts[index[next(iter(q.gold))]] for q in ctrl_qs]
print(f"== {label}")


def rename(mapping):  # key order and every value unchanged
    return lambda d: json.dumps({mapping.get(k, k): v for k, v in d.items()})


variants = [
    ("gorilla: raw", lambda d: json.dumps(d), gold_docs, qs),
    ("gorilla: drop api_call, api_arguments (values removed)",
     lambda d: json.dumps({k: v for k, v in d.items() if k not in ("api_call", "api_arguments")}), gold_docs, qs),
    ("gorilla: rename api_call->call, api_arguments->arguments (values kept)",
     rename({"api_call": "call", "api_arguments": "arguments"}), gold_docs, qs),
    ("gorilla: rename api_call->call only", rename({"api_call": "call"}), gold_docs, qs),
    ("gorilla: rename api_arguments->arguments only", rename({"api_arguments": "arguments"}), gold_docs, qs),
    ("gorilla: keep both api_ keys, values emptied",
     lambda d: json.dumps({k: ("" if k in ("api_call", "api_arguments") else v) for k, v in d.items()}), gold_docs, qs),
    ("control ultratool: raw", lambda d: json.dumps(d), ctrl_docs, ctrl_qs),
    ("control ultratool: rename name->api_name, description->api_description",
     rename({"name": "api_name", "description": "api_description"}), ctrl_docs, ctrl_qs),
    ("control ultratool: rename name->tool_name, description->tool_description",
     rename({"name": "tool_name", "description": "tool_description"}), ctrl_docs, ctrl_qs),
    ("control ultratool: add api_call key holding the tool's own name",
     lambda d: json.dumps({**d, "api_call": d.get("name", "")}), ctrl_docs, ctrl_qs),
    ("control ultratool: add call key holding the tool's own name",
     lambda d: json.dumps({**d, "call": d.get("name", "")}), ctrl_docs, ctrl_qs),
]
r = DenseRetriever(model, revision=revision, pooling=pooling, max_length=int(max_length), query_template=template, batch_size=16,
                   cache_dir="cache/diagnostics")
for name, fn, docs, queries in variants:
    D = r.encode([fn(json.loads(d)) for d in docs])
    Q = r.encode([template.format(query=q.text) for q in queries])
    scores = Q @ D.T
    gold = np.mean(np.diag(scores))
    top1 = np.mean(np.argmax(scores, axis=1) == np.arange(len(queries)))
    pair = (D @ D.T)[np.triu_indices(len(docs), 1)].mean()
    print(f"  {name:<74} gold cos {gold:6.3f} | gold top-1 among these {len(docs)} docs {top1*100:3.0f}% | doc-doc cos {pair:.3f}")
