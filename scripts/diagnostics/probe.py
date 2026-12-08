"""What in a Gorilla document makes the trained model score it near zero? Perturb the text and re-encode.

usage: uv run python -I probe.py <label> <model_dir> <query_template>
"""
import json, sys
import numpy as np
from toolshortlist.data import load_toolret
from toolshortlist.retrievers import DenseRetriever

label, model, template = sys.argv[1:4]
bench = load_toolret()
index = {t: i for i, t in enumerate(bench.tool_ids)}
qs = [q for q in bench.queries if q.group == "gorilla-huggingface"][:60]
gold_docs = [bench.tool_texts[index[next(iter(q.gold))]] for q in qs]
ctrl_qs = [q for q in bench.queries if q.group == "ultratool"][:60]
ctrl_docs = [bench.tool_texts[index[next(iter(q.gold))]] for q in ctrl_qs]
print(f"== {label}; keys of a gorilla doc: {sorted(json.loads(gold_docs[0]))}")

def variant(name, fn, docs=gold_docs, queries=qs):
    return name, [fn(json.loads(d)) for d in docs], queries

def drop(*keys):
    return lambda d: json.dumps({k: v for k, v in d.items() if k not in keys})
def keep(*keys):
    return lambda d: json.dumps({k: v for k, v in d.items() if k in keys})
def rename(mapping):
    return lambda d: json.dumps({mapping.get(k, k): v for k, v in d.items()})

variants = [
    variant("raw", lambda d: json.dumps(d)),
    variant("drop example_code", drop("example_code")),
    variant("drop example_code, performance, python_environment_requirements", drop("example_code", "performance", "python_environment_requirements")),
    variant("drop api_call, api_arguments", drop("api_call", "api_arguments")),
    variant("drop domain, framework", drop("domain", "framework")),
    variant("keep functionality, description", keep("functionality", "description")),
    variant("keep description only", keep("description")),
    variant("rename api_call->name, functionality->description, drop the rest", lambda d: json.dumps({"name": d.get("api_call", ""), "description": d.get("functionality", "") + ". " + d.get("description", "")})),
    variant("values joined as plain text", lambda d: " ".join(str(v) for v in d.values())),
    variant("control: ultratool raw", lambda d: json.dumps(d), ctrl_docs, ctrl_qs),
    variant("control: ultratool + gorilla keys", lambda d: json.dumps({"domain": "Natural Language Processing", "framework": "Hugging Face Transformers", **d}), ctrl_docs, ctrl_qs),
    variant("control: ultratool + example_code", lambda d: json.dumps({**d, "example_code": "from transformers import pipeline\nclassifier = pipeline('text-classification')\nresult = classifier('hello')"}), ctrl_docs, ctrl_qs),
]
r = DenseRetriever(model, pooling="cls", max_length=512, query_template=template, batch_size=16,
                   cache_dir="cache/diagnostics")
for name, docs, queries in variants:
    D = r.encode(docs)
    Q = r.encode([template.format(query=q.text) for q in queries])
    S_ = Q @ D.T
    gold = np.mean(np.diag(S_))
    top1 = np.mean(np.argmax(S_, axis=1) == np.arange(len(queries)))
    pair = (D @ D.T)[np.triu_indices(len(docs), 1)].mean()
    print(f"  {name:<72} gold cos {gold:6.3f} | gold top-1 among these {len(docs)} docs {top1*100:3.0f}% | mean doc-doc cos {pair:.3f}")
