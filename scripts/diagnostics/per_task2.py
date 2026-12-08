import json, sys
names = sys.argv[1:]
def per_task(name):
    g = json.load(open(f"results/{name}.json"))["benchmarks"]["toolret"]["settings"]["query"]["groups"]
    return {k: (v["queries"], 100 * v["ndcg@10"]) for k, v in g.items()}
a = json.load(open("results/data_audit.json")); unseen = set(a["unseen_source_tasks"])
runs = {n: per_task(n) for n in names}
base = runs[names[0]]
print(f"{'task':24s} {'grp':>6s} {'n':>5s} " + " ".join(f"{n[6:26]:>20s}" for n in names) + f" {'diff(last-first)':>16s}")
for k in sorted(base, key=lambda k: runs[names[-1]][k][1] - base[k][1]):
    grp = "unseen" if k in unseen else "seen"
    print(f"{k:24s} {grp:>6s} {base[k][0]:5d} " + " ".join(f"{runs[n][k][1]:20.2f}" for n in names) + f" {runs[names[-1]][k][1]-base[k][1]:16.2f}")
