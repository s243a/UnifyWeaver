"""Where the scored folders would be filed by name and by what each folder holds, and what each rule had picked.

Reads what the one score saved. It picks nothing anew and scores nothing.

    python3 disagree.py CODE_FOLDER FROZEN_FOLDER GROUPS_EXPORT [--fake]

PRIVACY: it prints folder and category names, packed as gzip and base64. Keep the output off GitHub and out of any post.
"""
import sys, io, json, re, html, math, gzip, base64, xml.etree.ElementTree as ET
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
import numpy as np, category_pool as P, parent_rules as R
frozen, export, FAKE = sys.argv[2], sys.argv[3], "--fake" in sys.argv
data = open(export, "rb").read(); e = P.read_export(data)
title, inside = {}, defaultdict(list)                     # folder -> name; folder -> [(name, subfolder or None)]
for _v, el in ET.iterparse(io.BytesIO(data)):
    k = el.tag.rsplit("}", 1)[-1]
    if k not in ("Tree", "RefPearl", "PagePearl"): continue
    t = {c.tag.rsplit("}", 1)[-1]: c for c in el}
    name = R.clean_title(t["title"].text or "") if "title" in t else ""
    if k == "Tree": title[P.key(el.get(P.RDF + "about"))] = name
    elif name:
        x = P.key(t["seeAlso"].get(P.RDF + "resource")) if k == "RefPearl" else None
        inside[P.key(t["parentTree"].get(P.RDF + "resource"))].append((name, x))
    el.clear()
pub = sorted(x for x in e.public if title.get(x)); at = {x: i for i, x in enumerate(pub)}
if FAKE: many = lambda ts: np.array([R.fake(t) for t in ts])
else:
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HF_HUB_OFFLINE"] = "1"
    import torch; from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4); m = SentenceTransformer(str(R.snapshot()), device="cpu")
    many = lambda ts: m.encode(ts, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
texts = sorted({"passage: " + title[x] for x in pub} | {"passage: " + n for x in pub for n, _ in inside[x]}); V = many(texts)
V = V / np.linalg.norm(V, axis=1, keepdims=True); row = {t: i for i, t in enumerate(texts)}
N = np.array([V[row["passage: " + title[x]]] for x in pub])
S = np.zeros_like(N); n = np.zeros(len(pub))
for x in pub:
    for t, _ in inside[x]: S[at[x]] += V[row["passage: " + t]]; n[at[x]] += 1
load = lambda f: json.load(open(f"{frozen}/{f}.json"))
main = next(k for k, v in load("roster").items() if len(v) == 100)
roster, answers, picks = load("roster")[main], load("answers"), load("picks")[main]
answers = next(a for a in answers.values() if set(a) == {r["id"] for r in roster})
folder = {}
for x in sorted(e.stands_for, key=lambda x: (e.filed.get(x, ""), x)): folder.setdefault(e.stands_for[x], []).append(x)
def hops(a, b):
    A, B = [a, *e.above[a]], [b, *e.above[b]]; s = set(B); k = next(i for i, v in enumerate(A) if v in s); return k + B.index(A[k])
def rank(score, home, out):
    s = score.copy(); s[out] = -9; top = np.argsort(-s, kind="stable")[:5]
    return int((s > s[at[home]]).sum()) + 1, [[title[pub[i]], hops(pub[i], home), round(float(s[i]), 3)] for i in top]
unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
done, used = [], set()
for j, r in enumerate(roster):
    a = answers[r["id"]]
    # the folder that was scored
    xs = [x for x in folder[r["title"]] if a["branch"] in (x, *e.above[x]) and e.filed.get(x, "") < P.BEFORE and e.parent.get(x) in e.stands_for
          and any(c["id"] == a["main"] and c["title"] == e.stands_for[e.parent[x]] for c in r["candidates"])]
    x = xs[0]; home = e.parent[x]
    q, rev = many(["query: " + title[x], "query: " + title[home]]); q, rev = unit(q), unit(rev)
    out = [at[y] for y in pub if y == x or x in e.above[y]]
    C, k = S.copy(), n.copy()
    for y in pub:                                       # what a folder holds, without this folder's own entry
        for t, z in inside[y]:
            if z == x: C[at[y]] -= V[row["passage: " + t]]; k[at[y]] -= 1
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9) * (k > 0)[:, None]
    byname, bycontent = N @ q, C @ q
    both = (N + C) / np.maximum(np.linalg.norm(N + C, axis=1, keepdims=True), 1e-9) @ q
    done.append({"n": r["title"], "x": x, "filed": e.filed[x][:10], "path": [title.get(v, "") for v in e.above[x]][:4], "holds": int(k[at[home]]),
        "main": next(i for i, c in enumerate(r["candidates"]) if c["id"] == a["main"]), "homes": [i for i, c in enumerate(r["candidates"]) if c["id"] in a["homes"]],
        "c": [[c["title"], c["children"], c["below"]] for c in r["candidates"]], "picks": {k2: v[j] for k2, v in picks.items()},
        "name": rank(byname, home, out), "content": rank(bycontent, home, out), "both": rank(both, home, out),
        "dir": [round(float(N[at[home]] @ q), 4), round(float(N[at[x]] @ rev), 4)]})
raw = json.dumps({"folders": len(pub), "rows": done}, separators=(",", ":"), ensure_ascii=False).encode()
b = base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode(); print(len(done), "folders,", len(b), "characters"); print(b)
