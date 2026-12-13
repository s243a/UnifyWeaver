# SPDX-License-Identifier: MIT OR Apache-2.0
"""Equivalence checks for the scratch host code against the PR's own code."""
import numpy as np
from common import demo, parents_of, prepare_np, pack_python, pack_numpy, make_np_decoder, make_pairs

codec = demo.load_codec()
decode_phase, decode_integer, to_strings = make_np_decoder(codec)
shapes = [dict(kind="kary", n=n, k=k) for n in (1, 2, 7, 255, 1000) for k in (1, 2, 3, 16)] + \
         [dict(kind="broom", n=n, h=h) for n, h in ((10, 3), (600, 498), (2000, 100))]
for sh in shapes:
    par = parents_of(sh)
    try:
        ref = demo.prepare(par.tolist(), codec)
    except ValueError as e:
        try: prepare_np(par, codec); raise SystemExit(f"np accepted {sh}")
        except ValueError as e2: assert str(e) == str(e2), (e, e2); continue
    got = prepare_np(par, codec)
    for r, g in zip(ref, got):
        assert r.dtype == g.dtype and r.shape == g.shape and np.array_equal(r, g), sh
for bad in ([], [0, 0], [0, 2]):
    try: prepare_np(bad, codec); raise SystemExit("prepare_np accepted " + str(bad))
    except ValueError: pass
try: prepare_np(list(range(501)), codec); raise SystemExit("depth bound")
except ValueError as e: assert "tree_distance_range" in str(e)
print("prepare_np == demo.prepare on", len(shapes), "shapes")

edge = [(0, 3), (1, 2), (3, 4), (-1, 0), (2**32 + 1, 1), (2, -(2**31)), (2**31, 2**31 - 1), (-(2**31) - 1, 5)]
assert np.array_equal(pack_python(edge), pack_numpy(np.array(edge, dtype=np.int64)))
rnd = np.random.default_rng(0).integers(-2**33, 2**33, size=(5000, 2))
assert np.array_equal(pack_python(rnd.tolist()), pack_numpy(rnd))
print("pack_numpy == PR pack loop (incl. out-of-int32 IDs)")

rng = np.random.default_rng(1)
n = 20000
bad = rng.choice([0, 0, 0, 0, 1, 2], size=n).astype(np.int32)
d = rng.integers(0, 1000, size=n)
tab = np.asarray(codec.TABLE, dtype=np.float32)[d]
vals = (tab[..., 0] + 1j * tab[..., 1]).astype(np.complex64)
k = rng.integers(0, 8, size=n)  # corruption kinds
ch = rng.integers(0, 4, size=n)
rows = np.arange(n)
noise = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
vals[rows[k == 1], ch[k == 1]] *= 0.3                          # small radius
vals[rows[k == 2], ch[k == 2]] *= np.exp(1j * np.pi * rng.uniform(0.6, 1.4, size=(k == 2).sum()) / np.array(codec.PERIODS)[ch[k == 2]]).astype(np.complex64)  # near half / next bin
vals[rows[k == 3], ch[k == 3]] = np.nan                        # not finite
vals[rows[k == 4], ch[k == 4]] = noise[k == 4]                 # random
vals[rows[k == 5], ch[k == 5]] *= np.exp(2j * np.pi / np.array(codec.PERIODS)[ch[k == 5]]).astype(np.complex64)  # clean one-bin shift
pairs = [(int(i) + 1, int(i) + 2) for i in range(n)]
host = (bad, vals)
py = demo.readout(pairs, host, codec)
npy = to_strings(pairs, bad, decode_phase(host), True)
diff = [(i, a, b) for i, (a, b) in enumerate(zip(py, npy)) if a != b]
assert not diff, diff[:5]
kinds = {}
for s in py: kinds[s.split("(")[0] + ("(" + s.split("(")[1] if s.startswith("refused") else "")] = 1
print("numpy phase decode == codec.decode on", n, "rows; outcome kinds:", sorted(kinds))
iv = rng.integers(0, 999, size=n).astype(np.int32)
assert demo.readout(pairs, (bad, iv), codec) == to_strings(pairs, bad, decode_integer((bad, iv)), False)
print("numpy integer readout == PR readout")
for sh in (dict(kind="kary", n=1000, k=2), dict(kind="broom", n=2000, h=100)):
    P, D, _ = prepare_np(parents_of(sh), codec)
    sp = make_pairs("subtree", P, D, 500, 3)
    a, b = sp[:, 0] - 1, sp[:, 1] - 1
    L = max(1, int(D.max()) - 3)
    assert (D[a] >= L).all() and (P[a, L] == P[b, L]).all()
print("subtree pairs share an ancestor at depth max-3")
oog = np.array([[np.exp(2j * np.pi * (1000 % p) / p) for p in codec.PERIODS]] * 3, dtype=np.complex64)
b0 = np.zeros(3, dtype=np.int32); pr = [(1, 2)] * 3
py = demo.readout(pr, (b0, oog), codec); npy = to_strings(pr, b0, decode_phase((b0, oog)), True)
assert py == npy == ["refused(out_of_grid(1000))"] * 3, (py, npy)
print("out_of_grid(1000) matches")
