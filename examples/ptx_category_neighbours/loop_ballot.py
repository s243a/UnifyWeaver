#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The blind ballot of docs/proposals/CATEGORY_LOOP_CUTS_TEST_PLAN.md, and its score:

    python3 loop_ballot.py make ROSTER --entropy entropy.json --out DIR
    python3 loop_ballot.py score ROSTER DIR --out result.json

ROSTER is the roster.jsonl of full_graph_entropy.py. ``make`` writes a few packets for each judge,
key.json, which no judge may see, and frozen.json with the hashes of everything; all of it is made
before anyone answers. Each judge gets every link once, in an order of its own, and 20 of them twice.
The two links of a pair, and the two copies of a repeated one, are never in the same packet.
Answers go beside the packets, as claude_00.answers.txt for claude_00.txt.

Every rule and limit of the score is in the plan. Nothing here chooses one after seeing answers.
"""

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

JUDGES = ("claude", "gemini")
SIZE, REPEATS, SEED, RESAMPLES = 50, 20, 0, 10_000
FLOOR, AGREE, SAME_AGAIN, CLUSTERS = 40, 0.70, 14, 20
SAYS = {"yes": 1.0, "partly": 0.5, "no": 0.0, "unsure": None}
# (the arm that the test is about, the one it is compared with)
SETS = {"primary": ("counts", "file_order"), "entropy": ("entropy", "counts")}
PROMPT = Path(__file__).with_name("loop_ballot_prompt.txt")


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def groups_of(rows, entropy):
    """{set: its groups}, and the two arms' own links in each: what both cut says nothing about them."""
    out = {"primary": [r for r in rows if r["primary"]]}
    if entropy:
        out["entropy"] = [r for r in rows if r["entropy"] and r["entropy"]["says"] == "against counts"]
    for name, some in out.items():
        for r in some:
            a, b = (set(r["cuts"][arm]) for arm in SETS[name])
            if len(a) != len(b) or a == b:
                raise ValueError(f"group {r['group']}: the two arms have to cut as many links, and not the same")
            r.setdefault("own", {})[name] = (sorted(a - b), sorted(b - a))
    return out


def deal(items, repeats, rng, size=SIZE):
    """Packets of places in ``items``, each a (group, frozenset of its two titles). The links of a group go
    round the packets in turn, a pair's two one after the other."""
    count = max(4, math.ceil((len(items) + len(repeats)) / size))
    of = collections.defaultdict(list)
    for i, (group, _) in enumerate(items):
        of[group].append(i)
    packets, k = [[] for _ in range(count)], 0
    for group in rng.permutation(sorted(of)).tolist():
        for i in sorted(of[group], key=lambda i: (sorted(items[i][1]), i)):
            packets[k % count].append(i)
            k += 1
    for i in repeats:
        fits = [x for x in packets if items[i][1] not in {items[j][1] for j in x}]
        if not fits:
            raise ValueError("no packet for a repeated link")
        min(fits, key=len).append(i)
    return [rng.permutation(x).tolist() for x in packets]


def make(rows, entropy, prompt, judges=JUDGES):
    """(the packets as {file name: text}, the key)."""
    links, place = [], {}
    for name, some in groups_of(rows, entropy).items():
        for r in some:
            for j in sorted(sum(r["own"][name], [])):
                if j not in place:
                    place[j] = len(links)
                    links.append({"link": j, "group": r["group"], "titles": r["links"][str(j)], "sets": []})
                links[place[j]]["sets"].append(name)
    first = [i for i, x in enumerate(links) if "primary" in x["sets"]]
    repeats = sorted(np.random.default_rng([SEED, 0]).choice(first, min(REPEATS, len(first)), replace=False).tolist())
    items = [(x["group"], frozenset(x["titles"])) for x in links]
    files, key = {}, {"links": links, "repeats": repeats, "numbers": {}}
    for n, judge in enumerate(judges, 1):
        number, mine = 0, {}
        for k, packet in enumerate(deal(items, repeats, np.random.default_rng([SEED, n]))):
            lines = []
            for i in packet:
                number += 1
                mine[f"{number:03}"] = i
                up, down = (t.replace("_", " ") for t in links[i]["titles"])
                lines.append(f"{number:03}  {down} | {up}\n")
            files[f"{judge}_{k:02}.txt"] = prompt + "".join(lines)
        key["numbers"][judge] = mine
    return files, key


def answers(packet, text):
    """{number: answer} of one packet, which has to answer each of its lines once and nothing else."""
    want = re.findall(r"^(\d{3})  ", packet, re.M)
    got = re.findall(r"^\s*(\d{3})[ \t:.]+(\w+)\s*$", text.lower(), re.M)
    said = dict(got)
    if len(got) != len([x for x in text.splitlines() if x.strip()]) or len(said) != len(got) or \
            set(said) != set(want) or not set(said.values()) <= set(SAYS):
        raise ValueError("not one answer for each line")
    return said


def tail(n, k, q=0.5):
    return math.fsum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))


def sign_test(wins, losses):
    """Exact and two-sided at 5%: p, the wins needed, and the chance of that many if two in three are won."""
    n = wins + losses
    need = next((k for k in range(n // 2 + 1, n + 1) if 2 * tail(n, k) <= 0.05), None)
    return {"p": min(1.0, 2 * tail(n, max(wins, losses))), "wins_needed": need,
            "power_at_two_in_three": tail(n, need, 2 / 3) if need else 0.0}


def interval(won, cluster):
    """95% for the share won, from resampling whole clusters."""
    names = sorted(set(cluster))
    w = np.array([sum(x for x, c in zip(won, cluster) if c == k) for k in names], dtype=float)
    n = np.array([cluster.count(k) for k in names], dtype=float)
    drawn = np.random.default_rng([SEED, 9]).integers(len(names), size=(RESAMPLES, len(names)))
    return [float(x) for x in np.percentile(w[drawn].sum(1) / n[drawn].sum(1), [2.5, 97.5])]


def effective(cluster):
    sizes = [cluster.count(k) for k in set(cluster)]
    return sum(sizes) ** 2 / sum(s * s for s in sizes) if sizes else 0.0


def one_set(name, some, score, words):
    """The tally of one comparison. ``score`` has the two judges' mean for a link, None if either is unsure."""
    won, cluster, rows = [], [], []
    for r in some:
        mine, other = ([score[j] for j in js] for js in r["own"][name])
        if None in mine + other:
            says = "unresolved"
        else:                                       # quarters, so sums are exact; both arms cut as many links
            d = sum(mine) - sum(other)
            says = "even" if d == 0 else "won" if d < 0 else "lost"
        rows.append((r, says))
        if says in ("won", "lost"):
            won.append(int(says == "won"))
            cluster.append(r["cluster"][name])
    count = lambda pick: dict(sorted(collections.Counter(s for r, s in rows if pick(r)).items()))  # noqa: E731
    w, n = sum(won), len(won)
    out = {"arm": words[0], "against": words[1], "groups": len(some), **{k: count(lambda r: True).get(k, 0) for k in (
        "won", "lost", "even", "unresolved")}, "decided": n, **sign_test(w, n - w),
        "share_won": w / n if n else None, "interval_by_cluster": interval(won, cluster) if n else None,
        "clusters": len(set(cluster)), "effective_clusters": round(effective(cluster), 1),
        "two_categories": count(lambda r: len(r["titles"]) == 2), "larger": count(lambda r: len(r["titles"]) > 2),
        "without_admin_titles": count(lambda r: not r["admin"])}
    left = out["unresolved"]
    out["if_every_unresolved_one_were"] = {"won": sign_test(w + left, n - w)["p"], "lost": sign_test(w, n - w + left)["p"]}
    return out, [[r["group"], s] for r, s in rows]


def verdict(t, judges):
    if judges["primary"]["agreement"] < AGREE or min(judges["same_again"].values()) < SAME_AGAIN:
        return "can't be judged this way"
    if t["decided"] < FLOOR:
        return "inconclusive: too few groups decided"
    if t["effective_clusters"] < CLUSTERS:
        return "inconclusive: too few groups that stand apart"
    low, high = t["interval_by_cluster"]
    side = (t["won"] > t["lost"]) - (t["won"] < t["lost"])
    by_sign, by_cluster = side * (t["p"] <= 0.05), (low > 0.5) - (high < 0.5)
    if by_sign != by_cluster:
        return "inconclusive: the sign test and the clusters disagree"
    return {1: "counts choose better links than file order", -1: "file order chooses better links than counts",
            0: "no difference shown"}[by_sign]


def tally(rows, entropy, key, said):
    """``said`` is {judge: {number: answer}}. The first copy of a repeated link counts."""
    links, first, again = key["links"], {}, {}
    for judge, numbers in key["numbers"].items():
        first[judge], again[judge] = {}, {}
        for number in sorted(numbers):
            i = numbers[number]
            (again if i in first[judge] else first)[judge][i] = said[judge][number]
    a, b = (first[j] for j in key["numbers"])
    score = {}
    for i, x in enumerate(links):
        two = SAYS[a[i]], SAYS[b[i]]
        score[x["link"]] = None if None in two else sum(two) / 2

    def pair(name):
        of = [i for i, x in enumerate(links) if name in x["sets"]]
        if not of:
            return None
        same = sum(a[i] == b[i] for i in of) / len(of)
        said_by = {j: {s: sum(first[j][i] == s for i in of) for s in SAYS} for j in first}
        chance = sum(math.prod(n[s] / len(of) for n in said_by.values()) for s in SAYS)
        return {"links": len(of), "agreement": same, "kappa": (same - chance) / (1 - chance) if chance < 1 else None,
                "answers": said_by}
    judges = {name: pair(name) for name in SETS}
    judges["same_again"] = {j: sum(again[j][i] == first[j][i] for i in again[j]) for j in again}
    judges["repeated"] = len(key["repeats"])
    out, each = {"judges": judges}, {}
    for name, some in groups_of(rows, entropy).items():
        out[name], each[name] = one_set(name, some, score, SETS[name])
    out["primary"]["verdict"] = verdict(out["primary"], judges)
    if entropy:
        out["entropy"]["verdict"] = "none: exploratory, so the numbers only describe"
    return {**out, "groups": each}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    do = ap.add_subparsers(dest="do", required=True)
    m, s = do.add_parser("make"), do.add_parser("score")
    m.add_argument("roster", type=Path)
    m.add_argument("--entropy", type=Path, required=True, help="entropy.json of full_graph_entropy.py")
    m.add_argument("--out", type=Path, required=True)
    s.add_argument("roster", type=Path)
    s.add_argument("ballot", type=Path)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data = a.roster.read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    if a.do == "make":
        about = json.loads(a.entropy.read_text(encoding="utf-8"))
        if digest(data) != about["roster_sha256"]:
            raise SystemExit("not the roster of that run")
        entropy = about["entropy_goes_to_the_judges"]
        files, key = make(rows, entropy, PROMPT.read_text(encoding="utf-8"))
        files["key.json"] = json.dumps({**key, "entropy": entropy}, ensure_ascii=False, indent=1) + "\n"
        a.out.mkdir(parents=True)                           # an earlier ballot is never written over
        for name, text in files.items():
            (a.out / name).write_text(text, encoding="utf-8")
        frozen = {"roster_sha256": digest(data), "prompt_sha256": digest(PROMPT.read_bytes()),
                  "script_sha256": digest(Path(__file__).read_bytes()), "links": len(key["links"]), "entropy": entropy,
                  "files": {name: digest(text) for name, text in sorted(files.items())}}
        (a.out / "frozen.json").write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(frozen, indent=1))
        return
    frozen = json.loads((a.ballot / "frozen.json").read_text(encoding="utf-8"))
    files = {name: (a.ballot / name).read_bytes() for name in frozen["files"]}
    if digest(data) != frozen["roster_sha256"] or digest(Path(__file__).read_bytes()) != frozen["script_sha256"] or \
            any(digest(files[name]) != want for name, want in frozen["files"].items()):
        raise SystemExit("not what was frozen")
    key, said, used = json.loads(files["key.json"]), collections.defaultdict(dict), {}
    for name in sorted(set(files) - {"key.json"}):
        path = a.ballot / name.replace(".txt", ".answers.txt")
        try:
            said[name.split("_")[0]].update(answers(files[name].decode(), path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            raise SystemExit(f"{path.name}: {e}") from None
        used[path.name] = digest(path.read_bytes())
    if a.out.exists():
        raise SystemExit(f"{a.out} is there already")
    out = {**tally(rows, key["entropy"], key, said), "frozen": frozen, "answers_sha256": used}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("groups", "frozen")}, indent=1))


if __name__ == "__main__":
    main()
