#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The blind ballot of docs/proposals/CATEGORY_LOOP_CUTS_TEST_PLAN.md, and its score:

    python3 loop_ballot.py make ROSTER --entropy entropy.json --out DIR
    python3 loop_ballot.py pin DIR --frozen SHA
    python3 loop_ballot.py score ROSTER DIR --frozen SHA --answers SHA --out result.json

ROSTER is the roster.jsonl of full_graph_entropy.py. ``make`` writes a few packets for each judge,
key.json, which no judge may see, and frozen.json with the hashes of everything; all of it is made
before anyone answers. Each judge gets every link once, in an order of its own, and 20 of them twice.
The two links of a pair, and the two copies of a repeated one, are never in the same packet.
Answers go beside the packets, as claude_00.answers.txt for claude_00.txt. An answer that can't be read is
kept as claude_00.bad.txt, and the whole packet is asked once more. judges.json has for each judge
the "model", as exact as its provider tells, and "how" it was asked. For each of its "packets" it has the "session" that
answered, what shows that it was read "blind", and the session of a "failed" try if there was one. No session may
answer twice. Any other file is refused. ``pin`` checks that every packet is answered, hashes all of that into answers.json,
and shows no answer. The two SHA are those of frozen.json and answers.json as committed: before the first
answer, and before the first score. With --rehearsal ``make`` takes a made-up roster, and every file says so.

Every rule and limit of the score is in the plan. Nothing here chooses one after seeing answers.
"""

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path

import encode_titles as E
import full_graph_entropy as H
import full_graph_loops as F
import numpy as np

JUDGES = ("claude", "gemini")
SIZE, REPEATS, SEED, RESAMPLES = 50, 20, 0, 10_000
FLOOR, AGREE, SAME_AGAIN, CLUSTERS = 40, 0.70, 14, 20
SAYS = {"yes": 1.0, "partly": 0.5, "no": 0.0, "unsure": None}
# (the arm that the test is about, the one it is compared with)
SETS = {"primary": ("counts", "file_order"), "entropy": ("entropy", "counts")}
PROMPT, RESULTS = Path(__file__).with_name("loop_ballot_prompt.txt"), Path(__file__).with_name("results")
EXAMPLES = {"Violins", "Musical_instruments", "History_of_Canada", "Canada"}


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def check(about, rows, cuts, files, rehearsal=False):
    """Whether this roster may go to judges: raises ValueError if not. ``cuts`` is the committed output of
    full_graph_cuts.py, ``files`` the pinned hashes of the encoder. What can be worked out again, is."""
    def need(fine, why):
        if not fine:
            raise ValueError(why)
    need(about.get("kind") == "full_graph_entropy", "not the output of full_graph_entropy.py")
    need((about["graph"]["sha256"], about["loops_sha256"], about["cuts_sha256"]) ==
         (cuts["graph"]["sha256"], cuts["loops_sha256"], cuts["groups_sha256"]), "made from other files")
    pairs = [r for r in rows if r["entropy"]]
    need((sum(r["primary"] for r in rows), len(pairs)) == (cuts["groups"]["all"]["counts_decide_and_differ"],
         cuts["groups"]["entropy_in_a_pair"]["could_go_against_counts"]), "not the groups of the earlier run")
    for r in pairs:
        says, h, err = H.decide(*r["entropy"]["topic_counts"], r["below"])
        if says in (0, 1):
            keeps = {j for j, (up, _) in r["links"].items() if up == r["titles"][says]}
            need({int(j) for j in r["links"]} - {int(j) for j in keeps} == set(r["cuts"]["entropy"]), "another link should go")
            says = "as counts" if r["cuts"]["entropy"] == r["cuts"]["counts"] else "against counts"
        was = [*r["entropy"]["h"], r["entropy"]["error_of_the_difference"]]
        need(says == r["entropy"]["says"] and np.allclose([*h, err], was, rtol=0, atol=1e-12),
             f"the entropy of group {r['group']} isn't what its topics give")
    against = sum(r["entropy"]["says"] == "against counts" for r in pairs)
    need(about["entropy_goes_to_the_judges"] == (against >= H.LEAST), "whether entropy joins isn't what the pairs give")
    apart = effective([r["cluster"]["primary"] for r in rows if r["primary"]])
    need(apart == about["clusters_primary"]["effective"], "the clusters aren't those of the run")
    if rehearsal:
        return
    e = about["encoder"]
    need(about["planned"] is True, "made-up vectors")
    need((e.get("encoder"), e.get("revision"), e.get("prefix"), e.get("device"), about["numbers"], e.get("files")) ==
         (E.MODEL, E.REVISION, E.PREFIX, "cpu", E.NUMBERS, files), "not the plan's encoder")
    need(about["furthest_length_from_1"] <= 1e-3, "a vector's length is not 1")
    need(about["topics"] == H.M.TOPICS, "not the plan's topics")
    need(apart >= CLUSTERS, f"the groups weigh as much as {apart:.1f} equal clusters: no judging")
    need(not EXAMPLES & {t for r in rows for t in r["titles"]}, "an example of the prompt is in the test")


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
            files[f"{judge}_{k:02}.txt"] = prompt.rstrip("\n") + "\n\n" + "".join(lines)
        key["numbers"][judge] = mine
    return files, key


def answers(packet, text, allowed=SAYS):
    """{number: answer} of one packet, which has to answer each of its lines once and nothing else."""
    want = re.findall(r"^(\d{3})  ", packet, re.M)
    got = re.findall(r"^\s*(\d{3})[ \t:.]+(\w+)\s*$", text.lower(), re.M)
    said = dict(got)
    if len(got) != len([x for x in text.splitlines() if x.strip()]) or len(said) != len(got) or \
            set(said) != set(want) or not set(said.values()) <= set(allowed):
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
    won, cluster, with_hubs, rows = [], [], [], []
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
            with_hubs.append(r["cluster_with_hubs"][name])
    count = lambda pick: dict(sorted(collections.Counter(s for r, s in rows if pick(r)).items()))  # noqa: E731
    w, n = sum(won), len(won)
    out = {"arm": words[0], "against": words[1], "groups": len(some), **{k: count(lambda r: True).get(k, 0) for k in (
        "won", "lost", "even", "unresolved")}, "decided": n, **sign_test(w, n - w),
        "share_won": w / n if n else None, "interval_by_cluster": interval(won, cluster) if n else None,
        "effective_clusters": effective(cluster),
        "interval_by_cluster_with_hubs": interval(won, with_hubs) if n else None,
        "effective_clusters_with_hubs": effective(with_hubs),
        "two_categories": count(lambda r: len(r["titles"]) == 2), "larger": count(lambda r: len(r["titles"]) > 2),
        "without_admin_titles": count(lambda r: not r["admin"])}
    left = out["unresolved"]
    out["if_every_unresolved_one_were"] = {
        how: {"won": a, "lost": b, "decided": a + b, "p": sign_test(a, b)["p"]}
        for how, a, b in (("won", w + left, n - w), ("lost", w, n - w + left))}
    return out, [[r["group"], s] for r, s in rows]


def verdict(t, judges):
    """(what the plan's table says, whether that hangs on hubs joining nothing)."""
    says = by_the_table(t, judges)
    joined = by_the_table({**t, "effective_clusters": t["effective_clusters_with_hubs"],
                           "interval_by_cluster": t["interval_by_cluster_with_hubs"]}, judges)
    return says, says != joined


def by_the_table(t, judges):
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
        could = [i for i in of if "unsure" not in (a[i], b[i])]
        return {"links": len(of), "agreement": same, "both_unsure": sum(a[i] == b[i] == "unsure" for i in of),
                "one_unsure": len(of) - len(could) - sum(a[i] == b[i] == "unsure" for i in of),
                "agreement_where_both_could_say": sum(a[i] == b[i] for i in could) / len(could) if could else None,
                "kappa": (same - chance) / (1 - chance) if chance < 1 else None,
                "answers": said_by}
    judges = {name: pair(name) for name in SETS}
    judges["same_again"] = {j: sum(again[j][i] == first[j][i] for i in again[j]) for j in again}
    judges["repeated"] = len(key["repeats"])
    out, each = {"judges": judges}, {}
    for name, some in groups_of(rows, entropy).items():
        out[name], each[name] = one_set(name, some, score, SETS[name])
    out["primary"]["verdict"], out["primary"]["hangs_on_leaving_hubs_out"] = verdict(out["primary"], judges)
    if entropy:
        out["entropy"]["verdict"] = "none: exploratory, so the numbers only describe"
    return {**out, "groups": each}


def frozen_at(folder, want, script=__file__):
    """frozen.json, if it, the script and every file it names are as they were frozen."""
    data = (folder / "frozen.json").read_bytes()
    frozen = json.loads(data)
    if digest(data) != want or digest(Path(script).read_bytes()) != frozen["script_sha256"] or \
            any(digest((folder / name).read_bytes()) != sha for name, sha in frozen["files"].items()):
        raise SystemExit("not what was frozen")
    return frozen


def said_in(folder, frozen, allowed=SAYS):
    """({judge: {number: answer}}, {file: its hash}), with an answer for every line of every packet."""
    said, used = collections.defaultdict(dict), {}
    for name in sorted(set(frozen["files"]) - {"key.json"}):
        path = folder / name.replace(".txt", ".answers.txt")
        try:
            said[name.split("_")[0]].update(answers((folder / name).read_text(encoding="utf-8"), path.read_text(encoding="utf-8"), allowed))
        except (OSError, ValueError) as e:
            raise SystemExit(f"{path.name}: {e}") from None
        used[path.name] = digest(path.read_bytes())
    packets = {name[:-4] for name in frozen["files"] if name != "key.json"}
    for path in sorted(folder.iterdir()):
        if path.name in {f"{x}.bad.txt" for x in packets}:
            used[path.name] = digest(path.read_bytes())
        elif path.name not in {*frozen["files"], *used, "frozen.json", "answers.json", "judges.json"}:
            raise SystemExit(f"{path.name} doesn't belong there")
    judges = json.loads((folder / "judges.json").read_text(encoding="utf-8"))
    told = lambda x: isinstance(x, str) and x.strip() != ""  # noqa: E731
    if set(judges) != set(said) or not all(
            isinstance(v, dict) and told(v.get("model")) and told(v.get("how")) and isinstance(v.get("packets"), dict) and
            set(v["packets"]) == {x for x in packets if x.startswith(f"{j}_")} for j, v in judges.items()):
        raise SystemExit("judges.json has to say which model each judge was, how it was asked, and who answered each packet")
    sessions = []
    for name, x in ((name, x) for v in judges.values() for name, x in v["packets"].items()):
        failed = f"{name}.bad.txt" in used
        if not isinstance(x, dict) or not told(x.get("session")) or not told(x.get("blind")) or told(x.get("failed")) != failed:
            raise SystemExit(f"judges.json has to give the session of {name}, how it was blind, and any failed try")
        sessions += [x["session"], x["failed"]] if failed else [x["session"]]
    if len(set(sessions)) != len(sessions):
        raise SystemExit("a session answered twice")
    used["judges.json"] = digest((folder / "judges.json").read_bytes())
    return said, used


def new(path, text):
    with open(path, "x", encoding="utf-8") as fh:               # nothing is ever written over
        fh.write(text)
    print(f"{path.name}: {digest(text)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    do = ap.add_subparsers(dest="do", required=True)
    m, pin, s = do.add_parser("make"), do.add_parser("pin"), do.add_parser("score")
    m.add_argument("roster", type=Path)
    m.add_argument("--entropy", type=Path, required=True, help="entropy.json of full_graph_entropy.py")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--rehearsal", action="store_true", help="to try the code: not a ballot for judges")
    pin.add_argument("ballot", type=Path)
    s.add_argument("roster", type=Path)
    s.add_argument("ballot", type=Path)
    for x in (pin, s):
        x.add_argument("--frozen", required=True, help="the SHA-256 of frozen.json, as committed before any answer")
    s.add_argument("--answers", required=True, help="the SHA-256 of answers.json, as committed before the score")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.do == "make":
        data, receipt = a.roster.read_bytes(), a.entropy.read_bytes()
        about = json.loads(receipt)
        if digest(data) != about["roster_sha256"]:
            raise SystemExit("not the roster of that run")
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
        if F.git("status", "--porcelain", "-uno") and not a.rehearsal:
            raise SystemExit("a tracked file was changed")
        cuts, gate = (json.loads((RESULTS / f).read_text(encoding="utf-8")) for f in ("full_graph_cuts.json", "meaning_gate.json"))
        try:
            check(about, rows, cuts, gate["titles"]["files"], a.rehearsal)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        entropy = about["entropy_goes_to_the_judges"]
        files, key = make(rows, entropy, PROMPT.read_text(encoding="utf-8"))
        files["key.json"] = json.dumps({**key, "entropy": entropy}, ensure_ascii=False, indent=1) + "\n"
        a.out.mkdir(parents=True)                           # an earlier ballot, or its answers, stop it here
        for name, text in files.items():
            (a.out / name).write_text(text, encoding="utf-8")
        frozen = {"rehearsal": a.rehearsal, "commit": F.git("rev-parse", "HEAD"), "roster_sha256": digest(data),
                  "entropy_json_sha256": digest(receipt), "prompt_sha256": digest(PROMPT.read_bytes()),
                  "script_sha256": digest(Path(__file__).read_bytes()), "links": len(key["links"]), "entropy": entropy,
                  "files": {name: digest(text) for name, text in sorted(files.items())}}
        new(a.out / "frozen.json", json.dumps(frozen, indent=1) + "\n")
        return
    frozen = frozen_at(a.ballot, a.frozen)
    said, used = said_in(a.ballot, frozen)
    if a.do == "pin":
        new(a.ballot / "answers.json", json.dumps({"frozen_sha256": a.frozen, "files": used}, indent=1) + "\n")
        return
    data, pinned = a.roster.read_bytes(), (a.ballot / "answers.json").read_bytes()
    if digest(pinned) != a.answers or json.loads(pinned) != {"frozen_sha256": a.frozen, "files": used}:
        raise SystemExit("not the answers that were pinned")
    if digest(data) != frozen["roster_sha256"]:
        raise SystemExit("not the roster that was frozen")
    rows, key = [json.loads(line) for line in data.decode("utf-8").splitlines()], json.loads((a.ballot / "key.json").read_text(encoding="utf-8"))
    out = {"rehearsal": frozen["rehearsal"], **tally(rows, key["entropy"], key, said), "frozen_sha256": a.frozen,
           "answers_sha256": a.answers}
    text = json.dumps(out, indent=1) + "\n"
    new(a.out, text)
    print(text)


if __name__ == "__main__":
    main()
