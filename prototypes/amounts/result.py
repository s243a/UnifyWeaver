#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one test. PLAN.md says what is counted.

    python result.py train                     # run/trained.json, from practice alone
    python result.py freeze WORK RELEVER_DIR   # frozen.json and run/items.jsonl, before anybody reads
    python result.py third WORK                # packets/t000.txt ..., what the first two readers differ on
    python result.py collect WORK              # run/votes.json and run/receipts.json, to be committed together
    python result.py score WORK                # run/result.txt, once
    python result.py again WORK                # a repeat, which must give the same text

WORK has earlier.json (exclude.py), sentences.json and items.json (gather.py), scores/ (score_model.py), packets/ (packets.py), and then
setup/, replies/ and receipts/ (reading.py). How replies and receipts are checked is in ../how_long/result.py, and here for the third reader.
"""
import collections
import json
import os
import sys
import tempfile
import types

import numpy as np

import arms
import gather
import packets
import practice
import reading
import score_model
import statements

HERE = gather.HERE
sys.modules['lengths'] = types.SimpleNamespace(HERE=HERE, load=gather.load)          # the next line asks for the modules here by the names there
base = gather.load('result_of_lengths', 'how_long/result')
source, old = gather.source, base.old
read, write, sha, git = old.read, old.write, old.sha, old.git
FROZEN, ITEMS, VOTES, RECEIPTS, TRAINED, RESULT = (f'{HERE}/{n}' for n in ('frozen.json', 'run/items.jsonl', 'run/votes.json', 'run/receipts.json', 'run/trained.json', 'run/result.txt'))
BESIDE = [f'../{f}' for f in ('missing_rules/sample.py', 'search_lists/run/seen_texts.json', 'other_wordings/wording.py', 'attention_links/bert.py', 'fallback_rules/qa.py',
                              *(f'date_filter/{g}' for g in ('source.py', 'score_model.py', 'result.py', 'run/earlier_texts.json', 'run/practice.jsonl', 'run/items.jsonl')),
                              *(f'how_long/{g}' for g in ('reading.py', 'result.py', 'run/practice_texts.json', 'run/practice.jsonl', 'run/items.jsonl')))]
FEWEST, FEWEST_RIGHT, FEWEST_FALSE, DRAWS = 450, 60, 60, 10000
SIGNS = ('thing', 'thing_word', 'prop', 'way', 'n', 'dim', *arms.SUMS, 'prolog', 'rule')
KEEP = .8, .9, .95


def trained():
    """The weights and cutoffs, from both practice sets. The folds are by article."""
    rows = practice.rows()
    y = np.array([x['right'] for x in rows], float)
    return {'rows': packets.sha('\n'.join(x['text'] for x in rows)), 'n': len(rows),
            'arms': {a: {'weights': [round(float(v), 9) for v in arms.fit(rows, a)], 'cutoff': round(arms.keeping(practice.out_of_fold(rows, a), y), 9)} for a in arms.ARMS}}


def blind(items, docs):
    """The cheap arms and Prolog are asked again with the sentence and the statement alone, and must say the same. So nothing of the draw, such as the amount that the number was drawn near, can have reached them."""
    import read as rules
    every, asked = rules.amounts(docs), []
    for x, d, a in zip(items, docs, every):
        mine = {k: x[k] for k in ('thing', 'prop', 'way', 'n', 'dim', 'size', 'statement')}
        if gather.seen_by_the_arms(mine, a) != {k: x[k] for k in ('converted', *arms.SUMS)}:
            raise SystemExit('an arm sees more than the sentence and the statement')
        asked.append((len(asked), x['thing'], x['prop'], x['way'], x['n']))
    if [list(v) for v in rules.answers(docs, asked)] != [[x['prolog'], x['rule']] for x in items]:
        raise SystemExit('another answer of Prolog')


def whole(work, relever):
    """Stops unless the items are what the draw gives, new, complete and well formed. Gives the counts and the rows without their text."""
    import spacy
    said, sentences, earlier, left_out = read(f'{work}/items.json'), read(f'{work}/sentences.json'), read(f'{work}/earlier.json'), read(gather.LEFT_OUT)
    items, nlp = said['items'], spacy.load('en_core_web_md')
    with tempfile.TemporaryDirectory() as d:
        source.draw(relever, f'{d}/sentences.json')
        if read(f'{d}/sentences.json') != sentences:
            raise SystemExit('the sentences are not what the corpus gives')
    if sha(f'{work}/earlier.json') != left_out['earlier.json'] or left_out['corpus'] != read(source.SOURCE)['corpus']:
        raise SystemExit('earlier.json is not the one that exclude.py made from this corpus')
    if gather.exclude.hashes() - set(earlier) - set(read(f'{HERE}/run/earlier_passages.json')):
        raise SystemExit('an earlier text is in neither list')
    for k in ('text', 'title', 'id'):
        if len({x[k] for x in items}) != len(items):
            raise SystemExit(f'the same {k} twice')
    if any(x['text'] != statements.digest(x['sentence']) for x in items) or {x['text'] for x in items} & (gather.exclude.hashes() | set(earlier)) or {gather.exclude.article(x['title']) for x in items} & set(left_out['articles']):
        raise SystemExit('a text or an article is not new')
    count, again = gather.gather(sentences, nlp, set(left_out['articles']), earlier)
    if count != said['count'] or json.loads(json.dumps(gather.pick(again))) != items:
        raise SystemExit('the items are not what the draw gives')
    blind(items, list(nlp.pipe([x['sentence'] for x in items])))
    model = score_model.join(f'{work}/items.json', f'{work}/scores', old.weights())
    there = {}
    for f in os.listdir(f'{work}/packets'):
        with open(f'{work}/packets/{f}', 'rb') as g:
            there[f] = g.read()
    if there != {f'{k}.txt': v.encode() for k, v in packets.split(enumerate(items)).items()}:
        raise SystemExit('the packets are not the items')
    return count, [{'n_item': n, 'id': x['id'], 'text': x['text'], 'sha256': packets.sha(x['sentence']), 'statement': packets.sha(x['statement']), 'converted': packets.sha(x['converted']), **{k: x[k] for k in SIGNS}, **model[x['text']]}
                   for n, x in enumerate(items)]


def files(work):
    out = THEIRS(work)
    with open(f'{work}/earlier.json', 'rb') as f:
        return {**out, 'raw': {**out['raw'], 'earlier.json': packets.sha(f.read())}}


def freeze(work, relever):
    for p in (FROZEN, ITEMS, VOTES, RECEIPTS, RESULT, f'{work}/replies', f'{work}/receipts', f'{work}/setup'):
        if os.path.exists(p):
            raise SystemExit(f'{os.path.basename(p)} is there already')
    if read(TRAINED) != trained():
        raise SystemExit('run/trained.json is not what practice gives')
    if git('status', '--porcelain', '--', '..'):
        raise SystemExit('commit the code first')
    count, rows = whole(work, relever)
    with open(ITEMS, 'x') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    write(FROZEN, {'count': count, 'kept': len(rows), 'before': git('rev-parse', 'HEAD'), **files(work)})
    print('frozen', len(rows), 'items')


def slack(work, name, end, number, setup):
    """The same for a try of the third reader as ../how_long/result.py's session(), except that nobody can see its tools."""
    here = f'{name}_C'
    sent, reply, text, before = (base.get(work, p) for p in (f'packets/{name}.txt', f'replies/{here}{end}.txt', f'receipts/{here}{end}.json', f'receipts/{here}.try{number}.json'))
    r, before = json.loads(text), json.loads(before)
    if set(r) != packets.RECEIPT | packets.SLACK_MORE or (r['packet'], r['reader'], r['program'], r['try']) != (name, 'C', 'kimi', number) or {k: r[k] for k in before} != before:
        raise SystemExit(f'{here}{end}: not its receipt')
    if r['sent'] != packets.sha(sent) or r['reply'] != packets.sha(reply):
        raise SystemExit(f'{here}{end}: the receipt is of another packet or reply')
    if r['setup'] != setup['sha256'] or r['attest'] != packets.SLACK_SESSION or {r['tools_offered'], r['tool_calls']} != {packets.NOT_SHOWN}:
        raise SystemExit(f'{here}{end}: not a thread as it was shown')
    log, told = (base.get(work, f'logs/{here}{end}.{k}') for k in ('log', 'told.txt'))
    if r['told'] != packets.sha(told) or r['log'] != packets.sha(log) or reading.read_thread(log.decode(), sent.decode(), setup) != (reply.decode().strip(), r['session']):
        raise SystemExit(f'{here}{end}: not the thread that was filed')
    return packets.answers(reply.decode(), packets.asked(sent.decode())), r, packets.sha(text)


def session(work, name, reader, end, number, setup):
    return slack(work, name, end, number, setup) if reader == 'C' else THEIR_SESSION(work, name, reader, end, number, setup)


def setups(work):
    """What a new session of each program is given, as somebody showed it before the first packet."""
    out = {}
    for program, attest in (('claude', packets.BY_PROGRAM), ('gemini', packets.BY_READER_OF_SETUP), ('kimi', packets.SLACK_SETUP)):
        text = base.get(work, f'setup/{program}.json')
        x = json.loads(text)
        if set(x) != packets.SETUP | (packets.SLACK_KEYS if program == 'kimi' else set()) or x['program'] != program or x['attest'] != attest or not x['evidence']:
            raise SystemExit(f'{program}: its setup was not shown')
        out[program] = {**x, 'sha256': packets.sha(text)}
    return out


def settle(votes, count):
    """{number: an answer, or unsettled if all three differ}"""
    return {n: a if a in [votes[str(n)][k] for k in 'AB'] else 'unsettled' for n, a in old.settled(votes, count).items()}


def interval(d, level):
    """The mean and its interval. One statement an article, so redrawing statements is redrawing articles."""
    r = np.random.default_rng(2027)
    means = [d[r.integers(0, len(d), len(d))].mean() for _ in range(DRAWS)]
    return d.mean(), *np.percentile(means, [50 - level / 2, 50 + level / 2])


def without_the_third(out, rows, votes, label, losses):
    """What hangs on the third reader, whose session nobody could check. The primary answers stay as they are."""
    out.append('How much hangs on the third reader (97.5% intervals, for description only). That the three readings agree would not show that every way of settling agrees; the worst and the best are given apart.')
    kinds = {'A alone': lambda v: v['A'], 'B alone': lambda v: v['B'], 'only where A and B agree': lambda v: v['A'] if v['A'] == v['B'] else 'broken'}
    for title, b, a in (('CONVERTING', 'converted', 'model'), ('WHOSE', 'both', 'cheap')):
        low_enough = {}
        for name, say in kinds.items():
            words = [say(votes[str(r['n_item'])]) for r in rows]
            some, y = [r for r, w in zip(rows, words) if w != 'broken'], np.array([float(w == 'yes') for w in words if w != 'broken'])
            if len(some) < 2:
                low_enough[name] = 'unavailable'
                out.append(f'  {title}, {name}: {len(some)} statements, unavailable')
                continue
            lost = losses(some, y)[1]
            mean, low, high = interval(lost[a] - lost[b], 97.5)
            low_enough[name] = 'helps' if low > 0 else 'hurts' if high < 0 else 'inconclusive'
            out.append(f'  {title}, {name}: {len(some)} statements, {int(y.sum())} right, {mean:+.4f} ({low:+.4f} to {high:+.4f}): {low_enough[name]}')
        # Where A and B differ, each statement gets whichever of their two answers moves the mean down, and then up. One that says broken can't be counted for that answer.
        d = {v: losses(rows, np.full(len(rows), v))[1] for v in (0.0, 1.0)}
        d = {v: x[a] - x[b] for v, x in d.items()}
        ends = []
        for choose in (min, max):
            part = []
            for i, r in enumerate(rows):
                two = {votes[str(r['n_item'])][k] for k in 'AB'} - {'broken'}
                if two:
                    part.append(choose(d[float(w == 'yes')][i] for w in two))
            ends.append(np.mean(part))
        out.append(f'  {title}, each disagreement settled one way or the other at worst and at best: {ends[0]:+.4f} to {ends[1]:+.4f}, the mean over the {len(part)} statements that at least one of A and B can use')
        final = [r for r in rows if label[r['n_item']] in packets.ANSWERS[:3]]
        lost = losses(final, np.array([float(label[r['n_item']] == 'yes') for r in final]))[1]
        mean, low, high = interval(lost[a] - lost[b], 97.5)
        main = 'helps' if low > 0 else 'hurts' if high < 0 else 'inconclusive'
        out.append(f'  {title}: ' + ('the three readings without the third reader say the same as the primary answer.' if set(low_enough.values()) == {main} else
                                     f'the primary answer ({main}) DEPENDS on how the disagreements are settled, and the third reader was not a checked clean session.'))


def text_of(rows, votes, fitted, count):
    label = settle(votes, len(rows))
    c = collections.Counter(label.values())
    out = ['Right means that the sentence gives this size for the thing itself. What only follows from a part or from the whole counts as unknown. So this is not about everything that a sentence implies.',
           'The draw: ' + '; '.join(f'{k} {v}' for k, v in count.items()) + '.',
           f"{len(rows)} statements: " + ', '.join(f'{c[a]} {a}' for a in (*packets.ANSWERS, 'unsettled')) + f". The first two readers agree on {sum(v['A'] == v['B'] for v in votes.values())}. Broken and unsettled ones are left out."]
    third = collections.Counter((v['A'], v['B'], v['C']) for v in votes.values() if 'C' in v)
    out.append(f"Of {sum(third.values())} that they differ on, the third sides with A (Claude) on {sum(n for (a, _, x), n in third.items() if x == a)} and with B (Gemini) on {sum(n for (_, b, x), n in third.items() if x == b)}.")
    every, rows = rows, [r for r in rows if label[r['n_item']] in packets.ANSWERS[:3]]
    few = len(rows) < FEWEST or c['yes'] < FEWEST_RIGHT or c['no'] < FEWEST_FALSE
    if few:
        out.append(f'INCONCLUSIVE without scoring: {len(rows)} usable, {c["yes"]} right and {c["no"]} false, where at least {FEWEST}, {FEWEST_RIGHT} and {FEWEST_FALSE} are needed.')
        return '\n'.join(out) + '\n'

    def losses(some, y):
        p = {a: arms.chance(some, a, np.array(fitted['arms'][a]['weights'])) for a in arms.ARMS}
        return p, {a: arms.loss(p[a], y) for a in arms.ARMS}
    lab = np.array([label[r['n_item']] for r in rows])
    y = (lab == 'yes').astype(float)
    p, lost = losses(rows, y)

    def compare(title, b, a, use=None, level=95, says=False, lost=lost):
        use = np.ones(len(lost[a]), bool) if use is None else use
        if use.sum() < 2:
            out.append(f'{title}: {use.sum()} statements')
            return
        mean, low, high = interval((lost[a] - lost[b])[use], level)
        verdict = (': it helps' if low > 0 else ': it hurts' if high < 0 else ': inconclusive') if says else ''
        out.append(f'{title}: {b} over {a}, {use.sum()} statements, log loss lower by {mean:+.4f} ({level}% interval {low:+.4f} to {high:+.4f}){verdict}')
    compare('CONVERTING, primary', 'converted', 'model', level=97.5, says=True)
    compare('WHOSE, primary', 'both', 'cheap', level=97.5, says=True)
    without_the_third(out, every, votes, label, losses)
    out.append('For description only.')
    for a in arms.ARMS:
        line = f'  {a}: log loss {lost[a].mean():.4f}; (right ones shown, others shown) at the cutoff from practice ' + '{:.0%}, {:.0%}'.format(*arms.shown(p[a], y, fitted['arms'][a]['cutoff']))
        out.append(line + ''.join(f'; keeping {s:.0%} here ' + '{:.0%}, {:.0%}'.format(*arms.shown(p[a], y, arms.keeping(p[a], y, s))) for s in KEEP))
    compare('  the sums beside the model', 'cheap', 'converted')
    compare('  the model beside the sums', 'cheap', 'sums')
    sure = lab != 'unknown'
    for name, a, b in (('as asked', 'asked', 'swapped'), ("in the sentence's unit", 'asked_conv', 'swapped_conv')):
        out.append(f'  "more" from "less", {name}: {sum((r[a] > r[b]) == (w == "yes") for r, w in zip(rows, lab) if w != "unknown")} of {sure.sum()}')
    many = np.array([r['many'] > 0 for r in rows])
    parts = [('one amount', ~many), ('several amounts', many), ('without the unknown ones', sure)] + [(k, np.array([r['prop'] == k for r in rows])) for k in sorted({r['prop'] for r in rows})]
    for name, m in parts:
        for title, b, a in (('CONVERTING', 'converted', 'model'), ('WHOSE', 'both', 'cheap')):
            compare(f'  {title}, {name}', b, a, m)
    tally = collections.Counter((r['prolog'], w) for r, w in zip(rows, lab))
    out.append('  amounts.pl alone: ' + '; '.join(f"says {s}, of them {', '.join(f'{tally[s, t]} {t}' for t in packets.ANSWERS[:3])}" for s in packets.ANSWERS[:3]))
    rules = collections.defaultdict(collections.Counter)
    for r, w in zip(rows, lab):
        rules[r['rule'].split('(')[0]][f"{r['prolog']}/{w}"] += 1
    for k in sorted(rules):
        out.append(f"  rule {k}, its answer/the readers': " + ', '.join(f'{a} {n}' for a, n in sorted(rules[k].items())))
    for name, v in (('right', 1.0), ('not right', 0.0)):
        some = [r for r in every if label[r['n_item']] != 'broken']
        both = np.array([v if label[r['n_item']] == 'unsettled' else float(label[r['n_item']] == 'yes') for r in some])
        other = losses(some, both)[1]
        for title, b, a in (('CONVERTING', 'converted', 'model'), ('WHOSE', 'both', 'cheap')):
            compare(f'  {title}, with the unsettled ones counted as {name}', b, a, level=97.5, lost=other)
    return '\n'.join(out) + '\n'


THEIRS, THEIR_SESSION = base.files, base.session
base.BESIDE, base.files, base.session, base.setups, base.text_of = BESIDE, files, session, setups, text_of
check, third, collect, score = base.check, base.third, base.collect, base.score


if __name__ == '__main__':
    {'train': lambda: write(TRAINED, trained()), 'freeze': freeze, 'check': check, 'third': third, 'collect': collect, 'score': score, 'again': lambda w: score(w, True)}[sys.argv[1]](*sys.argv[2:])
