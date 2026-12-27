#!/usr/bin/env python3
"""Write spaCy's parse and the search words as Prolog facts, run rules.pl, and count the answers.

python from_spacy.py WORDS.json CAND_DIR JUDGE_KEY.json LABELS.jsonl [OUT.jsonl [QA.jsonl]]
Only sentences with the search's words are used, as in ../sentence_structure_test.
"""
import collections
import json
import os
import subprocess
import sys
import tempfile

import spacy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../sentence_structure_test')
import arms  # noqa: E402
import parse_roles  # noqa: E402
import suggest  # noqa: E402

ROLE = {'doer': 'agent', 'acted': 'theme', 'to': 'destination', 'from': 'source', 'place': 'place'}
# The types that spaCy's names give. A common noun gets none.
TYPE = {'GPE': 'place', 'LOC': 'place', 'FAC': 'place', 'DATE': 'time', 'TIME': 'time', 'ORG': 'org', 'PERSON': 'person',
        'MONEY': 'money', 'PERCENT': 'money'}
# Words that name an organisation without saying which kind.
GENERIC = ['company', 'firm', 'organization', 'organisation', 'group', 'agency', 'service', 'institution']


def q(text):
    return "'" + text.replace('\\', '\\\\').replace("'", "\\'") + "'"


def roles(slots):
    return '[' + ', '.join(ROLE[s] for s in slots) + ']'


def search_kinds(nlp, query):
    """The nouns that say what the open side is: the words before the search's action."""
    doc = nlp(query)
    first = next((t for t in doc if t.pos_ in ('NOUN', 'PROPN') and t.dep_ in ('nsubj', 'ROOT', 'nsubjpass')
                  or t.pos_ == 'NOUN' and t.head.pos_ != 'NOUN'), doc[0])
    return sorted({first.lemma_.lower(), *GENERIC})


def facts(nlp, words, cand, points):
    """The Prolog facts, and (event, id, cosine, one-rule verdict) for each sentence."""
    out, rows, links = [], [], []
    for event, w in words.items():
        top = json.load(open(f'{cand}/{event}.json')) if os.path.exists(f'{cand}/{event}.json') else None
        if not top:
            continue
        out.append(f"kind({q(event)}, [{', '.join(map(q, search_kinds(nlp, top['query'])))}]).")
        seen = {}
        for pattern, side, thing, other in w['actions']:
            seen.setdefault((tuple(side), tuple(thing), tuple(other)), len(seen))
        for (side, thing, other), row in seen.items():
            out += [f'wants({q(event)}, {row}, side, {roles(side)}).',
                    f'wants({q(event)}, {row}, thing, {roles(thing)}).',
                    f'wants({q(event)}, {row}, other, {roles(other)}).']
        for r in top['top']:
            text = r['text']
            if not arms.has_words(w, text):
                continue
            s, doc, spots = len(rows), nlp(text), arms.occurrences(w, text)
            old = arms.verdict(w, text, parse_roles.parse(lambda _: doc, text, spots))
            rows.append((event, r['id'], r['cosine'], old))
            out.append(f'asks({s}, {q(event)}).')
            for t in doc:
                out.append(f'word({s}, {t.i}, {q(t.lower_)}, {q(t.lemma_.lower())}, {q(t.pos_)}).')
                if t.head.i != t.i:
                    out.append(f'link({s}, {t.i}, {q(t.dep_)}, {t.head.i}).')
                if t.ent_type_ in TYPE:
                    out.append(f'type({s}, {t.i}, {TYPE[t.ent_type_]}).')
                if t.ent_type_ == 'NORP':
                    out.append(f'nation({s}, {t.i}).')
            acts = [doc.char_span(a, b, alignment_mode='expand').root.i for a, b, *_ in spots]
            out += [f'action({s}, {i}, {seen[tuple(slots)]}).' for i, (_, _, *slots) in zip(acts, spots)]
            side = {t.i for m in arms.re.finditer(rf"\b(?:{w['anchor']})", text, arms.re.I)
                    for t in doc.char_span(m.start(), m.end(), alignment_mode='expand')}
            found, link = suggest.partners(doc, acts, side)
            out += [f'suggests({s}, {by}, {e}, {x}).' for by, e, x in found]
            links.append(link)
            if (event, r['id']) in points:
                a, b = points[event, r['id']]
                out.append(f"points({s}, {doc.char_span(a, b, alignment_mode='expand').root.i}).")
            for name, pattern in (('side', w['anchor']), ('thing', w['thing'])):
                for m in arms.re.finditer(rf'\b(?:{pattern})', text, arms.re.I) if pattern else ():
                    span = doc.char_span(m.start(), m.end(), alignment_mode='expand')
                    out += [f'hit({s}, {name}, {t.i}).' for t in span]
    return sorted(set(out)), rows, links


def run(lines):
    """{sentence: [answer, why, ...]} from rules.pl."""
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/facts.pl', 'w').write(
            ':- encoding(utf8).\n:- discontiguous word/5, link/4, type/3, action/3, hit/3, asks/2, wants/4, kind/2, suggests/4, points/2, unsure/2, nation/2.\n' + '\n'.join(lines))
        goal = ("forall((asks(S, _)), (fallback_rules:answer(S, A, W), "
                "(suggestion(S, attention, P) -> true ; P = none), (suggestion(S, nearness, N) -> true ; N = none), "
                "pointed(S, K), format('~w\\t~w\\t~w\\t~w\\t~w\\t~w~n', [S, A, W, P, N, K])))")
        done = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt', f'{HERE}/rules.pl', f'{HERE}/defaults.pl', f'{d}/facts.pl'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    if done.returncode or done.stderr:
        sys.exit(done.stderr[:2000])
    return {int(s): rest for s, *rest in (x.split('\t') for x in done.stdout.splitlines())}


def labelled(key, labels):
    where = json.load(open(key))
    return {tuple(where[r['n']]): r['right'] for r in map(json.loads, open(labels))}


def show(name, c):
    print(f"\n{name:10}{'right':>8}{'wrong':>8}{'unclear':>9}{'not judged':>12}")
    for a in ('match', 'partial', 'unknown', 'mismatch'):
        print(f'{a:10}' + ''.join(f'{c[a, l]:>{n}}' for l, n in (('yes', 8), ('no', 8), ('unsure', 9), ('not judged', 12))))


def main():
    words, cand, key, labels = sys.argv[1:5]
    nlp = spacy.load('en_core_web_md')
    points = {}
    if len(sys.argv) > 6:
        points = {(r['query'], r['sentence']): (r['start'], r['end']) for r in map(json.loads, open(sys.argv[6]))}
    lines, rows, links = facts(nlp, json.load(open(words)), cand, points)
    new = run(lines)
    label = labelled(key, labels)
    table = {'one rule': collections.Counter(), 'fallback': collections.Counter()}
    names = {'for': 'match', 'against': 'mismatch', 'unknown': 'unknown'}
    answers = []
    for i, (event, sid, cosine, old) in enumerate(rows):
        lab = label.get((event, sid), 'not judged')
        table['one rule'][names[old], lab] += 1
        table['fallback'][new[i][0], lab] += 1
        answers.append({'query': event, 'sentence': sid, 'label': lab, 'one_rule': names[old],
                        'answer': new[i][0], 'why': new[i][1], 'cosine': cosine,
                        'attention': new[i][2], 'nearness': new[i][3], 'pointed': new[i][4], 'link': links[i]})
    if len(sys.argv) > 5:
        open(sys.argv[5], 'w').writelines(json.dumps(a) + '\n' for a in answers)
    print(f'{len(rows)} sentences with the words')
    for name, c in table.items():
        show(name, c)


if __name__ == '__main__':
    main()
