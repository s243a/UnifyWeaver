#!/usr/bin/env python3
"""How often is the pronoun rule right on the 60 labelled pronouns of ../attention_links/sample.json?

WNDB=<WordNet 3.0 folder> python pronoun_look.py RELEVER_DIR ATTENTION_PICKS [LABELS]

ATTENTION_PICKS is the output of ../attention_links/links.py pronouns for the same labels
"""
import collections
import json
import os
import subprocess
import sys
import tempfile

import word_types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../attention_links')

FORMS = {'he': 'he', 'him': 'he', 'his': 'he', 'himself': 'he', 'she': 'she', 'her': 'she', 'hers': 'she',
         'it': 'it', 'its': 'it', 'itself': 'it', 'they': 'they', 'them': 'they', 'their': 'they', 'themselves': 'they'}
WAYS = ('plain', 'typed', 'fallback', 'by_type')
NAME = {'PERSON': 'person', 'NORP': 'person', 'ORG': 'org', 'GPE': 'place', 'LOC': 'place', 'FAC': 'place', 'DATE': 'time', 'TIME': 'time'}


def subject(verb):
    return next((c for c in verb.children if c.dep_ in ('nsubj', 'nsubjpass')), None)


def clause_subject(token):
    """The subject of the nearest verb above the token that has one, unless that is the token itself."""
    for up in token.ancestors:
        s = subject(up)
        if s is not None and s != token and token not in s.subtree:
            return s
        if up.dep_ == 'ROOT':
            return None


def kind_of(t):
    if t.lower_ in ('i', 'we', 'you'):
        return 'person'
    if t.pos_ == 'PRON':
        return 'pointer'      # that, which, one: names nothing by itself
    if t.ent_type_:
        return NAME.get(t.ent_type_, 'thing')
    return word_types.kind(t.lemma_) or 'unknown' if t.pos_ == 'NOUN' else 'unknown'


def facts(p, doc):
    out = []
    for n, sent in enumerate(doc.sents):
        s = subject(sent.root)
        if s is not None:
            out.append(f'subject({p}, {n}, {s.i}).')
        o = next((c for c in sent.root.children if c.dep_ == 'dobj'), None)
        if o is not None:
            out.append(f'object({p}, {n}, {o.i}).')
        for t in sent:
            form = FORMS.get(t.lower_)
            if form is None and t.pos_ not in ('NOUN', 'PROPN', 'PRON'):
                continue
            out.append(f'at({p}, {t.i}, {n}).')
            kind = kind_of(t)
            if t.pos_ in ('NOUN', 'PROPN') and t.dep_ != 'compound':
                out.append(f'noun({p}, {n}, {t.i}).')
            many = t.tag_ in ('NNS', 'NNPS') or {'conj', 'cc'} <= {c.dep_ for c in t.children}
            out += [f'type({p}, {t.i}, {kind}).', f"number({p}, {t.i}, {'many' if many else 'one'})."]
            if form:
                out.append(f'pronoun({p}, {t.i}, {form}).')
                own = clause_subject(t) if t.dep_ not in ('nsubj', 'nsubjpass') else None
                if own is not None:
                    out.append(f'within({p}, {t.i}, {own.i}).')
    return out


def ask(lines, wanted):
    """{(paragraph, way): word} for wanted = [(paragraph, pronoun)]."""
    with tempfile.TemporaryDirectory() as d:
        order = 'noun/3, subject/3, object/3, within/3, at/3, pronoun/3, type/3, number/3'
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(f':- discontiguous {order}.\n' + '\n'.join(lines) + '\n'
                    + '\n'.join(f'wanted({p}, {x}).' for p, x in wanted))
        goal = ('forall((wanted(P, X), member(W, [plain, typed, fallback, by_type]), refers(W, P, X, Y)), '
                "format('~w ~w ~w~n', [P, W, Y]))")
        done = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt', f'{HERE}/pronouns.pl', f'{d}/facts.pl'],
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    if done.returncode or done.stderr:
        sys.exit(done.stderr[:2000])
    return {(int(p), w): int(y) for p, w, y in (line.split() for line in done.stdout.splitlines())}


def count_word(i, doc):
    return None if i is None else doc[i].lower_


def count_pairs(count):
    return [(k, n) for k, n in count.items() if len(k) == 2 and isinstance(k[1], bool)]


def main():
    import spacy

    import links
    nlp = spacy.load('en_core_web_md')
    items = [r for r in links.sample(*sys.argv[1:2], *sys.argv[3:]) if r.get('right')]
    docs = [nlp(r['text']) for r in items]
    found = ask([x for p, d in enumerate(docs) for x in facts(p, d)], [(p, r['pronoun']) for p, r in enumerate(items)])
    count = collections.Counter()
    # Attention's pick for the same pronouns, from the earlier run: head 5-4 of BERT base (Clark et al. 2019).
    with open(sys.argv[2]) as f:
        head = [json.loads(line.rsplit('}', 1)[0] + '}')['picks']['head 5-4'] for line in f if line.startswith('{"title')]
    assert len(head) == len(items)
    for p, (r, d) in enumerate(zip(items, docs)):
        t = d[r['pronoun']]
        kind = 'subject' if t.dep_ in ('nsubj', 'nsubjpass') else 'other'
        count[kind, 'all'] += 1
        for w in WAYS:
            y = found.get((p, w))
            got = 'none' if y is None else 'right' if d[y].lower_ in r['right'].split() else 'wrong'
            count[kind, w, got] += 1
        rule = count_word(found.get((p, 'fallback')), d)
        for w, pick in (('attention', head[p]), ('fallback, then attention', rule or head[p])):
            count[kind, w, 'right' if pick in r['right'].split() else 'wrong'] += 1
        count['rule and attention agree' if rule == head[p] else 'they differ', rule in r['right'].split() if rule else None] += 1
        print(json.dumps({'title': r['title'], 'pronoun': t.text, 'is': kind, 'right': r['right'],
                          **{w: d[found[p, w]].text if (p, w) in found else None for w in WAYS}, 'attention': head[p]}, ensure_ascii=False))
    for kind in ('subject', 'other'):
        print(f"\n{kind} pronouns: {count[kind, 'all']}")
        for w in (*WAYS, 'attention', 'fallback, then attention'):
            print(f"  {w:26}" + '  '.join(f'{g} {count[kind, w, g]:2}' for g in ('right', 'wrong', 'none')))
    print()
    for (what, ok), n in sorted(count_pairs(count)):
        print(f'{what}, rule right {ok}: {n}')


if __name__ == '__main__':
    main()
