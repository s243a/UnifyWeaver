# SPDX-License-Identifier: MIT OR Apache-2.0
"""spaCy's parse of a sentence, as the JSON that claims.pl reads.

Roles are found as in parse_roles.py, with two additions: who acts in "asked the boy to leave",
and both names in "the girl and the boy".
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for near in ('sentence_structure_test', 'role_voice_scoring'):
    sys.path.insert(0, os.path.join(HERE, '..', near))
import arms  # noqa: E402
import parse_roles  # noqa: E402

NOBODY = {'nobody', 'nothing', 'none', 'one', 'neither', 'somebody', 'someone', 'something',
          'anybody', 'anyone', 'anything', 'everybody', 'everyone', 'everything'}


def child(token, *deps):
    return next((c for c in token.children if c.dep_ in deps), None)


def names(token):
    """The names in a noun phrase: "neither the girl nor the boy" has two."""
    if token is None:
        return []
    token = parse_roles.resolve(token)  # "the boy who left"
    if token.pos_ == 'PRON' and token.lower_ not in NOBODY:
        return [token.lower_]
    inner = next((n for p in token.children if p.lower_ == 'of' for n in p.children), None)
    if token.lower_ in NOBODY and inner is not None:  # "none of the girls"
        return names(inner)
    other = child(token, 'conj')
    joined = other is not None and (child(token, 'cc') or token).lower_ in ('and', 'nor')
    leave = {t.i for t in other.subtree} if joined else set()
    words = ' '.join(t.text for t in token.subtree if t.i not in leave)
    if not joined:
        words = parse_roles.phrase(token)
    kept = [w for w in arms.name(words).split()
            if w not in ('no', 'not', 'any', 'some', 'neither', 'and', 'nor', 'both', 'one')]
    first = [] if not kept or set(kept) <= NOBODY else [' '.join(kept)]
    return first + (names(other) if joined else [])


def name(token):
    return '|'.join(names(token))


def controller(token):
    """Who would do it in "asked the boy to leave", "kept the boy from leaving", "was glad to
    leave": the object if there is one, or else the subject. "Promised" keeps the subject.
    """
    above = token.head.head if token.dep_ == 'pcomp' else token.head
    who = child(above, 'dobj') if above.lemma_ != 'promise' else None
    who = who or child(above, 'nsubj', 'nsubjpass')
    if who is None and above.dep_ in ('acomp', 'attr'):
        who = child(above.head, 'nsubj')
    return who or parse_roles.subject(above)[0]


def roles(token):
    """Who does it and who it is done to; '' where the sentence doesn't say."""
    if token.pos_ == 'AUX':
        return name(parse_roles.subject(token)[0]), ''
    by = next((n for p in token.children if p.dep_ == 'agent' for n in p.children), None)
    thing = child(token, 'dobj')
    subject = child(token, 'nsubj', 'nsubjpass')
    passive = child(token, 'auxpass') is not None or token.tag_ == 'VBN' and token.dep_ == 'acl'
    controlled = token.dep_ == 'xcomp' or token.dep_ == 'pcomp' and token.head.lower_ in ('from',
                                                                                          'for')
    if subject is None:
        subject = controller(token) if controlled else parse_roles.subject(token)[0]
    return (name(by), name(subject)) if passive else (name(subject), name(thing))


def tokens(doc):
    return [{'i': t.i, 'w': t.lower_, 'l': t.lemma_.lower(), 'pos': t.pos_, 'tag': t.tag_,
             'dep': t.dep_, 'h': -1 if t.head.i == t.i else t.head.i,
             **dict(zip(('doer', 'acted'),
                        roles(t) if t.pos_ in ('VERB', 'AUX') else ('', '')))} for t in doc]


def ask(nlp, asked, goal='main'):
    """Answers for (sentence 1, sentence 2) pairs: yes, no, open or depends."""
    texts = sorted({s for pair in asked for s in pair})
    data = {'sentences': [{'text': s, 'tokens': tokens(nlp(s))} for s in texts],
            'pairs': [list(p) for p in asked]}
    out = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt',
                          os.path.join(HERE, 'claims.pl')],
                         input=json.dumps(data), capture_output=True, text=True, timeout=120)
    if out.returncode or out.stderr:
        sys.exit(out.stderr)
    if goal == 'show':
        return out.stdout
    answers = out.stdout.split()
    assert len(answers) == len(asked)
    return answers


if __name__ == '__main__':
    import spacy
    print(ask(spacy.load('en_core_web_sm'), [(s, s) for s in sys.argv[1:]], goal='show'))
