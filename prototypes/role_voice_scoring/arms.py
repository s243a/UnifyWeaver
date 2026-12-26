# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer yes, no or open from the words of two sentences, then let roles overrule.

The word rule sees which content words a sentence has and whether it is negated, not who did
what. The role check only ever turns yes or no into open, so the gap between the arms is what
the roles add. Neither knows that some verbs, such as "meet", work both ways.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'sentence_structure_test'))
import parse_roles  # noqa: E402  (written for the sentence structure test, used unchanged)

CONTENT = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM'}


def read(doc):
    """Content words, whether anything is negated, and one role record per verb."""
    words = {t.lemma_.lower() for t in doc if t.pos_ in CONTENT and t.dep_ != 'neg'}
    negative = any(t.dep_ == 'neg' for t in doc)
    events = []
    for token in doc:
        if token.pos_ == 'VERB':
            role = parse_roles.roles_at(token)
            events.append({'verb': token.lemma_.lower(),
                           'doer': name(role['doer']), 'acted': name(role['acted'])})
    return words, negative, events


def name(phrase):
    """'the dog' and 'The dog' are one thing; a pronoun ('?') names nothing."""
    kept = [w for w in phrase.lower().split() if w not in ('the', 'a', 'an', '?')]
    return ' '.join(kept)


def by_words(a, b):
    """If sentence a is true, is sentence b?

    Saying more settles saying less. With "not" it is the other way round: no chase at all
    settles no chase by the dog. A denial conflicts with a claim that says at least as much.
    """
    (words_a, not_a, _), (words_b, not_b, _) = a, b
    if not_a == not_b:
        less, more = (words_a, words_b) if not_a else (words_b, words_a)
        return 'yes' if less <= more else 'open'
    denied, claimed = (words_a, words_b) if not_a else (words_b, words_a)
    return 'no' if denied <= claimed else 'open'


def roles_clash(events_a, events_b):
    """For some verb in both sentences, no two uses of it agree on who did it to whom."""
    for verb in {e['verb'] for e in events_a} & {e['verb'] for e in events_b}:
        uses = [(x, y) for x in events_a for y in events_b if x['verb'] == y['verb'] == verb]
        if all(any(x[s] and y[s] and x[s] != y[s] for s in ('doer', 'acted')) for x, y in uses):
            return True
    return False


def with_roles(a, b, events_a, events_b):
    """The word rule's answer, unless the roles clash. No roles for a sentence: no check."""
    answer = by_words(a, b)
    if answer != 'open' and events_a and events_b and roles_clash(events_a, events_b):
        return 'open'
    return answer
