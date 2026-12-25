"""The arms of the test: each turns a candidate into a tier. Ties keep the cosine order.

A query's words (words_*.json) are written from its sentence alone:
  anchor   pattern for the named side
  thing    pattern for the product or activity, or null when the query names none
  actions  [pattern, slots for the anchor, slots for the thing, slots for the open side] per action
The open side is what the query asks to have named, such as the exporting country.
An action seen from the other side, such as import for export, has its own row.
"""
import random
import re

SLOTS = ('doer', 'acted', 'to', 'from', 'place')
FOR, UNKNOWN, AGAINST = 'for', 'unknown', 'against'


def find(pattern, text):
    return re.search(rf'\b(?:{pattern})', text, re.I)


def occurrences(words, text):
    """Every use of an action word: (start, end, anchor, thing and open slots)."""
    hits = {}
    for pattern, anchor, thing, opened in words['actions']:
        for m in re.finditer(rf'\b(?:{pattern})', text, re.I):
            hits.setdefault(m.start(), (m.start(), m.end(), tuple(anchor), tuple(thing),
                                           tuple(opened)))
    return [hits[k] for k in sorted(hits)]


def has_words(words, text):
    return bool(find(words['anchor'], text) and occurrences(words, text)
                and (not words['thing'] or find(words['thing'], text)))


def settled(value):
    return bool(value) and value != '?'


def fits(slots, pattern, role):
    """True or False when the roles settle it, None when a role is missing or unclear."""
    if any(settled(role[s]) and find(pattern, role[s]) for s in slots):
        return True
    if any(role[s] == '?' for s in slots):
        return None
    if any(settled(role[s]) for s in slots):
        return False
    # The expected place is empty. It is a clear mismatch only if the word fills another one.
    elsewhere = any(settled(role[s]) and find(pattern, role[s]) for s in SLOTS if s not in slots)
    return False if elsewhere else None


def verdict(words, text, roles):
    """Compare one set of roles per occurrence with the query."""
    outcomes = []
    for (_, _, anchor, thing, opened), role in zip(occurrences(words, text), roles, strict=True):
        checks = [fits(anchor, words['anchor'], role)]
        if words['thing']:
            checks.append(fits(thing, words['thing'], role))
        checks.append(any(settled(role[s]) for s in opened) or None)
        checks.append({'fact': True, 'planned': False, 'negated': False}.get(role['status']))
        outcomes.append(FOR if all(c is True for c in checks)
                        else AGAINST if any(c is False for c in checks) else UNKNOWN)
    if FOR in outcomes:
        return FOR
    return AGAINST if outcomes and all(o == AGAINST for o in outcomes) else UNKNOWN


def agreed(words, text, readings):
    """The verdict all annotators lead to, or unknown."""
    verdicts = {verdict(words, text, r) for r in readings}
    return verdicts.pop() if len(verdicts) == 1 else UNKNOWN


def swapped(words, text, roles, rng):
    """The same roles with the doer and the anchor's side exchanged half the time."""
    out = []
    for (_, _, anchor, *_), role in zip(occurrences(words, text), roles, strict=True):
        role = dict(role)
        others = [s for s in (anchor if 'doer' not in anchor else ('to', 'from', 'acted'))
                  if role[s]] or ['to']
        if rng.random() < .5:
            role['doer'], role[others[0]] = role[others[0]], role['doer']
        out.append(role)
    return out


def same_side(words, query, text):
    """Is the anchor on the side of the action where the query has it?"""
    def sides(t):
        spots = [m.start() for m in re.finditer(rf"\b(?:{words['anchor']})", t, re.I)]
        return {a > start for start, *_ in occurrences(words, t) for a in spots}
    return bool(sides(query) & sides(text))


def role_tier(outcome, promote=True, demote=True):
    if outcome == FOR and promote:
        return 2
    if outcome == AGAINST and demote:
        return 0
    return 1


def tiers(words, query, text, gold, parsed, seed):
    """Tier of one candidate under every arm. gold is a list of readings, or None if not needed."""
    if not has_words(words, text):
        return dict.fromkeys(('encoder', 'words', 'word_order', 'gold', 'gold_promote',
                              'gold_demote', 'parsed', 'shuffled'), 0)
    outcome = agreed(words, text, gold)
    shuffled = [swapped(words, text, r, random.Random(f'{seed}|{text}')) for r in gold]
    return {'encoder': 0, 'words': 1, 'word_order': int(same_side(words, query, text)),
            'gold': role_tier(outcome), 'gold_promote': role_tier(outcome, demote=False),
            'gold_demote': role_tier(outcome, promote=False),
            'parsed': role_tier(verdict(words, text, parsed)),
            'shuffled': role_tier(agreed(words, text, shuffled))}
