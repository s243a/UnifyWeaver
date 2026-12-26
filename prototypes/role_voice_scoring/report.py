# SPDX-License-Identifier: MIT OR Apache-2.0
"""Count what the arms got right. Reads answers only, never a sentence."""
import collections

SCENES = ('chase', 'follow', 'see', 'help', 'phone', 'visit')
ANSWERS = ('yes', 'no', 'open')
ARMS = ('always open', 'words', 'spaCy roles', 'our parser', 'written roles', 'trained model')
SWAPPED = [f'{s}_{p}' for s in SCENES for p in ('swap', 'swap_passive', 'negated_swap')]
VOICE = [f'{s}_{p}' for s in SCENES for p in ('voice', 'negated_voice')]
NINE = ('voice', 'negated_voice', 'swap', 'swap_passive', 'negated', 'negated_passive',
        'negated_swap', 'agent_left_out', 'nobody_did')


def right(rows, arm):
    return sum(r[arm] == r['gold'] for r in rows)


def by_pair(rows):
    pairs = collections.defaultdict(list)
    for r in rows:
        pairs[r['id']].append(r)
    return pairs


def report(rows, cosine):
    single = [r for r in rows if r['gold'] != 'depends']
    lines = ['"spaCy roles", "our parser" and "written roles" are the word rule plus the role '
             'check.', '']

    def table(title, parts, count=right):
        lines.append(f'{title:<44}' + ''.join(f'{a:>15}' for a in ARMS))
        for label, part in parts:
            lines.append(f'  {label + f" ({len(part)})":<42}'
                         + ''.join(f'{count(part, a):>15}' for a in ARMS))
        lines.append('')

    def pick(ids):
        wanted = set(ids)
        found = [r for r in single if r['id'] in wanted]
        assert len(found) == 2 * len(wanted) > 0
        return found

    table('Directions right', [('all', single), ('without an extra fact',
                                                 [r for r in single if not r['given']]),
                               ('with an extra fact, not shown to any arm',
                                [r for r in single if r['given']])])
    table('By answer', [(a, [r for r in single if r['gold'] == a]) for a in ANSWERS])
    table('Decision sets', [
        ('swapped roles', pick(SWAPPED)),
        ('  second sentence positive', pick(i for i in SWAPPED if 'negated' not in i)),
        ('  second sentence negated', pick(i for i in SWAPPED if 'negated' in i)),
        ('voice', pick(VOICE)),
        ('  positive', pick(i for i in VOICE if 'negated' not in i)),
        ('  negated', pick(i for i in VOICE if 'negated' in i))])
    table('By group', [(g, [r for r in single if r['group'] == g])
                       for g in dict.fromkeys(r['group'] for r in rows)])
    table('By scene, its nine pairs', [(s, pick(f'{s}_{p}' for p in NINE)) for s in SCENES])
    table('Both sentences read by our parser', [('directions', [r for r in single
                                                                if r['both parsed']])])

    pairs = {i: p for i, p in by_pair(rows).items() if all(r['gold'] != 'depends' for r in p)}

    def whole(part, arm):
        return sum(all(r[arm] == r['gold'] for r in pairs[i]) for i in part)

    def is_mutual(i, arm, answer):
        return all(r[arm] == answer for r in pairs[i])

    table('Pairs with both directions right', [('all', list(pairs)),
                                               ('without an extra fact',
                                                [i for i in pairs if not pairs[i][0]['given']])],
          whole)
    for title, answer in (('Same claim (yes both ways)', 'yes'), ('Conflict (no both ways)', 'no')):
        real = [i for i in pairs if is_mutual(i, 'gold', answer)]
        rest = [i for i in pairs if i not in real]
        table(title, [('found, of the real ones', real), ('false alarms, of the others', rest)],
              lambda part, arm, answer=answer: sum(is_mutual(i, arm, answer) for i in part))

    lines.append('Against words alone: fixed, broken (all 244; without an extra fact)')
    for arm in ARMS[2:]:
        cells = []
        for part in (single, [r for r in single if not r['given']]):
            fixed = sum(r[arm] == r['gold'] != r['words'] for r in part)
            broken = sum(r['words'] == r['gold'] != r[arm] for r in part)
            cells.append(f'{fixed:>5}{broken:>5}')
        lines.append(f'  {arm:<20}' + '   '.join(cells))
    swapped, voice = (right(pick(ids), 'spaCy roles') for ids in (SWAPPED, VOICE))
    passed = swapped >= 30 and voice >= 22
    lines += ['', f'Mechanism check, spaCy roles: swapped {swapped} of 36 (needs 30), voice '
              f'{voice} of 24 (needs 22): {"pass" if passed else "fail"}', '']

    unsure = [r for r in rows if r['gold'] == 'depends']
    lines.append(f'What the arms say on the {len(unsure)} "depends" directions (none can answer '
                 '"depends"); in brackets, without unclear_it_dog')
    for arm in ARMS:
        said, less = (collections.Counter(r[arm] for r in part) for part in
                      (unsure, [r for r in unsure if r['id'] != 'unclear_it_dog']))
        lines.append(f'  {arm:<20}' + ', '.join(f'{a} {said[a]} ({less[a]})' for a in ANSWERS))

    lines += ['', 'Cosine of the two sentences (MiniLM), one number a pair, no cut-off']
    for label, ids in (('voice', VOICE), ('swapped', [i for i in SWAPPED if 'neg' not in i]),
                       ('negated', [f'{s}_{p}' for s in SCENES
                                    for p in ('negated', 'negated_passive')])):
        values = [cosine[i] for i in ids]
        lines.append(f'  {label:<9}{len(values):>3} pairs: {min(values):.3f} to {max(values):.3f}, '
                     f'mean {sum(values) / len(values):.3f}')
    for label, ids in (('swap', ('swap', 'swap_passive')),
                       ('denial', ('negated', 'negated_passive'))):
        above = sum(cosine[f'{s}_voice'] > cosine[f'{s}_{p}'] for s in SCENES for p in ids)
        lines.append(f'  the same claim in the other voice scores above the {label}: {above} of 12')
    return '\n'.join(lines) + '\n'
