# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check the scorer with made-up answers. Needs no model, no GUM and no real answer.

    python3 test_score_real.py
"""
import copy
import json

import score_real as s


def rows(spec, doc='d'):
    """spec: (gold, claims, events) a question, three questions a document."""
    return [{'doc': f'{doc}{i // 3}', 'gold': g, 'claims': c, 'events': e}
            for i, (g, c, e) in enumerate(spec)]


def refused(change):
    data = copy.deepcopy(real)
    change(data)
    try:
        s.check_draw(data)
    except (AssertionError, KeyError):
        return True
    return False


# Claims is always right, events says yes to everything.
clear = rows([('yes', 'yes', 'yes'), ('open', 'open', 'yes'), ('no', 'no', 'yes')] * 10)
assert [m[0] for m in s.marks({'scope': clear, 'ordinary': clear})] == ['pass'] * 5
assert s.over_documents(clear, s.fewer_wrong) == (-200 / 3, -200 / 3)
# Documents of different sizes: the rate is per question of each draw.
uneven = rows([('open', 'open', 'yes')] * 4)
assert s.over_documents(uneven, s.fewer_wrong) == (-100, -100)
# Always open: never unsafe, but not reliable and not found.
silent = rows([('yes', 'open', 'yes'), ('open', 'open', 'yes'), ('no', 'open', 'yes')] * 10)
assert [m[0] for m in s.marks({'scope': silent, 'ordinary': silent})] == [
    'pass', 'fail', 'fail', 'fail', 'fail']
# Nothing to count is inconclusive, and gives no range.
assert {m[0] for m in s.marks({'scope': [], 'ordinary': []})} == {'inconclusive'}
assert s.over_documents(rows([('open', 'open', 'open')]), s.precision) is None
# One document with every yes and no: some draws miss it, so there is no range.
thin = rows([('yes', 'yes', 'yes')] * 3) + rows([('open', 'open', 'open')] * 3, 'e')
assert [m[0] for m in s.marks({'scope': thin, 'ordinary': thin})][1:] == ['inconclusive'] * 4

real = [json.loads(line) for line in s.lines_of('statements.jsonl')]
s.check_draw(real)
assert sum(r['statement'] == '=' for r in real) == 17
assert refused(lambda d: d[0].update(type='denied' if d[0]['type'] != 'denied' else 'plain'))
assert refused(lambda d: d[0].update(sent_id=d[3]['sent_id']))
assert refused(lambda d: d[0].update(sentence_sha='0' * 16))
assert refused(lambda d: d[0].update(sample='ordinary' if d[0]['sample'] == 'scope' else 'scope'))
assert refused(lambda d: d.__delitem__(slice(0, 3)))
print('ok')
