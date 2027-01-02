#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one change after the freeze. README.md says why. The frozen files stay as they are.

    python3 mended.py first WORK said.json          files the one reply that ../amounts/reading.py refused, and lifts that one stop
    python3 mended.py file WORK q001 said.json      like ../amounts/reading.py, for Gemini's other packets
    python3 mended.py audit WORK                    reads all of Gemini's logs again, where they are, and writes mended/audit.json
    python3 mended.py thread WORK t000 said.json    like ../amounts/reading.py, for C
    python mended.py collect | score | again WORK   like ../amounts/result.py, with the audit. The result says by itself what was changed

What may be missing from the message in a log is U+FEFF, at places where the packet has it. Nothing else, and nothing may be there that the
packet doesn't have. A reply is compared as it always was."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../amounts')
import reading  # noqa: E402

GONE, AUDIT = '\ufeff', f'{HERE}/run/audit.json'
REFUSED = {'packets/q000.txt': 'b10464dbd4f9993d6a270cb8fc4f7f466b6210559cee9085e778e2a25d695d76',
           'receipts/q000_B.try1.json': '49be626a08d943627a481c55655818ccbb1a8e558088db926aa6794d37e35bb6',
           'STOPPED': '15d7c69c0fabffa213589f1661affe8054bbf94307b3f7d45f49da3b56c652fc'}
REFUSED_LOG = '48937c53f9f4c0552677b4d1a39efa0d60181b688baa3a77621a5be9cbbfcc0d'          # as the PC printed it a few minutes after the stop
base, packets, strict, strict_thread, messages = reading.base, reading.packets, reading.base.holds, reading.read_thread, reading.packets.messages


def one_space(text):
    return ' '.join(text.split())


def there(sent, seen):
    """For each U+FEFF of sent, in order, whether seen has it. None if anything else is different. seen may have more before and after."""
    m = re.search(re.escape(one_space(sent)).replace(re.escape(GONE), f'({GONE}?)'), one_space(seen))
    return m and m.groups()


def keep(sent, has):
    first_part, *parts = sent.split(GONE)
    return first_part + ''.join(h + p for h, p in zip(has, parts, strict=True))


def as_logged(log, sent, reply):
    """The packet as this log has it: whole, or without some U+FEFF. None if it isn't the log of this packet and this reply."""
    if strict(log, sent, reply):
        return sent
    if GONE not in sent or not strict(log, reply, reply):          # the reply, against the log as it is
        return None
    for line in log.decode().splitlines():
        for text in base.strings(json.loads(line)) if line.strip() else ():
            has = there(sent, text)
            if has is not None and strict(log, keep(sent, has), reply):
                return keep(sent, has)
    return None


def holds(log, sent, reply):
    return as_logged(log, sent, reply) is not None


def as_shown(log, sent, how):
    """The messages of C's packet as its thread has them. What is wrong in any other way stays as it is, for the old check to refuse."""
    want = messages(sent)
    try:
        posts = [reading.signed(text)[0] for _, _, text in reading.thread_of(log)]
    except (ValueError, KeyError, IndexError):
        return want
    has = [there(reading.same(m), reading.same(post)) for m, post in zip(want, posts)]          # Slack changes type marks too, and same() sets those aside
    return [m if h is None else keep(m, h) for m, h in zip(want, has)] + want[len(has):]


def read_thread(log, sent, how):
    """The old check, with the messages as they arrived. It looks at the writers, the order, the signatures and the reply as before."""
    try:
        return strict_thread(log, sent, how)
    except ValueError:
        if GONE not in sent:
            raise
    shown = as_shown(log, sent, how)
    packets.messages = lambda _: shown
    try:
        return strict_thread(log, sent, how)
    finally:
        packets.messages = messages


def note(work, name):
    """What one of Gemini's filed tries shows, from its packet, its log and its receipt."""
    sent, log, receipt = (base.data(f'{work}/{p}') for p in (f'packets/{name[:4]}.txt', f'logs/{name}.log', f'receipts/{name}.json'))
    sent, reply, r = sent.decode(), base.data(f'{work}/replies/{name}.txt').decode(), json.loads(receipt)
    less = as_logged(log, sent, reply)
    if less is None or r['log'] != packets.sha(log) or r['sent'] != packets.sha(sent) or r['reply'] != packets.sha(reply):
        raise SystemExit(f'{name}: not the log of its receipt')
    return {'has': sent.count(GONE), 'missing': sent.count(GONE) - less.count(GONE), 'log': r['log'], 'receipt': packets.sha(receipt)}


def filed(work):
    return sorted(f[:-5] for f in os.listdir(f'{work}/receipts') if re.fullmatch(r'q\d+_B(\.bad2?)?\.json', f))


def file(work, name, found):
    if os.path.exists(f'{work}/STOPPED'):
        raise SystemExit('stopped before: nothing was filed')
    before = set(filed(work))
    base.holds = holds
    base.file(work, name, found)
    for done in set(filed(work)) - before:
        base.new(f'{work}/mended/{done}.json', note(work, done))


def first(work, found):
    """Once, for one try, with the very files of the stop."""
    x, kept = json.loads(base.data(found)), f'{work}/STOPPED.mended'
    if any(os.path.exists(f'{work}/{p}') for p in ('STOPPED.mended', 'mended')) or filed(work) or os.path.exists(f'{work}/receipts/q000_B.try2.json'):
        raise SystemExit('done before: nothing was filed')
    if any(packets.sha(base.data(f'{work}/{p}')) != h for p, h in REFUSED.items()) or packets.sha(base.data(x['log_file'])) != REFUSED_LOG:
        raise SystemExit('not the files of that stop: nothing was filed')
    log, reply = base.data(x['log_file']), base.data(x['reply_file']).decode()
    if not reply.strip() or one_space(reply) not in {one_space(t) for v in log.decode().splitlines() if v.strip() for t in base.strings(json.loads(v))}:
        raise SystemExit('the reply is not a whole text of that log: nothing was filed')
    base.holds = holds
    base.file(work, 'q000', found)          # this raises if a tool was asked for, or another version or model answered, and the stop stays
    for done in filed(work):
        base.new(f'{work}/mended/{done}.json', note(work, done))
    if filed(work) != ['q000_B']:
        raise SystemExit('q000_B is not in the right form: the stop stays, and nothing more is sent')
    os.rename(f'{work}/STOPPED', kept)


def the_first(work):
    r = json.loads(base.data(f'{work}/receipts/q000_B.json'))
    if (r['log'], r['try'], r['sent']) != (REFUSED_LOG, 1, REFUSED['packets/q000.txt']):
        raise SystemExit('q000_B is not the reply that was refused')


def audit(work):
    the_first(work)
    notes = {n: note(work, n) for n in filed(work)}
    if notes != {f[:-5]: json.loads(base.data(f'{work}/mended/{f}')) for f in os.listdir(f'{work}/mended') if f != 'audit.json'}:
        raise SystemExit('not what was noted when they were filed')
    base.new(f'{work}/mended/audit.json', {'notes': notes, 'stop': packets.sha(base.data(f'{work}/STOPPED.mended'))})
    print(len(notes), 'logs of Gemini read again,', sum(n['missing'] > 0 for n in notes.values()), 'with something missing')


def audited(work):
    """The audit from the PC, held against the receipts here, and C's threads, read again here."""
    the_first(work)
    out = json.loads(base.data(f'{work}/mended/audit.json'))
    for name in {*filed(work), *out['notes']}:
        n, receipt = out['notes'].get(name), base.data(f'{work}/receipts/{name}.json') if name in filed(work) else b'{}'
        if not n or packets.sha(receipt) != n['receipt'] or json.loads(receipt)['log'] != n['log'] or n['has'] != base.data(f'{work}/packets/{name[:4]}.txt').decode().count(GONE) or not 0 <= n['missing'] <= n['has']:
            raise SystemExit(f'{name}: the audit is not that of the receipts')
    if out['stop'] != REFUSED['STOPPED'] or packets.sha(base.data(f'{work}/STOPPED.mended')) != out['stop']:
        raise SystemExit('not the stop that was lifted')
    how, threads = json.loads(base.data(f'{work}/setup/kimi.json')), {}
    for f in sorted(os.listdir(f'{work}/receipts')):
        if re.fullmatch(r't\d+_C(\.bad2?)?\.json', f):
            sent, log = base.data(f'{work}/packets/{f[:4]}.txt').decode(), base.data(f'{work}/logs/{f[:-5]}.log').decode()
            read_thread(log, sent, how)
            threads[f[:-5]] = {'has': sent.count(GONE), 'missing': sent.count(GONE) - sum(m.count(GONE) for m in as_shown(log, sent, how)), 'log': packets.sha(log)}
    return {**out, 'threads': threads}


def says(seen):
    """What the result says about the change, by itself."""
    def some(rows):
        gone = [n for n, x in rows.items() if x['missing']]
        return f"{sum(rows[n]['missing'] for n in gone)} in {len(gone)} of {len(rows)} logs"
    return ('\nCHANGED AFTER THE FREEZE, and before anybody looked at an answer (../amounts_mended): the reading stopped at its first packet, because Gemini\'s program left '
            'invisible characters (U+FEFF) out of its log, and the check wanted the very same text. Since then only that character may be missing from a log, where the packet has it. '
            f"The reply that had been refused was filed as it was, and its packet wasn't sent again. Missing: {some(seen['notes'])} of Gemini, and {some(seen['threads'])} of the third reader. No item, answer, score, weight or rule of the codebook was changed.\n")


def result_step(step, work):
    import result
    seen, theirs = audited(work), result.base
    if step == 'collect':
        if os.path.exists(AUDIT):
            raise SystemExit('collected before')
        theirs.collect(work)
        return base.new(AUDIT, seen)
    if not os.path.exists(AUDIT) or json.loads(base.data(AUDIT)) != seen:
        raise SystemExit('not the audit that was collected')
    if theirs.git('status', '--porcelain', '--', AUDIT) or len(theirs.commits(AUDIT)) != 1 or theirs.commits(AUDIT) != theirs.commits(theirs.VOTES):
        raise SystemExit('commit the audit with the votes')
    text_of = theirs.text_of
    theirs.text_of = lambda *given: text_of(*given) + says(seen)
    theirs.score(work, step == 'again')


def main(step, *rest):
    reading.read_thread = read_thread
    steps = {'first': first, 'file': file, 'audit': audit, 'thread': reading.thread, **{s: (lambda work, s=s: result_step(s, work)) for s in ('collect', 'score', 'again')}}
    if step not in steps:
        raise SystemExit(__doc__)
    steps[step](*rest)


if __name__ == '__main__':
    main(*sys.argv[1:])
