# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Made-up sentences and replies only."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mended  # noqa: E402  it finds ../amounts
import packets  # noqa: E402
import reading  # noqa: E402

base, G = mended.base, mended.GONE
TEXT = packets.packet([(0, {'sentence': f'The hut at 60°N {G}/ 11°E{G} is 5 metres high.', 'statement': 'The hut is less than 30 feet tall.'}), (1, {'sentence': 'The mill is 9 metres high.', 'statement': 'The mill is more than 90 feet tall.'})])
BARE, REPLY = TEXT.replace(G, ''), '0 yes\n1 no\n'
WRONG = {'a visible change': BARE.replace('5 metres', '6 metres'), 'a space': BARE.replace('60°N /', '60°N/'), 'another invisible one': BARE.replace('hut', 'hu\u200bt', 1), 'cut short': BARE[:-30], 'moved': BARE.replace('The mill', f'The {G}mill', 1),
         'one more': TEXT.replace('The mill', f'The {G}mill', 1), 'twice': TEXT.replace(G, G + G, 1), 'nothing': ''}


def logged(sent, reply=REPLY):
    return '\n'.join(json.dumps({'content': t}) for t in (f'<USER>\n{sent}\n</USER>', reply)).encode()


@pytest.mark.parametrize('sent,missing', [(TEXT, 0), (TEXT.replace(G, '', 1), 1), (BARE, 2)])
def test_it_may_be_missing_where_the_packet_has_it(sent, missing):
    assert mended.strict(logged(sent), TEXT, REPLY) == (missing == 0)
    seen = mended.as_logged(logged(sent), TEXT, REPLY)
    assert seen == sent and TEXT.count(G) - seen.count(G) == missing


@pytest.mark.parametrize('what', WRONG)
def test_nothing_else_may_differ(what):
    assert WRONG[what] not in (TEXT, BARE) and not mended.holds(logged(WRONG[what]), TEXT, REPLY)


def test_the_reply_is_compared_as_it_always_was():
    for log, reply in ((REPLY, '0 yes\n1 yes\n'), (REPLY, f'0 yes\n1{G} no\n'), (f'0 yes\n1{G} no\n', REPLY), (f'0 {G}yes\n1 no\n', REPLY), (REPLY, '')):
        assert not mended.holds(logged(BARE, log), TEXT, reply) and not mended.holds(logged(TEXT, log), TEXT, reply)


def test_a_packet_without_it_is_compared_as_before():
    assert mended.holds(logged(BARE), BARE, REPLY) and not mended.holds(logged(TEXT), BARE, REPLY)


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A reading that stopped as the real one did, with its own hashes in place of the real ones."""
    monkeypatch.setattr(base, 'holds', base.holds)          # put back after each test
    setup = json.dumps({'version': '1', 'model': 'g', 'session': 'probe', 'tools_offered': 60})
    for name, text in {'packets/q000.txt': TEXT, 'packets/q001.txt': TEXT.replace('hut', 'inn'), 'setup/gemini.json': setup, 'reply': REPLY}.items():
        base.new(f'{tmp_path}/{name}', text.encode())
    begin(tmp_path, 'q000')
    with pytest.raises(SystemExit, match='everything stops here'):
        base.file(*said(tmp_path, 'q000', logged(BARE)))
    monkeypatch.setattr(mended, 'REFUSED', {p: packets.sha(base.data(f'{tmp_path}/{p}')) for p in mended.REFUSED})
    monkeypatch.setattr(mended, 'REFUSED_LOG', packets.sha(logged(BARE)))
    return tmp_path


def begin(work, name, k=1):
    base.new(f'{work}/receipts/{name}_B.try{k}.json', {'packet': name, 'reader': 'B', 'try': k, 'started': 'then', 'sent': packets.sha(base.data(f'{work}/packets/{name}.txt')), 'setup': packets.sha(base.data(f'{work}/setup/gemini.json'))})


def said(work, name, log, calls=0, reply=REPLY):
    (work / 'log').write_bytes(log)
    (work / 'reply').write_text(reply)
    (work / 'said.json').write_text(json.dumps({'version': '1', 'model': 'g', 'session': name, 'tools_offered': 60, 'tool_calls': calls, 'attest': packets.BY_READER_OF_LOG, 'reply_file': f'{work}/reply', 'log_file': f'{work}/log', 'log_sha256': packets.sha(log)}))
    return work, name, work / 'said.json'


def test_the_refused_reply_is_filed_once_and_then_the_others(work):
    place, name, found = said(work, 'q000', logged(BARE))
    with pytest.raises(SystemExit, match='stopped before'):
        mended.file(place, name, found)
    mended.first(place, found)
    receipt = json.loads((work / 'receipts/q000_B.json').read_text())
    assert set(receipt) == packets.RECEIPT and (receipt['sent'], receipt['reply'], receipt['try']) == (packets.sha(TEXT), packets.sha(REPLY), 1)
    assert not (work / 'STOPPED').exists() and packets.sha((work / 'STOPPED.mended').read_bytes()) == mended.REFUSED['STOPPED']
    assert json.loads((work / 'mended/q000_B.json').read_text()) == {'has': 2, 'missing': 2, 'log': receipt['log'], 'receipt': packets.sha((work / 'receipts/q000_B.json').read_bytes())}
    with pytest.raises(SystemExit, match='done before'):
        mended.first(place, found)
    begin(work, 'q001')
    other = base.data(f'{work}/packets/q001.txt').decode()
    mended.file(*said(work, 'q001', logged(other.replace(G, '', 1))))
    assert json.loads((work / 'mended/q001_B.json').read_text())['missing'] == 1
    mended.audit(work)
    assert set(json.loads((work / 'mended/audit.json').read_text())['notes']) == {'q000_B', 'q001_B'}


@pytest.mark.parametrize('path', ['packets/q000.txt', 'receipts/q000_B.try1.json', 'STOPPED', 'log', 'reply'])
def test_only_the_very_files_of_that_stop(work, path):
    _, _, found = said(work, 'q000', logged(BARE))
    (work / path).write_bytes((work / path).read_bytes() + b' ' if path != 'reply' else b'0 no\n1 no\n')
    with pytest.raises(SystemExit, match='nothing was filed'):
        mended.first(work, found)
    assert (work / 'STOPPED').exists() and not (work / 'receipts/q000_B.json').exists()


def test_a_part_of_the_reply_is_not_enough(work):
    with pytest.raises(SystemExit, match='not a whole text'):
        mended.first(work, said(work, 'q000', logged(BARE), reply='0 yes\n')[2])


def test_a_tool_call_keeps_the_stop_and_no_later_stop_is_lifted(work):
    with pytest.raises(SystemExit, match='a tool was asked for'):
        mended.first(work, said(work, 'q000', logged(BARE), calls=1)[2])
    assert (work / 'STOPPED').exists() and not (work / 'STOPPED.mended').exists()


def test_a_wrong_form_keeps_the_stop(work, monkeypatch):
    found = said(work, 'q000', logged(BARE, '0: yes\n'), reply='0: yes\n')[2]
    monkeypatch.setattr(mended, 'REFUSED_LOG', packets.sha(logged(BARE, '0: yes\n')))
    with pytest.raises(SystemExit, match='the stop stays'):
        mended.first(work, found)
    assert (work / 'STOPPED').exists() and (work / 'receipts/q000_B.bad.json').exists()
    with pytest.raises(SystemExit, match='stopped before'):
        base.send(work, 'q000')


@pytest.mark.parametrize('key,value', [('log', 'another'), ('try', 2), ('sent', 'another')])
def test_the_first_receipt_must_stay_that_of_the_refused_reply(work, key, value):
    mended.first(work, said(work, 'q000', logged(BARE))[2])
    path = work / 'receipts/q000_B.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
    for step in (mended.audit, mended.audited):
        with pytest.raises(SystemExit, match='not the reply that was refused'):
            step(work)


def test_a_later_stop_stays(work):
    mended.first(work, said(work, 'q000', logged(BARE))[2])
    begin(work, 'q001')
    found = said(work, 'q001', logged('something else'))
    with pytest.raises(SystemExit, match='missing, cut short'):
        mended.file(*found)
    for step in (lambda: mended.file(*found), lambda: mended.first(work, found[2])):
        with pytest.raises(SystemExit, match='stopped before|done before'):
            step()
    assert (work / 'STOPPED').exists()


def test_the_audit_reads_the_logs_again(work):
    mended.first(work, said(work, 'q000', logged(BARE))[2])
    (work / 'logs/q000_B.log').write_bytes(logged(TEXT))
    with pytest.raises(SystemExit, match='not the log of its receipt'):
        mended.audit(work)


HOW = {'poster': 'U1', 'reader': 'U2', 'signed': '', 'dispatch': ''}


def thread(text, reply=REPLY.strip(), sign=''):
    """A thread as the Slack tool gives it back, with the messages cut as the real packet's are."""
    every, out = [('U1', m.replace('**', '*') + '\n*Sent using* Claude') for m in text] + [('U2', reply + sign)], ''
    for k, (w, m) in enumerate(every):
        out += ('=== THREAD PARENT MESSAGE ===' if k == 0 else f'--- Reply {k} of {len(every) - 1} ---') + f'\nFrom: Some One ({w})\nTime: now\nMessage TS: 1.{k:06}\n' + ''.join(f'> {v}\n' for v in m.splitlines()) + '\n'
    return json.dumps({'messages': out, 'pagination_info': 'There are no more messages'})


def test_a_thread():
    want = packets.messages(TEXT)
    bare = [m.replace(G, '') for m in want]
    for some, missing in ((want, 0), (bare, 2)):
        assert mended.read_thread(thread(some), TEXT, HOW) == (REPLY.strip(), '1.000000')
        assert TEXT.count(G) - sum(m.count(G) for m in mended.as_shown(thread(some), TEXT, HOW)) == missing
    with pytest.raises(ValueError, match='not the words'):
        reading.read_thread(thread(bare), TEXT, HOW)
    for other in (WRONG['a visible change'], WRONG['another invisible one'], WRONG['moved'], WRONG['one more']):
        with pytest.raises(ValueError, match='not the words'):
            mended.read_thread(thread(packets.messages(other)), TEXT, HOW)
    for bad, why in ((thread(bare, sign='\n*Sent using* Claude'), 'not signed'), (thread(bare[:-1]), 'not one reply'), (thread([bare[1], bare[0], *bare[2:]]), 'not the words')):
        with pytest.raises(ValueError, match=why):
            mended.read_thread(bad, TEXT, HOW)
    assert mended.read_thread(thread(bare, reply=f'0 yes\n1{G} no'), TEXT, HOW)[0] == f'0 yes\n1{G} no' and packets.answers(f'0 yes\n1{G} no', [0, 1]) is None
    assert packets.messages is mended.messages


def test_the_result_says_it():
    notes = {'q000_B': {'has': 3, 'missing': 3}, 'q001_B': {'has': 0, 'missing': 0}}
    assert 'Missing: 3 in 1 of 2 logs of Gemini, and 0 in 0 of 1 logs of the third reader' in mended.says({'notes': notes, 'threads': {'t000_C': {'has': 2, 'missing': 0}}})
