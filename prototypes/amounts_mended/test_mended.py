# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mended  # noqa: E402  it finds ../amounts
import packets  # noqa: E402
import reading  # noqa: E402

base, G = mended.base, mended.GONE
TEXT = packets.packet([(0, {'sentence': f'The hut at 60°N {G}/ 11°E{G} is 5 metres high.', 'statement': 'The hut is less than 30 feet tall.'}), (1, {'sentence': 'The mill is 9 metres high.', 'statement': 'The mill is more than 90 feet tall.'})])
REPLY = '0 yes\n1 no\n'


def logged(sent, reply=REPLY):
    return '\n'.join(json.dumps({'content': t}) for t in (sent, reply)).encode()


def test_only_this_character_may_be_missing():
    bare = TEXT.replace(G, '')
    assert mended.strict(logged(TEXT), TEXT, REPLY) and not mended.strict(logged(bare), TEXT, REPLY)
    for sent in (TEXT, bare, TEXT.replace(G, '', 1)):
        assert mended.holds(logged(sent), TEXT, REPLY)
    for bad in (bare.replace('5 metres', '6 metres'), bare.replace('60°N /', '60°N/'), bare.replace('hut', 'hu\u200bt', 1), bare[:-30]):
        assert bad != bare and not mended.holds(logged(bad), TEXT, REPLY)
    assert not mended.holds(logged(bare, '0 yes\n1 yes\n'), TEXT, REPLY) and not mended.holds(logged(bare, REPLY), TEXT, G + REPLY)
    assert not mended.holds(logged(bare + G).replace(b'mill', b'mi\\ufeffll'), bare, REPLY)          # a packet without it is compared as before
    assert base.strings is mended.strings


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(base, 'holds', base.holds)          # put back after each test
    setup = {'version': '1', 'model': 'g', 'session': 'probe', 'tools_offered': 60}
    for name, text in {'packets/q000.txt': TEXT, 'setup/gemini.json': json.dumps(setup), 'receipts/q000_B.try1.json': json.dumps({'packet': 'q000', 'reader': 'B', 'try': 1, 'started': 'then', 'sent': packets.sha(TEXT), 'setup': packets.sha(json.dumps(setup))}), 'reply': REPLY}.items():
        base.new(f'{tmp_path}/{name}', text.encode())
    return tmp_path


def said(work, log, calls=0):
    (work / 'log').write_bytes(log)
    (work / 'said.json').write_text(json.dumps({'version': '1', 'model': 'g', 'session': 's', 'tools_offered': 60, 'tool_calls': calls, 'attest': packets.BY_READER_OF_LOG, 'reply_file': f'{work}/reply', 'log_file': f'{work}/log', 'log_sha256': packets.sha(log)}))
    return work, 'q000', work / 'said.json'


def test_the_reply_that_was_refused_is_filed_once(work):
    found = said(work, logged(TEXT.replace(G, '')))
    with pytest.raises(SystemExit, match='everything stops here'):
        base.file(*found)
    mended.file(*found)
    receipt = json.loads((work / 'receipts/q000_B.json').read_text())
    assert set(receipt) == packets.RECEIPT and receipt['sent'] == packets.sha(TEXT) and receipt['reply'] == packets.sha(REPLY) and receipt['try'] == 1
    assert not (work / 'STOPPED').exists() and 'q000_B' in (work / 'STOPPED.mended').read_text()
    assert json.loads((work / 'mended/q000_B.json').read_text()) == {'packet': 'q000', 'left out of the log': 2, 'log': receipt['log'], 'after a stop': True}
    with pytest.raises(SystemExit, match='filed already'):
        mended.file(*found)


def test_nothing_is_noted_where_nothing_was_missing(work):
    mended.file(*said(work, logged(TEXT)))
    assert (work / 'receipts/q000_B.json').exists() and not (work / 'mended').exists()


def test_everything_else_still_stops(work):
    (work / 'STOPPED').write_text('then q000_B: a tool was asked for\n')
    with pytest.raises(SystemExit, match='for another reason'):
        mended.file(*said(work, logged(TEXT)))
    (work / 'STOPPED').unlink()
    with pytest.raises(SystemExit, match='missing, cut short'):
        mended.file(*said(work, logged(TEXT.replace(G, '').replace('5 metres', '6 metres'))))
    assert (work / 'STOPPED').exists() and not (work / 'receipts/q000_B.json').exists()
    with pytest.raises(SystemExit, match='a tool was asked for'):
        mended.file(*said(work, logged(TEXT.replace(G, '')), calls=1))
    assert (work / 'STOPPED').exists()          # a stop is lifted only by a clean reply


def test_a_thread(monkeypatch):
    how = {'poster': 'U1', 'reader': 'U2', 'signed': '', 'dispatch': ''}
    every = [('U1', m + '\n*Sent using* Claude') for m in packets.messages(TEXT)] + [('U2', REPLY.strip())]

    def thread(change=lambda t: t):
        out = ''
        for k, (w, m) in enumerate(every):
            out += ('=== THREAD PARENT MESSAGE ===' if k == 0 else f'--- Reply {k} of {len(every) - 1} ---') + f'\nFrom: Some One ({w})\nTime: now\nMessage TS: 1.{k:06}\n' + ''.join(f'> {v}\n' for v in change(m.replace('**', '*')).splitlines()) + '\n'
        return json.dumps({'messages': out, 'pagination_info': 'There are no more messages'})
    bare = thread(lambda t: t.replace(G, ''))
    assert reading.read_thread(thread(), TEXT, how)[0] == REPLY.strip()
    with pytest.raises(ValueError, match='not the words'):
        reading.read_thread(bare, TEXT, how)
    monkeypatch.setattr(reading, 'same', reading.same)
    monkeypatch.setattr(reading, 'thread', lambda *words: None)
    mended.main('thread')
    assert reading.read_thread(bare, TEXT, how)[0] == REPLY.strip() and reading.read_thread(thread(), TEXT, how)[0] == REPLY.strip()
    with pytest.raises(ValueError, match='not the words'):
        reading.read_thread(thread(lambda t: t.replace('5 metres', '6 metres')), TEXT, how)
