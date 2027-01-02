# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The whole reading in a copy, from the stop to the result, with the made-up sentences of ../amounts/test_result.py."""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../amounts')
theirs = pytest.importorskip('test_result')
place = theirs.place
G = '\ufeff'


@pytest.fixture
def marked(monkeypatch, request):
    rows = theirs.rows()
    monkeypatch.setattr(theirs, 'rows', lambda: [{**r, 'text': r['text'].replace('below it', f'below{G} it')} for r in rows])
    p = request.getfixturevalue('place')
    shutil.copytree(HERE, p.top / 'prototypes/amounts_mended', ignore=shutil.ignore_patterns('__pycache__', 'run'))
    return p


def test_rehearsal(marked):
    p, packets, sha = marked, theirs.packets, theirs.result.sha
    w, script = p.work, p.top / 'prototypes/amounts_mended/mended.py'
    p.commit()
    p.step('freeze')
    p.commit()
    p.setups()
    names = sorted(f[:-4] for f in os.listdir(w / 'packets'))
    held = {n: (w / f'packets/{n}.txt').read_text().count(G) for n in names}
    assert held['q000'] and len(names) >= 2

    def gemini(name, step, fails=None, change=None):
        """Gemini's program leaves the character out of its log."""
        if name != 'q000' or step == 'reading.py':
            p.run('reading.py', 'send', w, name)
        reply = p.reply(name, change or {0: 'broken', 3: 'no'}, '{} {}')
        p.write(reply=reply, log=json.dumps([(w / f'packets/{name}.txt').read_text().replace(G, ''), reply, name]))
        p.write(**{'said.json': {'version': '1', 'model': 'g', 'session': f'g{name}', 'tools_offered': 57, 'tool_calls': 0, 'attest': packets.BY_READER_OF_LOG, 'reply_file': str(p.top / 'reply'), 'log_file': str(p.top / 'log'), 'log_sha256': sha(p.top / 'log')}})
        return p.run(step, *(['first', w] if step == script and name == 'q000' else ['file', w, name]), p.top / 'said.json', fails=fails)
    gemini('q000', 'reading.py', fails='everything stops here')
    p.run('reading.py', 'send', w, 'q001', fails='stopped before')
    gemini('q000', script, fails='not the files of that stop')          # the real ones are pinned
    text = script.read_text()
    for path, old in pins(text).items():
        text = text.replace(old, sha(w / path))
    script.write_text(text.replace("REFUSED_LOG = '48937c53f9f4c0552677b4d1a39efa0d60181b688baa3a77621a5be9cbbfcc0d'", f"REFUSED_LOG = '{sha(p.top / 'log')}'"))
    p.commit()
    assert 'q000_B filed' in gemini('q000', script)
    for name in names[1:]:
        assert 'filed' in gemini(name, script)
    for name in names:
        p.claude('claude', name, 'A')
    p.run(script, 'audit', w)
    assert {n[:4]: x['missing'] for n, x in json.loads((w / 'mended/audit.json').read_text())['notes'].items()} == held
    p.step('third')
    sent = (w / 'packets/t000.txt').read_text()
    p.run('reading.py', 'post', w, 't000')
    reply = p.reply('t000', None, '{} {}')
    p.write(told='I read only that thread.', reply=reply, log=theirs.slack([m.replace(G, '') for m in packets.messages(sent)], reply, ts=5))
    p.write(**{'said.json': {'version': packets.SELF + '3', 'model': packets.SELF + 'k', 'session': '5.000000', 'address': 'https://x.example/p5000000', 'told_file': str(p.top / 'told'), 'attest': packets.SLACK_SESSION, 'reply_file': str(p.top / 'reply'), 'log_file': str(p.top / 'log')}})
    assert 'filed' in p.run(script, 'thread', w, 't000', p.top / 'said.json')
    with p.fault(w / 'mended/audit.json', '"missing": ', '"missing": 9'):
        p.run(script, 'collect', w, fails='the audit is not that of the receipts')
    with p.fault(w / 'receipts/q001_B.json', '"started": "2', '"started": "3'):
        p.run(script, 'collect', w, fails='the audit is not that of the receipts')
    p.run(script, 'collect', w)
    p.run(script, 'score', w, fails='commit the audit')
    p.commit()
    said = p.run(script, 'score', w)
    assert 'CHANGED AFTER THE FREEZE' in said and f'{sum(held.values())} in {sum(n > 0 for n in held.values())} of {len(names)} logs of Gemini' in said and f"{sent.count(G)} in {1 if G in sent else 0} of 1 logs of the third" in said
    assert (p.mine / 'run/result.txt').read_text() in said
    p.run(script, 'again', w)
    p.step('again', fails='not the words of the packet')          # the old script still refuses such a thread


def pins(text):
    """The pinned hashes, read from the script"""
    found = {}
    exec(text[text.index('REFUSED = '):text.index('REFUSED_LOG')], found)
    return found['REFUSED']
