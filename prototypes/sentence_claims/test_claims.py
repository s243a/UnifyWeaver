# SPDX-License-Identifier: MIT OR Apache-2.0
"""The rules get every practice pair right, and an unknown outer word never makes a conflict."""
import dev
import read
import spacy

NLP = spacy.load('en_core_web_sm')


def test_practice():
    rows = list(dev.practice())
    said = read.ask(NLP, [(a, b) for _, a, b, _ in rows])
    assert [r for r, s in zip(rows, said, strict=True) if s != r[3]] == []


def test_unknown_words_claim_nothing():
    did, not_did = 'The girl kicked the ball.', 'The girl did not kick the ball.'
    outer = ['The boy blurted that the girl kicked the ball.',
             'The boy mimed that the girl kicked the ball.',
             'The girl itched to kick the ball.', 'The girl toyed with kicking the ball.']
    asked = [(o, d) for o in outer for d in (did, not_did)]
    assert set(read.ask(NLP, asked)) == {'open'}


if __name__ == '__main__':
    test_practice()
    test_unknown_words_claim_nothing()
    print('ok')
