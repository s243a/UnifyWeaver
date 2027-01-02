# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python -m pytest test_check_treebank.py      # needs nothing but Python"""
import check_treebank as T

BLOCK = """# sent_id = x_bio_1
# text = Maria didn't see the cars that were sold by Lee and ran.
1\tMaria\tMaria\tPROPN\t_\t_\t4\tnsubj\t4:nsubj|12:nsubj\t_
2-3\tdidn't\t_\t_\t_\t_\t_\t_\t_\t_
2\tdid\tdo\tAUX\t_\t_\t4\taux\t4:aux\t_
3\tn't\tnot\tPART\t_\t_\t4\tadvmod\t4:advmod\t_
4\tsee\tsee\tVERB\t_\t_\t0\troot\t0:root\t_
5\tthe\tthe\tDET\t_\t_\t6\tdet\t6:det\t_
6\tcars\tcar\tNOUN\t_\t_\t4\tobj\t4:obj|9:nsubj:pass\t_
7\tthat\tthat\tPRON\t_\t_\t9\tnsubj:pass\t6:ref\t_
8\twere\tbe\tAUX\t_\t_\t9\taux:pass\t9:aux:pass\t_
9\tsold\tsell\tVERB\t_\t_\t6\tacl:relcl\t6:acl:relcl\t_
10\tby\tby\tADP\t_\t_\t11\tcase\t11:case\t_
11\tLee\tLee\tPROPN\t_\t_\t9\tobl:agent\t9:obl:agent\t_
12\tran\trun\tVERB\t_\t_\t4\tconj\t4:conj:and\t_
"""


def row(tmp_path, text=BLOCK):
    p = tmp_path / 'x.conllu'
    p.write_text(text + '\n')
    return list(T.load(p))


def test_places_and_links(tmp_path):
    (text, words, links), = row(tmp_path)
    assert all(text[w[0]:].startswith(w[1]) for w in words.values())
    assert T.gold(words, links) == {4: ({1}, {6}, set()), 9: ({6}, set(), {11}), 12: ({1}, set(), set())}
    assert list(T.load(tmp_path / 'x.conllu', ['news'])) == []


def test_score(tmp_path):
    (text, words, links), = row(tmp_path)
    at = {w[1]: w[0] for w in words.values()}
    c, wrong = T.score(words, links, [(at['see'], at['Maria'], at['cars']), (at['sold'], at['Lee'], at['Lee'])])
    assert (c['verbs'], c['missed']) == (3, 1)
    assert (c['subject there'], c['subject said'], c['subject right']) == (3, 2, 1)
    assert (c['object there'], c['object said'], c['object right']) == (1, 1, 1)           # "by Lee" isn't a wrong object
    assert (c['agent there'], c['agent right']) == (1, 1)
    assert [w[:2] for w in wrong] == [('subject', 'sold'), ('subject', 'ran')]


def test_an_object_that_is_not_there_is_wrong(tmp_path):
    (_, words, links), = row(tmp_path)
    c, _ = T.score(words, links, [(words[12][0], words[1][0], words[6][0])])
    assert (c['object said'], c['object right']) == (1, 0)


def test_a_title_and_a_name_are_one_phrase_but_a_determiner_is_not():
    links = [(1, 'flat', 2), (5, 'nsubj', 1), (1, 'obl', 3), (1, 'det', 4), (1, 'nummod', 6), (7, 'nmod:desc', 1)]
    assert T.same_phrase(2, {1}, links) and T.same_phrase(7, {1}, links)
    assert not any(T.same_phrase(i, {1}, links) for i in (3, 4, 6, None))


def test_strict_wants_the_head():
    words = {1: (0, 'Jean', 'PROPN', 'nsubj'), 2: (5, 'Monnet', 'PROPN', 'flat'), 3: (12, 'slept', 'VERB', 'root')}
    c, _ = T.score(words, [(3, 'nsubj', 1), (1, 'flat', 2)], [(12, 5, None)])
    assert (c['subject right'], c['subject strict']) == (1, 0)


def test_what_is_said_about_other_words_is_counted(tmp_path):
    (text, words, links), = row(tmp_path)
    at = {w[1]: w[0] for w in words.values()}
    c, _ = T.score(words, links, [(at['cars'], at['Maria'], None), (at['were'], None, None), (at['ran'], None, 999), (at['ran'], at['Maria'], None), (999, None, None)])
    assert [c[k] for k in ('matched', 'no verb', 'left out', 'twice', 'nowhere', 'unplaced')] == [1, 1, 1, 1, 1, 1]
    assert (c['missed'], c['object said'], c['object right'], c['subject right']) == (2, 1, 0, 0)          # of two on one verb the first counts


def test_a_subject_that_the_treebank_lacks_is_counted_and_not_judged():
    words = {1: (0, 'Leaving', 'VERB', 'advcl'), 2: (8, 'he', 'PRON', 'nsubj'), 3: (11, 'slept', 'VERB', 'root')}
    c, _ = T.score(words, [(3, 'nsubj', 2)], [(0, 8, None), (11, 8, None)])
    assert (c['subject, none there'], c['subject said'], c['subject right']) == (1, 1, 1)


def test_sentences_whose_words_are_not_in_the_text_are_named(tmp_path):
    p = tmp_path / 'x.conllu'
    p.write_text(BLOCK.replace('by Lee', 'by Leo') + '\n')
    dropped = []
    assert list(T.load(p, None, dropped)) == [] and dropped == ['x_bio_1']
