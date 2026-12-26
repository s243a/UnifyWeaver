# SPDX-License-Identifier: MIT OR Apache-2.0
"""Sentences here are not in the scored set, and neither are their verbs."""
import spacy

import arms

NLP = spacy.load('en_core_web_sm')


def both(a, b):
    x, y = arms.read(NLP(a)), arms.read(NLP(b))
    return arms.by_words(x, y), arms.with_roles(x, y, x[2], y[2])


def test_words_and_roles():
    push = 'The boy pushed the girl.'
    assert both(push, 'The girl was pushed by the boy.') == ('yes', 'yes')
    assert both(push, 'The girl pushed the boy.') == ('yes', 'open')
    assert both(push, 'The boy was pushed by the girl.') == ('yes', 'open')
    assert both(push, 'The boy did not push the girl.') == ('no', 'no')
    assert both(push, 'The girl did not push the boy.') == ('no', 'open')
    assert both(push, 'The girl was pushed.') == ('yes', 'yes')
    assert both('The girl was pushed.', push) == ('open', 'open')
    assert both('The girl was not pushed.', 'The boy did not push the girl.') == ('yes', 'yes')
    assert both('The boy did not push the girl.', 'The girl was not pushed.') == ('open', 'open')
    assert both(push, 'The boy kissed the girl.') == ('open', 'open')


def test_one_agreeing_use_is_enough():
    x = [{'verb': 'push', 'doer': 'boy', 'acted': 'girl'}]
    y = [{'verb': 'push', 'doer': 'girl', 'acted': 'boy'}]
    assert arms.roles_clash(x, y) and not arms.roles_clash(x, x + y)
    assert not arms.roles_clash(x, [{'verb': 'push', 'doer': '', 'acted': 'girl'}])


if __name__ == '__main__':
    test_words_and_roles()
    test_one_agreeing_use_is_enough()
    print('ok')
