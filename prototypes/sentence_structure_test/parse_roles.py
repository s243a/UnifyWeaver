"""Fill the role slots from a spaCy parse, on the CPU. Leaves a slot empty rather than guess."""
TO, FROM, PLACE = {'to', 'for', 'into'}, {'from'}, {'in', 'at', 'within', 'across', 'throughout'}
PLANNED = {'will', 'would', 'could', 'may', 'might', 'should', 'shall'}
PLANNING = {'plan', 'intend', 'hope', 'aim', 'propose', 'expect', 'agree', 'want', 'seek', 'try'}
PRONOUNS = {'it', 'they', 'he', 'she', 'them', 'who', 'which', 'that', 'we', 'this', 'these',
            'those', 'him', 'her', 'us', 'i', 'you'}


def phrase(token, whole=True):
    """The words of a noun phrase, without the clauses that hang off it.

    whole=False also drops its to, from, in and by phrases, which get slots of their own.
    """
    skip = set()
    for child in token.children:
        if not whole and child.dep_ == 'prep' and child.lower_ in TO | FROM | PLACE | {'by'}:
            skip |= {t.i for t in child.subtree}
        if child.dep_ in ('relcl', 'acl', 'appos', 'conj', 'cc', 'punct', 'advcl'):
            if child.dep_ in ('conj', 'appos'):
                continue
            skip |= {t.i for t in child.subtree}
    words = ' '.join(t.text for t in token.subtree if t.i not in skip)
    return '?' if words.lower() in PRONOUNS else words


def resolve(token):
    """Step from a relative pronoun to the noun it stands for."""
    if token.lower_ in ('which', 'that', 'who', 'whom'):
        clause = next((a for a in token.ancestors if a.dep_ == 'relcl'), None)
        if clause is not None:
            return clause.head
    return token


def subject(verb):
    """The nearest subject, following shared subjects across 'and' and 'to' chains."""
    seen = verb
    for _ in range(6):
        for child in seen.children:
            if child.dep_ in ('nsubj', 'nsubjpass', 'csubj'):
                return resolve(child), child.dep_ == 'nsubjpass'
        if seen.dep_ in ('acl', 'relcl') and seen.head.pos_ in ('NOUN', 'PROPN', 'PRON'):
            return seen.head, seen.tag_ == 'VBN'
        if seen.dep_ in ('conj', 'xcomp', 'advcl', 'pcomp', 'ccomp', 'prep'):
            seen = seen.head
        else:
            return None, False
    return None, False


def roles_at(token):
    role = dict.fromkeys(('doer', 'acted', 'to', 'from', 'place'), '')
    role['status'] = 'fact'
    if token.pos_ not in ('VERB', 'AUX', 'NOUN'):
        role['status'] = 'unclear'
        return role

    def put(slot, noun, whole=True):
        if not role[slot]:
            role[slot] = phrase(noun, whole)

    def prepositions(head):
        for prep in head.children:
            if prep.dep_ not in ('prep', 'dative', 'agent'):
                continue
            for noun in prep.children:
                if noun.dep_ != 'pobj':
                    continue
                low = prep.lower_
                if low == 'by' and (prep.dep_ == 'agent' or token.pos_ == 'NOUN'):
                    put('doer', noun)
                elif low in TO:
                    put('to', noun)
                elif low in FROM:
                    put('from', noun)
                elif low in PLACE:
                    put('place', noun)
                elif low == 'of' and head is token:
                    put('acted', noun, whole=False)

    if token.pos_ == 'NOUN':
        if token.lower_.rstrip('s').endswith(('er', 'or')) and token.dep_ == 'attr':
            # 'Bosch is a supplier of parts': the subject is the one who supplies.
            who, _ = subject(token.head)
            if who is not None:
                put('doer', who)
        for child in token.children:
            if child.dep_ == 'poss':
                put('doer', child)
            elif child.dep_ == 'compound':
                put('acted', child)
        prepositions(token)
        return role

    who, passive = subject(token)
    if who is not None:
        put('acted' if passive or token.tag_ == 'VBN' and token.dep_ == 'acl' else 'doer', who)
    for child in token.children:
        if child.dep_ == 'dobj':
            put('acted', resolve(child), whole=False)
            prepositions(child)
        elif child.dep_ == 'dative' and child.pos_ != 'ADP':
            put('to', child)
        elif child.dep_ == 'neg':
            role['status'] = 'negated'
        elif child.dep_ == 'aux' and child.lower_ in PLANNED:
            role['status'] = 'planned'
    prepositions(token)
    if token.dep_ == 'xcomp' and token.head.lemma_ in PLANNING:
        role['status'] = 'planned'
    return role


def parse(nlp, text, spots):
    """One set of roles for each (start, end, ...) action occurrence."""
    doc = nlp(text)
    out = []
    for start, end, *_ in spots:
        span = doc.char_span(start, end, alignment_mode='expand')
        out.append(roles_at(span.root))
    return out
