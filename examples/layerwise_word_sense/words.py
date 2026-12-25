# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The word lists of the shared dictionary, fixed before any state is computed.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md B1 and B3.

``OTHER_WORDS`` get one plain entry each, so that naming the word is a real
test. They are everyday words written by hand, mostly adjectives (the
inventory's own class), and were not chosen by looking at any vector. The
tokenizer rule alone removes the ones that are not a single WordPiece.

``CONCEPT_CANDIDATES`` are words that can carry a concept in natural English
besides another meaning. They are candidates for widening the spread of alpha
(the angle between a word and its concept's anchor), nothing more: whether a
usage is natural is for the blind reviewers, and none is in the dictionary yet.
"""

OTHER_WORDS = tuple("""
able active actual ancient angry annual anxious apparent armed asleep available average aware
bare basic beautiful best big bitter blank blind blue bold boring brave brief bright broad broken brown busy
calm capable careful cheap chief civil clean clear clever close cloudy common complete complex constant
correct crazy critical crowded cruel curious current daily damp dangerous dark dead deaf dear deep
different difficult dirty distant double dry due dull eager early eastern easy economic elderly
electric elegant empty endless enormous entire equal essential evil exact excellent exciting expensive
extra faint fair faithful false familiar famous fancy fast fat federal female fierce final fine firm flat foolish
foreign formal former fortunate free frequent fresh friendly frozen full funny
general generous gentle glad global golden good gradual grand grateful gray great guilty happy hard
harsh healthy heavy helpful hidden high historic hollow holy honest hot huge human humble hungry
identical illegal important impossible independent initial inner innocent intense internal invisible
jealous joint junior just keen key kind known large last late lazy leading legal liquid little living local
lonely long loose lost loud lovely low loyal lucky mad main major male married massive mature medical mental
mere mild military minor missing mobile modern modest moral muddy musical mutual mysterious naked narrow
nasty national native natural near neat necessary nervous neutral new nice noble noisy normal northern
numerous obvious odd official old open opposite ordinary original outer painful pale parallel patient
peaceful perfect permanent personal physical plain pleasant polite political poor popular positive
possible powerful practical precious precise pregnant present pretty previous primary private probable
proper proud public pure quick quiet rapid rare raw ready real recent red regional regular relevant
religious remote rich right rigid royal rude rural sacred sad safe salty scared scientific secret secure senior
sensitive separate serious severe shallow sharp short shy sick significant silent silly silver similar simple single
sleepy slight slow small smart smooth social soft solid sore sorry southern special specific steady steep
sticky stiff strange strict strong stupid subtle sudden suitable sunny super sure surprised suspicious
tall tame technical terrible thick thin tight tiny tired tough traditional tragic tropical true typical
ugly unable uncertain unique universal unknown unusual upper upset urban urgent useful usual vague
valid vast violent visible vital vivid warm weak wealthy weird western wet white whole wide wild willing
wise wonderful wooden worried worse worth wrong yellow young
river table music window doctor garden summer market engine letter
run walk speak carry build sleep write teach drive
""".split())

CONCEPT_CANDIDATES = {
    "praise": ("sick", "cool", "wicked", "sweet", "ace", "bad", "brilliant", "crazy", "dope", "epic", "fine",
               "fire", "fresh", "golden", "hot", "insane", "killer", "lit", "mad", "mean", "nasty", "neat",
               "rad", "savage", "sharp", "smart", "solid", "stellar", "super", "tight", "unreal"),
    "cold_temp": ("cool", "chilly", "icy", "arctic", "biting", "bitter", "brisk", "crisp", "freezing", "fresh",
                  "frigid", "frozen", "harsh", "polar", "raw", "sharp", "wintry"),
    "illness": ("sick", "rough", "green", "awful", "bad", "delicate", "down", "faint", "funny", "low", "off",
                "poorly", "run", "shaky", "terrible", "weak"),
}
