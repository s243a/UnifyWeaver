#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New actions, none of which any earlier test has used, and none with a word of an earlier action.

    python3 kind_actions.py       # how many, and which word patterns meet an earlier one

Written before any sentence with them was looked at. name | word pattern | what was done; "to" at the end marks something that goes to the other party.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../topic_gates']
import actions  # noqa: E402

OLD = actions.everything()
NEW = {**actions.table(r"""
abduct | abduct\w*|kidnap\w* | abducted people from
avenge | aveng\w+ | avenged a loss against
batter | batter(s|ed|ing)?\b | battered
beg | beg(s|ged|ging)?\b | begged
bully | bull(y|ied|ies|ying)\b | bullied
civilize | civili[sz](e|es|ed|ing)\b | claimed to civilize
contain | contain(ed|ing|ment)\b | contained the expansion of
convert | conver(t|ts|ted|ting|sion)\b | converted people from
counterattack | counter-?attack\w*|counter-?offensives? | launched a counterattack against
cripple | crippl\w+ | crippled
decimate | decimat\w+ | decimated
deter | deter(s|red|ring|rence)?\b | deterred
disappoint | disappoint\w* | disappointed
drain | drain(s|ed|ing)?\b | drained
drive back | dr(ive|ives|iven|iving|ove) (back|out) | drove back
endanger | endanger\w*|imperil\w* | endangered
enrage | enrag\w+|anger(s|ed|ing)?\b|infuriat\w+ | angered
expand into | expan(d|ds|ded|ding|sion)\b | expanded into
favor | favou?r(s|ed|ing)?\b | favored
flee | fle(e|es|d|eing)\b | had people flee from
fool | fool(s|ed|ing)?\b|trick(s|ed|ing)?\b | tricked
greet | greet(s|ed|ing)?\b | greeted
guard | guard(ed|ing)\b | guarded
hand over | hand(s|ed|ing)?[ -]over | handed something over to
hit | hit(s|ting)?\b | hit
hold | h(eld|olding) | held to a draw
hunt | hunt(s|ed|ing)?\b | hunted people from
impress | impress(ed|es|ing)\b | impressed
incite | incit\w+|stir(s|red|ring)?\b | stirred up trouble in
inflict | inflict\w* | inflicted a defeat on
invoke | invok\w+ | invoked a treaty against
lay claim | la(y|ys|id|ying) claim | laid claim to land of
lecture | lectur(ed|ing)\b|scold\w* | lectured
march on | march(ed|es|ing)\b | marched into
mediate | mediat\w+ | mediated for
mistreat | mistreat\w*|abus(e|es|ed|ing)\b | mistreated people from
mobilize | mobili[sz]\w+ | mobilized against
negotiate for | negotiat\w+ | negotiated on behalf of
neutralize | neutrali[sz]\w+ | neutralized
overshadow | overshadow\w* | overshadowed
plead | plead(s|ed|ing)?\b|pled\b | pleaded with
pound | pound(ed|ing)\b | pounded
preempt | pre-?empt\w* | launched a preemptive attack on
profit from | profit(s|ed|ing)?\b | profited from
push back | push(es|ed|ing)?\b | pushed back
quarantine | quarantin\w+ | quarantined people from
reach | reach(ed|es|ing)\b | reached
reclaim | reclaim\w* | reclaimed territory from
reproach | reproach\w* | reproached
sail to | sail(s|ed|ing)?\b | sailed to
scatter | scatter(ed|ing)\b | scattered troops of
shake | sh(ake|akes|aken|aking|ook)\b | shook
shame | sham(e|es|ed|ing)\b | shamed
silence | silenc(e|es|ed|ing)\b | silenced
sneak into | sn(eak|eaks|eaked|eaking|uck)\b | sneaked into
squeeze | squeez\w+ | squeezed
stabilize | stabili[sz](e|es|ed|ing|ation)\b | stabilized
storm | storm(ed|ing)\b | stormed
strengthen | strengthen\w* | strengthened
succumb | succumb\w* | succumbed to
suppress | suppress\w* | suppressed an uprising in
suspect | suspect(s|ed|ing)\b | suspected
sympathize | sympath\w+ | sympathized with
thwart | thwart\w*|foil(ed|ing)\b | thwarted
topple | toppl\w+ | toppled the government of
traffic | traffick\w* | trafficked people or goods to
treat | treat(s|ed|ing|ment)?\b | treated people from
unnerve | rattl(ed|ing)\b|unnerv\w+|worr(y|ied|ies|ying)\b | worried
vanquish | vanquish\w* | vanquished
vilify | vilif\w+|demoni[sz]\w+ | demonized
wipe out | wip(e|es|ed|ing) out|annihilat\w+ | annihilated an army of
wreck | wreck(ed|ing)\b|ruin(ed|ing)\b | wrecked
""", actions.COUNTRY), **actions.table(r"""
animate for | animat(e|es|ed|ing|ion)\b | animated something for
apply for | patent(s|ed|ing)?\b | patented something used by
benefit | benefit(s|ed|ing|ted)?\b | benefited
cater to | cater(s|ed|ing)?\b | catered to
complement | complement(s|ed|ing)?\b | complemented products of
connect to | connect(s|ed|ing)?\b | connected its service to
consolidate | consolidat\w+ | consolidated
construct for | construct(s|ed|ing)?\b | constructed something for
cover | cover(ed|ing)\b | covered costs of
devalue | devalu\w+ | devalued
digitize | digiti[sz]\w+ | digitized works of
dub for | dub(bed|bing)\b | dubbed something for
edit for | edit(ed|ing)\b | edited something for
engineer for | engineer(ed|ing)\b | engineered something for
evict | evict\w* | evicted
exit from | exit(s|ed|ing)?\b | sold its stake in
extend | exten(d|ds|ded|ding|sions?)\b | extended a contract with
fit | fit(s|ted|ting)?\b | fitted parts of
fulfill | fulfil\w* | fulfilled orders for
handle | handl(e|es|ed|ing)\b | handled distribution for
illustrate for | illustrat(e|es|ed|ing|ions?)\b | illustrated something for
kill off | kill(s|ed|ing)? (off )?the | discontinued a brand of
localize | locali[sz]\w+ | localized products of
mentor | mentor\w*|incubat(e|es|ed|or|ing)\b | mentored
mount | mount(s|ed|ing)?\b | mounted parts of
open for | open(s|ed|ing)?\b | opened something to
outspend | outspen\w+ | outspent
overcharge | overcharg\w+ | overcharged
pass to | pass(ed|es|ing)\b | passed something on to
phase out | phas(e|es|ed|ing) out | phased out products of
photograph for | photograph(ed|ing)\b|film(ed|ing)\b | filmed something for
pick | pick(s|ed|ing)?\b | picked
prefer | prefer(s|red|ring)?\b | preferred
prototype for | prototyp\w+ | built a prototype for
record for | record(ed|ing)\b | recorded something for
refinance | refinanc\w+ | refinanced
refurbish | refurbish\w*|refit(s|ted|ting)?\b | refurbished products of
renew | renew(s|ed|ing|al)?\b | renewed a deal with
restore | restor(e|es|ed|ing|ation)\b | restored products of
revive | reviv(e|es|ed|ing|al)\b|resurrect\w* | revived
revolutionize | revolutioni[sz]\w+|transform(s|ed|ing)?\b | transformed
run | r(uns|unning|an)\b | ran services of
scrap | scrap(s|ped|ping)?\b | scrapped products of
share with | shar(ed|ing)\b | shared something with
simulate | simulat\w+ | simulated products of
solicit | solicit\w* | solicited
source from | sourc(ed|ing)\b | sourced parts from
squash | squash(ed|ing)\b|crowd(ed|ing)? out | crowded out
style for | styl(ed|ing)\b | styled something for
syndicate | syndicat\w+ | syndicated content of
tailor for | tailor(ed|ing)\b | tailored something for
translate for | translat\w+ | translated something for
tune for | tun(ed|ing)\b|optimi[sz]\w+ | tuned something for
undervalue | undervalu\w+ | undervalued
unlock | unlock\w* | unlocked devices of
voice for | voic(ed|ing)\b | gave a voice-over for
wrong | wrong(ed|ing)\b|misus\w+ | misused property of
""", actions.COMPANY), **actions.table(r"""
adjudicate | adjudicat\w+|arbitrat\w+ | ruled on a dispute of
archive | archiv(e|es|ed|ing)\b | archived records of
bolster | bolster\w*|boost\w* | boosted
celebrate | celebrat\w+ | celebrated
chronicle | chronicl\w+ | chronicled
collect for | fundrais\w+|rais(e|es|ed|ing) (money|funds) | raised money for
compile for | compil(e|es|ed|ing)\b | compiled something for
conceal | conceal\w*|withh(old|olds|eld|olding)\b | withheld something from
confront | confront\w* | confronted
counsel | counsel(s|ed|ing|led|ling)\b | counseled
decorate | decorat(ed|ing)\b | decorated
defer to | defer(s|red|ring)\b | deferred to
deprive | depriv\w+|strip(s|ped|ping)?\b | stripped of a right or funds
desert | desert(ed|ing)\b|defect(ed|ing|ions?)\b | defected from
designate | designat\w+ | designated
discipline | disciplin(e|ed|ing|ary)\b | disciplined
disclose | disclos\w+ | disclosed something to
disobey | disobe\w+|def(y|ied|ies|ying|iance)\b | defied
disqualify | disqualif\w+ | disqualified
disrespect | belittl\w+|disrespect\w* | belittled
document | document(ed|ing|s)\b | documented work of
embarrass | embarrass\w* | embarrassed
embrace | embrac(e|es|ed|ing)\b | embraced
empower | empower\w* | empowered
endow | endow\w* | endowed
engage | engag(e|es|ed|ing)\b | engaged
enforce | enforc\w+ | enforced a rule against
facilitate | facilitat\w+ | facilitated work of
follow | follow(s|ed|ing)\b | followed
form | form(s|ed|ing)\b | formed
grade | grad(e|es|ed|ing)\b | graded
implicate | implicat\w+ | implicated
impose on | impos(e|es|ed|ing|ition)\b | imposed something on
motivate | motivat\w+ | motivated
obstruct | obstruct\w*|hinder\w*|hamper\w* | hindered
organize for | organi[sz](e|es|ed|ing)\b | organized something for
outrank | outrank\w* | outranked
override | overr(ide|ides|iding|idden|ode)\b | overrode decisions of
picket | picket\w* | picketed
precede | preced(e|es|ed|ing)\b|predecessors?\b | preceded
prevent | prevent(s|ed|ing)?\b | prevented an act of
privatize | privati[sz]\w+ | privatized
profile | profil(ed|ing)\b | profiled
ratify | ratif\w+ | ratified a decision of
rebut | rebut\w*|refut\w+ | refuted claims of
repudiate | repudiat\w+|disown\w* | repudiated
resign from | resign\w* | resigned from
revoke | revo(ke|kes|ked|king|cation)\b|rescind\w* | revoked a permit of
secure | secur(ed|ing)\b | secured something for
shape | shap(e|es|ed|ing)\b | shaped
sit on | sit(s|ting)? on the board | had a seat on the board of
substitute | supplant\w*|supersed\w+|succession\b | superseded
tackle | tackl\w+ | tackled
trace | trac(ed|ing)\b | traced
trouble | troubl(ed|ing)\b | troubled
tutor | tutor(s|ed|ing)?\b | tutored
uncover | uncover\w*|reveal\w* | uncovered acts of
underpin | underpin\w* | underpinned
upbraid | berat\w+|chid(e|ed|ing)\b|lambast\w* | lambasted
uphold | uph(old|olds|eld|olding)\b | upheld a decision of
validate | validat\w+|verif(y|ies|ied|ying|ication)\b | verified work of
vet | vett(ed|ing)\b|screen(ed|ing)\b | screened
volunteer | volunteer(s|ed|ing)\b | volunteered for
""", actions.GROUP)}


def meets(texts):
    """{new action: words of these texts that an earlier action has too}"""
    words, out = {w for t in texts for w in re.findall(r"\w+", t.lower())}, {}
    old = [re.compile(rf'(?:{v[0]})', re.I) for v in OLD.values()]
    used = {w for w in words if any(r.match(w) for r in old)}
    for k, v in NEW.items():
        mine = re.compile(rf'(?:{v[0]})', re.I)
        if both := sorted(w for w in used if mine.match(w)):
            out[k] = both
    return out


if __name__ == '__main__':
    print(len(NEW), 'new;', {k: sum(v[1] == k for v in NEW.values()) for k in ('countries', 'companies', 'organizations')}, 'names met:', sorted(set(NEW) & set(OLD)))
    if len(sys.argv) > 1:
        print(meets([r['text'] for f in sys.argv[1:] for r in actions.read(f)]))
