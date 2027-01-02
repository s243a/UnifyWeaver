#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The actions: those that were judged before for practice, and others that never were for the test. Import this first of all."""
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('more_seek', f'{HERE}/../more_frames/seek.py')
last = importlib.util.module_from_spec(spec)
spec.loader.exec_module(last)
import relations  # noqa: E402
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

digest, DEFINED = last.digest, last.actions()
# Written before any sentence with them was looked at.
NEW = {
    'ambush': direct(r'ambush\w*', COUNTRY, 'ambushed'), 'garrison': direct(r'garrison\w*', COUNTRY, 'garrisoned'), 'enslave': direct(r'enslav\w+', COUNTRY, 'enslaved people from'),
    'torture': direct(r'tortur\w+', COUNTRY, 'tortured people from'), 'interrogate': direct(r'interrogat\w+', COUNTRY, 'interrogated people from'),
    'outflank': direct(r'outflank\w*|outmaneuver\w*', COUNTRY, 'outflanked'), 'demilitarize': direct(r'demilitari\w+|disarmament', COUNTRY, 'demilitarized'),
    'overpower': direct(r'overpower\w*|overwhelm\w*', COUNTRY, 'overpowered'), 'rout': direct(r'rout(s|ed|ing)?\b|trounc\w+', COUNTRY, 'routed'),
    'hammer': direct(r'hammer(s|ed|ing)?\b|demolish\w*', COUNTRY, 'heavily beat'), 'edge': direct(r'edg(ed|ing)\b', COUNTRY, 'narrowly beat'),
    'overcome': direct(r'overc[ao]m\w+', COUNTRY, 'overcame'), 'relegate': direct(r'relegat\w+', COUNTRY, 'relegated'), 'outplay': direct(r'outplay\w*|outclass\w*', COUNTRY, 'outplayed'),
    'whitewash': direct(r'whitewash\w*|swept\b|sweep(s|ing)?\b', COUNTRY, 'won every match against'),
    'snub': direct(r'snub\w*|shun(s|ned|ning)?\b', COUNTRY, 'snubbed'), 'rebuke': direct(r'rebuk\w+|reprimand\w*', COUNTRY, 'rebuked'), 'appease': direct(r'appeas\w+|placat\w+', COUNTRY, 'appeased'),
    'summon': direct(r'summon\w*', COUNTRY, 'summoned the ambassador of'), 'woo': direct(r'woo(s|ed|ing)?\b|court(ed|ing)\b', COUNTRY, 'courted'),
    'distrust': direct(r'(dis|mis)trust\w*', COUNTRY, 'distrusted'), 'acknowledge': direct(r'acknowledg\w+', COUNTRY, 'acknowledged'), 'exile': direct(r'exil(e|es|ed|ing)\b', COUNTRY, 'exiled people from'),
    'deny entry': direct(r'den(y|ies|ied|ying|ials?)\b', COUNTRY, 'denied visas to people from'), 'forgive': direct(r'forg(ive|ives|iven|iving|ave)\b|cancel\w* .{0,20}debts?', COUNTRY, 'forgave debts of'),
    'repay': direct(r'repa(y|ys|id|ying|yments?)\b', COUNTRY, 'repaid'), 'bequeath': toward(r'bequea\w+|gift(s|ed|ing)?\b', COUNTRY, 'gave a gift'),
    'irrigate': toward(r'pip(ed|ing|elines?)\b', COUNTRY, 'piped oil, gas or water'), 'vaccinate': toward(r'vaccin\w+|medicines?\b', COUNTRY, 'sent vaccines or medicine'),
    'emulate': direct(r'emulat\w+|clon(e|ed|es|ing)\b', COMPANY, 'emulated products of'), 'counterfeit': direct(r'counterfeit\w*|pirat(ed|ing)\b', COMPANY, 'counterfeited products of'),
    'underwrite': direct(r'underw(rit\w+|rote)', COMPANY, 'underwrote shares of'), 'franchise': direct(r'franchis\w+', COMPANY, 'franchised'), 'overhaul': direct(r'overhaul\w*|redesign\w*', COMPANY, 'redesigned products of'),
    'pitch to': toward(r'pitch(ed|es|ing)\b', COMPANY, 'pitched something'), 'port to': toward(r'port(ed|ing|s)?\b', COMPANY, 'ported software'), 'preinstall': direct(r'pre-?install\w*|pre-?load\w*', COMPANY, 'preinstalled software of'),
    'tap': direct(r'tapp(ed|ing)\b|enlist\w*', COMPANY, 'enlisted'), 'outsell': direct(r'outs(ell|ells|old|elling)\b', COMPANY, 'outsold'), 'oust from': direct(r'dethron\w+|unseat\w*', COMPANY, 'dethroned'),
    'carry': direct(r'carr(y|ies|ied|ying)\b', COMPANY, 'carried products of'), 'showcase': direct(r'showcas\w+|unveil\w*', COMPANY, 'presented products of'), 'lock out': direct(r'lock(ed|ing|s)?\b', COMPANY, 'locked out'),
    'accredit': direct(r'accredit\w*', GROUP, 'accredited'), 'blacklist': direct(r'blacklist\w*', GROUP, 'blacklisted'), 'expose': direct(r'expos(e|es|ed|ing)\b', GROUP, 'exposed wrongdoing by'),
    'commend': direct(r'commend\w*|salut(e|es|ed|ing)\b', GROUP, 'commended'), 'censure': direct(r'censur\w+|admonish\w*', GROUP, 'censured'), 'exonerate': direct(r'exonerat\w+|acquit\w*|absolv\w+', GROUP, 'cleared'),
    'probe': direct(r'prob(e|es|ed|ing)\b', GROUP, 'probed'), 'relocate': direct(r'relocat\w+', GROUP, 'relocated'), 'quote': direct(r'quot(e|es|ed|ing)\b', GROUP, 'quoted'),
    'caution': direct(r'caution(s|ed|ing)?\b', GROUP, 'cautioned'), 'entrust': direct(r'entrust\w*|task(ed|ing)\b', GROUP, 'entrusted a task to'), 'penalize': direct(r'penali\w+', GROUP, 'penalized'),
    'harass': direct(r'harass\w*', GROUP, 'harassed'), 'outlaw': direct(r'outlaw\w*|prohibit\w*', GROUP, 'prohibited'), 'overrule': direct(r'annul\w*|nullif\w+', GROUP, 'annulled decisions of'),
    'advocate for': direct(r'advocat\w+', GROUP, 'advocated for'), 'award to': toward(r'scholarships?\b|fellowships?\b', GROUP, 'gave scholarships')}


def table(lines, kind):
    """name | word pattern | what was done, one to a line; "to" at the end marks something that goes to the other party."""
    out = {}
    for line in lines.strip().splitlines():
        name, forms, past = (x.strip() for x in line.split(' | '))
        out[name] = toward(forms, kind, past[:-3]) if past.endswith(' to') else direct(forms, kind, past)
    return out


# Added after the practice sentences showed that 116 actions would tell too little, also before any sentence with them was looked at. A name with a slash is a word
# that was practised with parties of another kind.
MORE = {**table(r"""
advance into | advanc(e|es|ed|ing)\b | advanced into
assassinate | assassinat\w+ | assassinated people from
break off | sever(s|ed|ing)\b|br(eak|eaks|oke|oken|eaking) off | broke off relations with
confiscate | confiscat\w+|expropriat\w+ | confiscated property of
conscript | conscript\w*|recruit\w* | recruited people from
consult/country | consult\w* | consulted
cross into | cross(ed|es|ing)\b | crossed the border into
declare war | declar\w+ (of )?war | declared war on
ease | eas(e|es|ed|ing)\b | eased restrictions on
freeze | fr(eeze|eezes|oze|ozen|eezing)\b | froze assets of
guarantee | guarant\w+ | gave guarantees to
halt | halt(s|ed|ing)?\b | halted
harbor | harbou?r(ed|ing)\b | harbored people from
host/country | host(s|ed|ing)?\b | hosted
install in | install\w* | installed a government in
interfere | interfer\w+|meddl\w+ | interfered in
land in | land(ed|ings?)\b | landed troops in
lift | lift(s|ed|ing)?\b | lifted sanctions on
mine | min(ed|ing)\b|landmines? | laid mines in
model on | model(l?ed|l?ing|s)?\b | modeled something on
nationalize | nationali[sz]\w+ | nationalized property of
obey | obey\w*|compl(y|ied|ies|ying|iance)\b | obeyed
outvote | outvot\w+|vot(e|ed|es|ing) against | voted against
pacify | pacif(y|ied|ies|ying|ication)\b | pacified
pardon | pardon\w* | pardoned people from
penetrate | penetrat\w+ | penetrated the territory of
persecute | persecut\w+ | persecuted people from
prevail over | prevail\w*|overc[ao]me | prevailed over
rebuff | rebuff\w*|spurn\w* | rebuffed
recapture | recaptur\w+|reta(ke|kes|ken|king)\b|retook\b|reconque\w+ | recaptured territory from
refuse | refus(e|es|ed|ing|al)\b | refused a request of
request | request\w* | made a request to
resettle | resettl\w+ | resettled people from
resupply | resuppl\w+|replenish\w* | resupplied
scare | scar(e|es|ed|ing)\b|frighten\w*|alarm(ed|ing|s)?\b | alarmed
secede | seced\w+|secession\b|br(eak|oke|oken|eaking) away | broke away from
shut out | shut\w* ?outs? | beat, without conceding,
side with | sid(e|es|ed|ing) with | sided with
starve | starv\w+ | starved
stop | stop(s|ped|ping)?\b | stopped
swear allegiance | allegiance\b|vassals?\b | was a vassal of
tell | t(ell|ells|elling|old)\b | told something to
transport | transport(s|ed|ing)?\b | transported goods or people to
trap | trap(s|ped|ping)?\b | trapped troops of
trail | trail(s|ed|ing)?\b | trailed
wage war | wag(e|es|ed|ing)\b | waged war on
withstand | withst(and|ood|ands|anding)\b | withstood
wound | wound(ed|ing|s)?\b|injur\w+ | wounded people from
yield | yield(s|ed|ing)?\b | yielded to
""", COUNTRY), **table(r"""
accuse/company | accus\w+|alleg(e|es|ed|ing)\b | accused
advise/company | advis\w+ | advised
back/company | back(s|ed|ing|ers?)\b | backed
cancel | cancel\w*|terminat\w+ | ended a deal with
challenge/company | challeng\w+ | challenged
collect from | collect(s|ed|ing)?\b | collected money from
commission/company | commission(s|ed|ing)?\b | commissioned
customize | customi[sz]\w+|modif(y|ied|ies|ying)\b | modified products of
decline | declin(e|es|ed|ing)\b|turn(s|ed|ing)? down | turned down
discontinue | discontinu\w+|drop(s|ped|ping)?\b | dropped products of
equip/company | equip(s|ped|ping)?\b | equipped products of
fabricate | fabricat\w+ | fabricated parts for
feature | featur(e|es|ed|ing)\b | featured products of
fund/company | fund(s|ed|ing)?\b | funded
furnish | furnish\w* | furnished something to
host/company | host(s|ed|ing)?\b | hosted services of
incorporate | incorporat(e|es|ed|ing)\b | incorporated products of
invest/company | invest(s|ed|ing|ments?|ors?)\b | invested in
launch for | launch\w* | launched something for
lend/company | lend(s|ing|ers?)?\b|lent\b|loan\w* | lent money to
offload | offload\w*|unload\w* | sold assets to
order from | order(s|ed|ing)?\b | ordered products from
package | packag(e|es|ed|ing)\b | packaged products of
power | power(s|ed|ing)\b | powered products of
print for | print(s|ed|ing)?\b | printed something for
program for | programm(ed|ing)\b|cod(ed|ing)\b | programmed something for
rent/company | rent(s|ed|ing|al)?\b | rented something from
rival | rival(s|l?ed|l?ing)\b | rivaled
service | servic(ed|ing)\b|maintain(s|ed|ing)?\b | serviced products of
settle with | settle(s|d|ment|ments)?\b | paid a settlement to
sponsor/company | sponsor\w* | sponsored
succeed | succeed(s|ed|ing)?\b | succeeded
support/company | support(s|ed|ing)?\b | supported products of
threaten/company | threat\w* | threatened
transport for | transport(s|ed|ing)?\b | transported goods for
warn/company | warn\w* | warned
write for | writ(e|es|ing|ten)\b|wrote\b | wrote software for
""", COMPANY), **table(r"""
accuse/group | accus\w+ | accused
back/group | back(s|ed|ing)\b | backed
bar | bar(s|red|ring)\b | barred
blame/group | blam\w+ | blamed
campaign | campaign(s|ed|ing)?\b | campaigned against
charter | charter(s|ed|ing)?\b | chartered
contradict | contradict\w*|disput(e|es|ed|ing)\b | contradicted
criticize/group | critici\w+ | criticized
defend/group | defend(s|ed|ing)?\b | defended
denounce/group | denounc\w+|condemn\w* | denounced
donate/group | donat\w+ | donated something to
fine/group | fin(e|ed|es|ing)\b | fined
guide | guid(e|es|ed|ing|ance)\b | guided
hire/group | hir(e|es|ed|ing)\b | hired
identify | identif(y|ies|ied|ying)\b | identified a problem at
laud | laud\w*|hail(s|ed|ing)?\b | lauded
monitor/group | monitor(s|ed|ing)?\b | monitored
oppose/group | oppos(e|es|ed|ing|ition)\b | opposed
pay/group | pa(y|ys|id|ying|yments?)\b | paid
permit | permit(s|ted|ting)?\b|licen[cs]ed\b | permitted something to
persuade/group | persua\w+|convinc\w+ | persuaded
pressure/group | pressur\w+ | pressured
raid/group | raid(s|ed|ing)?\b | raided
register | regist(er|ers|ered|ering|ration)\b | registered
reject/group | reject\w* | rejected
respond/group | respon(d\w*|ses?)\b | responded to
restrict/group | restrict\w* | restricted
sue/group | su(e|es|ed|ing)\b|lawsuits?\b | sued
support/group | support(s|ed|ing)?\b | supported
threaten/group | threat\w* | threatened
urge/group | urg(e|es|ed|ing)\b | urged
warn/group | warn\w* | warned
""", GROUP)}


def read(path):
    with open(path) as f:
        return json.load(f)


def write(path, rows):
    with open(path, 'w') as f:
        if isinstance(rows, dict):
            f.write('{\n' + ',\n'.join(f'{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}' for k, v in rows.items()) + '\n}\n')
        else:
            f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')


def judged_actions():
    return {p['relation'] for f in glob.glob(f'{HERE}/../*/pairs.json') + [f'{HERE}/../who_did_what/{n}.json' for n in ('test', 'practice')] for p in read(f) if 'relation' in p}


def everything():
    if len({**DEFINED, **NEW, **MORE}) != len(DEFINED) + len(NEW) + len(MORE):
        raise SystemExit('an action stands there twice')
    return {**DEFINED, **NEW, **MORE}


def of(which):
    old = judged_actions()
    return {k: v for k, v in everything().items() if (k in old) == (which == 'practice')}


def shared(texts):
    """The test actions with a word that also belongs to an action of practice, judged by the words of these texts."""
    words = {w for t in texts for w in re.findall(r'\w+', t.lower())}
    old, out = [re.compile(rf'(?:{v[0]})') for v in of('practice').values()], []
    old_words = {w for w in words if any(r.match(w) for r in old)}
    for k, v in of('test').items():
        mine = re.compile(rf'(?:{v[0]})')
        if any(mine.match(w) for w in old_words):
            out.append(k)
    return out


def anchors():
    out = {}
    for name in ('other_party', 'rule_gates', 'related_words', 'fuller_frames', 'more_frames'):
        path = f'{HERE}/../{name}/anchors.json'
        out |= read(path) if os.path.exists(path) else {}
    names = set().union(*relations.NAMES.values())
    return {x: out.get(x) or re.escape(x.lower()) for x in sorted(names)}


def kinds():
    return relations.NAMES


def judged():
    """Ids and text hashes of every sentence that was judged before, the last test's too."""
    ids = last.judged() | {k.split(' ')[1] for k in read(f'{HERE}/../more_frames/run/votes.json')['A']}
    texts = set(read(f'{HERE}/../more_frames/run/seen_texts.json'))
    texts |= {v[1][:16] for v in read(f'{HERE}/../more_frames/frozen.json')['texts'].values()}
    return ids, texts


if __name__ == '__main__':
    print({w: len(of(w)) for w in ('practice', 'test')}, 'names', len(anchors()), 'judged', [len(x) for x in judged()], file=sys.stdout)
