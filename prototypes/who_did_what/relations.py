# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The relations: actions that countries do to countries, or companies and organizations to each other, so that the
reverse of a search also makes sense ("countries that occupied France", "countries that France occupied").

name -> (all forms of the action, kind of both sides, past form, word before the receiver, spaCy-free role lists)
A search about X as the receiver has X in RECEIVES and the open side in DOES, and the other way round.
PRACTICE holds actions that were studied before, in the first test or in ../other_wordings/direction.py. TEST shares none.
"""
COUNTRY, COMPANY, GROUP = 'countries', 'companies', 'organizations'
DIRECT = (['acted'], ['doer'])                         # X did it to Y
TOWARD = (['to', 'place', 'acted'], ['doer', 'from'])  # X gave something to Y


def direct(forms, kind, past):
    return forms, kind, past, '', DIRECT


def toward(forms, kind, past, before='to '):
    return forms, kind, past, before, TOWARD


PRACTICE = {
    'invade': direct(r'inva(d\w+|sions?)\b', COUNTRY, 'invaded'), 'attack': direct(r'attack\w*', COUNTRY, 'attacked'),
    'annex': direct(r'annex\w*', COUNTRY, 'annexed'), 'conquer': direct(r'conque\w+', COUNTRY, 'conquered'),
    'defeat': direct(r'defeat\w*', COUNTRY, 'defeated'), 'criticize': direct(r'critici\w+', COUNTRY, 'criticized'),
    'export': toward(r'export\w*', COUNTRY, 'exported goods'),
    'acquire': direct(r'acqui(r\w+|sitions?)\b', COMPANY, 'acquired'), 'buy': direct(r'b(uy|uys|uying|ought|uyouts?)\b', COMPANY, 'bought'),
    'sue': direct(r'su(e|es|ed|ing)\b|lawsuits?\b', COMPANY, 'sued'), 'replace': direct(r'replac\w+', COMPANY, 'replaced'),
    'sell': toward(r'(sell(s|ing|ers?)?|sold|sales?)\b', COMPANY, 'sold products')}
TEST = {
    'occupy': direct(r'occup(y|ies|ied|ying|iers?|ations?)\b', COUNTRY, 'occupied'), 'colonize': direct(r'coloni[sz]\w*', COUNTRY, 'colonized'),
    'liberate': direct(r'liberat\w+', COUNTRY, 'liberated'), 'bomb': direct(r'bomb(s|ed|ing|ings|ers?|ard\w*)?\b', COUNTRY, 'bombed'),
    'recognize': direct(r'recogni\w+', COUNTRY, 'recognized'), 'sanction': direct(r'sanction\w*', COUNTRY, 'imposed sanctions on'),
    'rule': direct(r'rul(e|es|ed|ing|ers?)\b', COUNTRY, 'ruled'), 'threaten': direct(r'threat\w*', COUNTRY, 'threatened'),
    'support': direct(r'support\w*', COUNTRY, 'supported'), 'accuse': direct(r'accus\w+', COUNTRY, 'accused'),
    'defend': direct(r'defen(d\w*|[cs]es?)\b', COUNTRY, 'defended'), 'influence': direct(r'influen(c\w+|tial)\b', COUNTRY, 'influenced'),
    'arm': direct(r'arm(s|ed|ing)\b', COUNTRY, 'armed'), 'condemn': direct(r'condemn\w*', COUNTRY, 'condemned'),
    'protect': direct(r'protect\w*', COUNTRY, 'protected'), 'warn': direct(r'warn\w*', COUNTRY, 'warned'),
    'blockade': direct(r'blockad\w+', COUNTRY, 'blockaded'), 'ban': direct(r'bans?\b|bann(ed|ing)\b', COUNTRY, 'banned products from'),
    'lend': toward(r'(lend\w*|lent|loan\w*)\b', COUNTRY, 'lent money'), 'aid': toward(r'(aid(s|ed|ing)?|assist\w*)\b', COUNTRY, 'gave aid'),
    'extradite': toward(r'extradit\w+', COUNTRY, 'extradited people'), 'donate': toward(r'(donat\w+|donors?)\b', COUNTRY, 'donated money or goods'),
    'send troops': toward(r'(troops?|soldiers?|forces)\b', COUNTRY, 'sent troops'), 'surrender': toward(r'surrender\w*', COUNTRY, 'surrendered'),
    'invest': toward(r'invest(s|ed|ing|ments?|ors?)?\b', COUNTRY, 'invested', 'in '),
    'own': direct(r'own(s|ed|ing|ers?|ership)\b', COMPANY, 'owned'), 'absorb': direct(r'absor(b\w*|ption)\b', COMPANY, 'absorbed'),
    'take over': direct(r't(ake|akes|aking|aken|ook)[ -]over|takeovers?\b', COMPANY, 'took over'),
    'supply': direct(r'suppl(y|ies|ied|ying|iers?)\b', COMPANY, 'supplied'), 'license': toward(r'licen[cs]\w+', COMPANY, 'licensed technology'),
    'finance': direct(r'financ(e|es|ed|ing|iers?)\b', COMPANY, 'financed'), 'fund': direct(r'fund(s|ed|ing|ers?)?\b', GROUP, 'funded'),
    'sponsor': direct(r'sponsor\w*', GROUP, 'sponsored'), 'found': direct(r'found(ed|ing|ers?)\b', GROUP, 'founded'),
    'fine': direct(r'fin(e|ed|ing)\b', COMPANY, 'fined'), 'investigate': direct(r'investigat\w+', GROUP, 'investigated'),
    'certify': direct(r'certif\w+|accredit\w*', GROUP, 'certified or accredited'), 'represent': direct(r'represent\w*', GROUP, 'represented'),
    'advise': direct(r'advis\w+', GROUP, 'advised'), 'train': direct(r'train(s|ed|ing|ers?)?\b', GROUP, 'trained'),
    'commission': direct(r'commission(s|ed|ing)?\b', GROUP, 'commissioned'), 'oversee': direct(r'overs(ee\w*|aw|ight)\b|supervis\w+', GROUP, 'oversaw')}
# Without names that often mean something else: Chad, Georgia, Guinea, Jordan, Niger.
COUNTRIES = """Afghanistan|Albania|Algeria|Angola|Argentina|Armenia|Australia|Austria|Azerbaijan|Bahrain|Bangladesh|Belarus|Belgium|Bolivia|Bosnia|
Botswana|Brazil|Bulgaria|Burundi|Cambodia|Cameroon|Canada|Chile|China|Colombia|Costa Rica|Croatia|Cuba|Cyprus|Denmark|Ecuador|Egypt|El Salvador|
Eritrea|Estonia|Ethiopia|Fiji|Finland|France|Germany|Ghana|Greece|Guatemala|Haiti|Honduras|Hungary|Iceland|India|Indonesia|Iran|Iraq|
Ireland|Israel|Italy|Jamaica|Japan|Kazakhstan|Kenya|Kosovo|Kuwait|Kyrgyzstan|Laos|Latvia|Lebanon|Liberia|Libya|Lithuania|Luxembourg|Madagascar|
Malawi|Malaysia|Mali|Malta|Mauritius|Mexico|Moldova|Mongolia|Montenegro|Morocco|Mozambique|Myanmar|Namibia|Nepal|Netherlands|New Zealand|Nicaragua|
Nigeria|North Korea|North Macedonia|Norway|Oman|Pakistan|Palestine|Panama|Paraguay|Peru|Philippines|Poland|Portugal|Qatar|Romania|Russia|Rwanda|
Saudi Arabia|Senegal|Serbia|Sierra Leone|Singapore|Slovakia|Slovenia|Somalia|South Africa|South Korea|South Sudan|Spain|Sri Lanka|Sudan|Sweden|
Switzerland|Syria|Taiwan|Tajikistan|Tanzania|Thailand|Tunisia|Turkey|Turkmenistan|Uganda|Ukraine|United Arab Emirates|United Kingdom|United States|
Uruguay|Uzbekistan|Venezuela|Vietnam|Yemen|Zambia|Zimbabwe""".replace('\n', '').split('|')


def statements(name, x):
    """What X did, and what was done to X."""
    _, kind, past, before, _ = {**PRACTICE, **TEST}[name]
    some = f'at least one of the {kind}'

    def say(s):
        return s[0].upper() + s[1:] + '.'
    return {'by': say(f'{x} {past} {before}{some}'), 'to': say(f'{some} {past} {before}{x}')}


# Read off the names alone: names of one company or body, no sentence was looked at.
COMPANIES = """AOL|AT&T|Accor|Adobe|Airbus|Allianz|Apple|BAE Systems|BHP|BMW|BNP Paribas|Bain Capital|Barclays|Blackstone|Boeing|Bosch|Burger King|CBS|
Carrefour|Chevron|Chrysler|Cisco|Citigroup|Coca-Cola|Comcast|Daimler|Danone|Dell|Deutsche Bahn|Deutsche Bank|Disney|ESPN|Electronic Arts|Epic Games|
ExxonMobil|Facebook|Fiat|General Electric|General Mills|General Motors|Goldman Sachs|Google|HSBC|Hasbro|Hewlett-Packard|Honda|Huawei|IBM|IKEA|Intel|
JPMorgan Chase|KKR|LVMH|Lenovo|Lufthansa|Merrill Lynch|Microsoft|Morgan Stanley|Motorola|NBCUniversal|Nestlé|Netflix|Nike|Nintendo|Nissan|Nokia|
Novartis|Nvidia|Oracle|Panasonic|PayPal|PepsiCo|Philips|Porsche|Qantas|Qualcomm|Renault|Rio Tinto|Rogers Communications|Rolls-Royce|Samsung|Sanofi|
Siemens|SoftBank|Sony|SpaceX|Spotify|Starbucks|Telefónica|Telstra|Temasek Holdings|Tencent|Tesco|Tesla|Time Warner|Toyota|UBS|Ubisoft|Unilever|
Viacom|Vivendi|Vodafone|Volkswagen|Volvo|Walmart|Warner Bros|Yahoo|YouTube""".replace('\n', '').split('|')
GROUPS = """ACLU|African Union|Amnesty International|DARPA|European Commission|European Investment Bank|European Parliament|European Union|FBI|FDA|FIFA|
Greenpeace|Harvard University|IMF|NAACP|NASA|NATO|National Science Foundation|OECD|Red Cross|UNESCO|UNICEF|UNHCR|United Nations|World Bank|
World Health Organization|Yale University|Stanford University|Columbia University|New York University|Ford Foundation|
Rockefeller Foundation""".replace('\n', '').split('|')
NAMES = {COUNTRY: set(COUNTRIES), COMPANY: set(COMPANIES), GROUP: {*COMPANIES, *GROUPS}}
