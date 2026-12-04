"""Search-time evidence selection; does not change stored chunks or index identity."""

import re

from legal_workspace.retrieval.chunking import normalize

STOP_WORDS = set(
    normalize(
        "что такое такой как какой какие каков какова каковы чем почему когда где "
        "сколько за это этот эти тот "
        "расскажи пожалуйста объясни укажи дай определение по о об в во на и или а с со из "
        "для при к ко ли же РФ Российской Федерации КоАП УК ГК кодекс статья пункт"
    ).split()
)
ARTICLE = re.compile(r"^\s*статья\s+(\d+(?:\.\d+)*)(?:\.|\s|$)", re.I)
ARTICLE_REFERENCE = re.compile(
    r"\b(?:статья|статье|статьи|статью|стать[её]й|ст\.)\s*(\d+(?:\.\d+)*)", re.I
)
STRUCTURE = re.compile(
    r"^(?:(?:статья|глава|раздел|часть)\s+[IVXLC\d]+(?:\.\d+)*[.\s].*|"
    r"(?:уголовный|гражданский|налоговый|трудовой|семейный)\s+кодекс.*|"
    r"кодекс\s+российской\s+федерации.*|российская\s+федерация|"
    r"содержание|оглавление|общая\s+часть|особенная\s+часть|"
    r"принят\s+.*|одобрен\s+.*|федеральный\s+закон.*)$",
    re.I,
)
# Protect short operative clauses even when PDF extraction puts them on the heading line.
OPERATIVE = re.compile(
    r"\b(?:является|представляет|означает|призна[её]тся|влеч[её]т|устанавливается|"
    r"составляет|назначается|налагается|обязан(?:а|о|ы)?|вправе|запрещ\w*|не\s+допускается|"
    r"должен|должна|должны|подлеж\w*|если|кроме|исключени\w*|не\s+может)\b",
    re.I,
)
ACTS = {
    "koap": re.compile(
        r"\bкоап\b|кодекс\s+(?:российской\s+федерации|рф)\s+об\s+административных\s+правонарушениях",
        re.I,
    ),
    "uk": re.compile(r"\bук\s*(?:рф|россии)\b|уголовн\w*\s+кодекс", re.I),
    "gk": re.compile(r"\bгк\s*(?:рф|россии)\b|гражданск\w*\s+кодекс", re.I),
}


def query_terms(query):
    return list(dict.fromkeys(t for t in normalize(query).split() if t not in STOP_WORDS))[:50]


def article_key(heading):
    match = ARTICLE.match(heading)
    return match.group(1).rstrip(".") if match else None


def structural_only(text, heading=""):
    text = text.strip()
    if not text or OPERATIVE.search(text):
        return not text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(STRUCTURE.fullmatch(line) for line in lines)


def evidence_priority(item, terms, query):
    # A complete topical match in BODY rescues a strong one-channel hit from RRF bias.
    body = set(normalize(item["text"]).split())
    requested = set(terms)
    topical = bool(requested) and requested.issubset(body)
    title_match = bool(requested) and requested.issubset(normalize(item["heading"]).split())
    reference = ARTICLE_REFERENCE.search(query)
    reference_match = bool(
        reference
        and (item.get("article") or article_key(item["heading"])) == reference.group(1).rstrip(".")
    )
    definition_query = bool(re.search(r"что\s+так(?:ое|ой)|определени", query, re.I))
    definition_body = topical and bool(
        re.search(r"\b(?:является|представляет|означает|призна[её]тся)\b", item["text"], re.I)
    )
    return (
        reference_match,
        definition_query and definition_body,
        title_match,
        topical,
        item["score"],
    )


def retrieval_query(question, history):
    # Only genuinely dependent follow-ups inherit the previous question.
    dependent = re.match(r"^\s*(?:а\b|и\s+если\b|тогда\b|а\s+если\b)", question, re.I)
    dependent = dependent or re.search(
        r"\b(?:это|этот|эта|эти|этого|этому|этом|этой|указанн\w*|тот\s+же)\b", question, re.I
    )
    if dependent and not any(pattern.search(question) for pattern in ACTS.values()):
        previous = [m["content"] for m in history if m["role"] == "user"][-1:]
        return (" ".join(previous)[:500] + " " + question).strip()[-1500:]
    return question


CHAPTER_REFERENCE = re.compile(
    r"\bглав(?:а|е|ы|у|ой)\s*(\d+)(?!\d|\.\d)|"
    r"\b(перв\w*|втор\w*|треть\w*|четв[её]рт\w*|пят\w*|шест\w*|седьм\w*|"
    r"восьм\w*|девят\w*|десят\w*)\s+глав(?:а|е|ы|у|ой)\b",
    re.I,
)
CHAPTER_ORDINALS = (
    "перв",
    "втор",
    "треть",
    "четверт",
    "пят",
    "шест",
    "седьм",
    "восьм",
    "девят",
    "десят",
)
# Codes often spell out fines and inflect their numerals (e.g. «сорока пяти тысяч»).
NUMBER_FORMS = {
    1: "один одна одно одной одного одному одну",
    1.5: "полтора полторы полутора",
    2: "два две двух двум",
    3: "три трёх трех трём трем",
    4: "четыре четырёх четырех четырём четырем",
    5: "пять пяти",
    6: "шесть шести",
    7: "семь семи",
    8: "восемь восьми",
    9: "девять девяти",
    10: "десять десяти",
    11: "одиннадцать одиннадцати",
    12: "двенадцать двенадцати",
    13: "тринадцать тринадцати",
    14: "четырнадцать четырнадцати",
    15: "пятнадцать пятнадцати",
    16: "шестнадцать шестнадцати",
    17: "семнадцать семнадцати",
    18: "восемнадцать восемнадцати",
    19: "девятнадцать девятнадцати",
    20: "двадцать двадцати",
    30: "тридцать тридцати",
    40: "сорок сорока",
    50: "пятьдесят пятидесяти",
    60: "шестьдесят шестидесяти",
    70: "семьдесят семидесяти",
    80: "восемьдесят восьмидесяти",
    90: "девяносто девяноста",
    100: "сто ста",
    200: "двести двухсот",
    300: "триста трёхсот трехсот",
    400: "четыреста четырёхсот четырехсот",
    500: "пятьсот пятисот",
    600: "шестьсот шестисот",
    700: "семьсот семисот",
    800: "восемьсот восьмисот",
    900: "девятьсот девятисот",
}
NUMBERS = {form: value for value, forms in NUMBER_FORMS.items() for form in forms.split()}
SCALES = {
    "тыс": 1_000,
    "тысяча": 1_000,
    "тысячи": 1_000,
    "тысяч": 1_000,
    "тысячу": 1_000,
    "млн": 1_000_000,
    "миллион": 1_000_000,
    "миллиона": 1_000_000,
    "миллионов": 1_000_000,
}
SCALE = "(?:" + "|".join(sorted(SCALES, key=len, reverse=True)) + r")\.?"
WRITTEN = "(?:" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + ")"
NUMBER_OR_SCALE = rf"(?:{WRITTEN}|{SCALE})"
DIGITS = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
MONEY_VALUE = rf"(?:{DIGITS}(?:\s*{SCALE})?|{NUMBER_OR_SCALE}(?:\s+{NUMBER_OR_SCALE}){{0,7}})"
RUBLE = r"(?:руб(?:лей|ля|ль|\.)?|₽)"
MONEY = re.compile(
    rf"(?<![\w.,])(?:(?:от\s+)?(?P<low>{MONEY_VALUE})\s*(?:{RUBLE}\s*)?(?:до|[–—-])\s*)?"
    rf"(?P<high>{MONEY_VALUE})\s*{RUBLE}(?!\w)",
    re.I,
)
MONEY_CONSTRAINT = re.compile(
    rf"(?P<op>не\s+менее|не\s+более|не\s+меньше|не\s+больше|"
    rf"больше|выше|свыше|более|меньше|менее|от|до|[<>])"
    rf"\s*(?P<amount>{MONEY_VALUE})\s*(?:{RUBLE})?(?![\d\w])",
    re.I,
)
MONEY_TOPIC = re.compile(r"штраф|взыскан|рубл|₽", re.I)


def chapter_references(query):
    numbers = {}
    for match in CHAPTER_REFERENCE.finditer(query):
        number = match[1]
        if not number:
            word = match[2].casefold().replace("ё", "е")
            number = next(
                str(i) for i, prefix in enumerate(CHAPTER_ORDINALS, 1) if word.startswith(prefix)
            )
        numbers[number] = None
    return list(numbers)


def amount_value(amount):
    number = re.match(DIGITS, amount)
    if number:
        scale = amount[number.end() :].strip().casefold().rstrip(".")
        return int(re.sub(r"\s+", "", number[0])) * SCALES.get(scale, 1)
    total = group = 0
    for word in amount.casefold().split():
        if scale := SCALES.get(word.rstrip(".")):
            total += (group or 1) * scale
            group = 0
        else:
            group += NUMBERS[word]
    return int(total + group)


def numeric_constraint(query):
    match = MONEY_CONSTRAINT.search(query) if MONEY_TOPIC.search(query) else None
    if not match:
        return None
    operator = " ".join(match["op"].casefold().split())
    return operator, amount_value(match["amount"])


def matches_money(text, constraint):
    operator, threshold = constraint
    for match in MONEY.finditer(text):
        high = amount_value(match["high"])
        low = amount_value(match["low"]) if match["low"] else high
        if operator in {"не менее", "не меньше", "от"} and high >= threshold:
            return True
        if operator in {"не более", "не больше", "до"} and low <= threshold:
            return True
        if operator in {"больше", "выше", "свыше", "более", ">"} and high > threshold:
            return True
        if operator in {"меньше", "менее", "<"} and low < threshold:
            return True
    return False


PENALTY_SUBJECT = re.compile(r"\b(?:штраф|санкц|наказан)\w*\b[^?;]*?\bза\s+([^?;]+)", re.I)
GENERIC_OFFENCE_TERMS = set(
    normalize(
        "штраф санкция наказание нарушение правонарушение случай условие норма ответственность срок"
    ).split()
)


def penalty_subject_terms(question):
    match = PENALTY_SUBJECT.search(question)
    if not match:
        return set()
    subject = match[1]
    for pattern in ACTS.values():
        subject = pattern.sub("", subject)
    return set(query_terms(subject)) - GENERIC_OFFENCE_TERMS


def mentions_subject(text, subject_terms):
    return bool(subject_terms.intersection(normalize(text).split()))


OFFENCE = re.compile(
    r"\b(?:за|нарушен\w*|управлени\w*|установк\w*|перевозк\w*|"
    r"совершен\w*|несоблюден\w*|невыполнен\w*|выезд\w*|движен\w*|"
    r"превышен\w*|использован\w*|продаж\w*|бездействи\w*)\b",
    re.I,
)
SANCTION_START = re.compile(
    r"\b(?:влеч[её]т|налагается\s+штраф|штраф\s+в\s+размере|составляет)\b", re.I
)

SANCTION_FRAGMENT = re.compile(
    r"^\s*(?:(?:на|для)\s+(?:граждан\w*|должностн\w*\s+лиц\w*|"
    r"юридическ\w*\s+лиц\w*|физическ\w*\s+лиц\w*)"
    r"|(?:административн\w*\s+)?штраф\w*|в\s+размере)\b",
    re.I,
)


def quotes_offence(quote):
    if SANCTION_FRAGMENT.match(quote):
        return False
    sanction = SANCTION_START.search(quote)
    condition = quote[: sanction.start()] if sanction else quote
    return bool(OFFENCE.search(condition)) and len(normalize(condition).split()) >= 3
