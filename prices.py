import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
GAP = r"[ \t\u00a0\u202f\u2009]*"
SPACE = r"[ \t\u00a0\u202f\u2009]"
NUMBER = re.compile(
    rf"(?<!\d)\d+(?:(?:{SPACE}+|[.,’'])\d{{3}})*(?:[.,]\d+)?"
)
SCALE = (
    r"тысяч(?:ами|ей|ах|ам|и|у|а)?|тыщ(?:ами|ей|ах|ам|и|у|а)?|"
    r"миллион(?:ами|ов|ах|ам|а)?|миллиард(?:ов|а)?|лям(?:ов|а)?|"
    r"мульт(?:ов|а)?|тысч?|т[ыи][чшс]|млрд|млн|мил|мл|кк|ть|[kmктм]"
)
CURRENCY = (
    r"руб(?:лей|лями|ля|лем|ли|л)?|[рp]|₽|€|\$|евро|доллар(?:ов|а)?|"
    r"тенге|₸|дирхам(?:ов)?|рэ|у\.?[ ]?е\.?"
)
UNIT = re.compile(
    rf"{GAP}(?:(?P<scale>{SCALE})(?=\b|\d|[₽$€]|р(?:уб)?\b)"
    rf"|(?P<money>{CURRENCY}))(?![^\W\d_])",
    re.IGNORECASE,
)
SCALE_THEN_CURRENCY = re.compile(
    rf"(?:\.)?{GAP}(?:{CURRENCY})(?![^\W\d_])", re.IGNORECASE
)
COMPACT = re.compile(
    rf"{GAP}(?:[ткмkm]\.?{GAP}(?:р(?:уб(?:лей|ля)?)?|₽))(?![^\W\d_])",
    re.IGNORECASE,
)
WORDS = re.compile(
    r"\b(?:ноль|полтора|полторы|один|одна|одну|два|две|три|четыре|пять|"
    r"шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|"
    r"тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|"
    r"девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|сто|двести|триста|тр[её]хсот|четыреста|пятьсот|шестьсот|"
    r"семьсот|восемьсот|девятьсот|тысяч[аиу]?|тыщ[аиу]?|сот(?:ня|ню|ни|ен|ку|ок)|"
    r"миллион[а]?|лям[а]?|полмиллиона|полляма|полтинник|десятку|четвертак|"
    r"косар(?:ь|я|ей)|рубл(?:ь|я|ей)|пятерку|пятёрку)\b",
    re.IGNORECASE,
)
WORD_CONNECTOR = re.compile(r"[ \t\u00a0\u202f\u2009]+(?:с половиной[ ]+)?", re.I)
RANGE = re.compile(r"[-–—/]|(?:\bдо\b)|(?:\bили\b)")
SPLIT_AMOUNT = re.compile(rf"{GAP}[.,:]{GAP}(?=\d)")
COMPOUND_PRICE = re.compile(
    rf"\d+(?:[.,]\d+)?{GAP}(?:млн|миллион[аов]*|мил|лям[аов]*|м|тысяч[аиу]?|тыс)"
    rf"{GAP}\d{{1,3}}(?!\d)", re.IGNORECASE,
)
REVERSED_PRICE = re.compile(
    rf"\b(?:миллион|лям|тысяч|тыщ){SPACE}+\d{{1,3}}(?!\d)", re.IGNORECASE,
)
PERIOD = re.compile(
    rf"{GAP}(?:/{GAP}|в{SPACE}+)(?:месяц|мес|сутки|час)(?![^\W\d_])",
    re.IGNORECASE,
)
CUES = {
    "offer": r"забер|возьм|купл|готов|предлага|отдад|отда[её]т|устро|соглас|уступ|пойд|реаль|забрат",
    "budget": r"бюджет|макс|предел|рассчитыва|располага|на руках|могу|сложил|потян",
    "fee": r"доставк|пересыл|скидк|доплат|аванс|обмен|предоплат|залог|комисси",
    "other": r"пробег|размер|км|час|этаж|лет|год|метр|соток|номер|артикул",
    "rejection": r"дорого|дешевле|нет|не интерес|мало|ниже",
    "preposition": r"\b(?:за|до|в пределах|бюджет)\W*$",
}
CUES = {name: re.compile(pattern, re.I) for name, pattern in CUES.items()}


@dataclass(frozen=True)
class Chat:
    id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None


@dataclass(frozen=True)
class Candidate:
    text: str
    context: str
    features: tuple[float, ...]


def load_chats(path: Path) -> list[Chat]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            Chat(
                row["chat_id"], row["vertical"],
                tuple((m["side"], m["text"]) for m in json.loads(row["payload"])),
                row.get("target"),
            )
            for row in csv.DictReader(stream)
        ]


def clean_train(train: list[Chat], val: list[Chat]) -> list[Chat]:
    groups = defaultdict(list)
    held_out = {chat.messages for chat in val}
    for chat in train:
        if chat.messages not in held_out:
            groups[chat.messages].append(chat)
    return [
        group[0] for group in groups.values()
        if len({(chat.vertical, chat.target) for chat in group}) == 1
    ]


def suffix_ends(text: str, end: int) -> set[int]:
    ends = {end}
    unit = UNIT.match(text, end)
    compact = COMPACT.match(text, end)
    if compact:
        ends.add(compact.end())
    if unit:
        ends.add(unit.end())
        if unit.group("scale"):
            currency = SCALE_THEN_CURRENCY.match(text, unit.end())
            if currency:
                ends.add(currency.end())
    for stop in tuple(ends):
        period = PERIOD.match(text, stop)
        if period:
            ends.add(period.end())
    return ends | {i + 1 for i in ends if text[i:i + 1] == "."}


def spans(text: str) -> set[tuple[int, int]]:
    result = set()
    for number in NUMBER.finditer(text):
        start, end = number.span()
        for stop in suffix_ends(text, end):
            result.add((start, stop))
        for mark in re.finditer(SPACE + "+", number.group()):
            split = start + mark.start()
            following = start + mark.end()
            result.update(((start, split), (following, end)))
            for stop in suffix_ends(text, end):
                result.add((following, stop))
        mark = SPLIT_AMOUNT.match(text, end)
        if mark and mark.group() not in {".", ","}:
            tail = NUMBER.match(text, mark.end())
            if tail:
                result.update((start, stop) for stop in suffix_ends(text, tail.end()))
        # A leading currency symbol may be part of the annotated amount.
        prefix = re.search(r"[₽€$]" + GAP + "$", text[max(0, start - 8):start])
        if prefix:
            result.add((start - len(prefix.group()), end))
        # A separator can be either a grouping mark or the punctuation
        # between two expressions. Preserve alternative boundaries.
        for mark in re.finditer(r"[.,]", number.group()):
            if mark.start() >= 1:
                result.add((start, start + mark.start()))
            if len(number.group()) - mark.end() >= 2:
                result.update((start + mark.end(), stop) for stop in suffix_ends(text, end))
    for pattern in (COMPOUND_PRICE, REVERSED_PRICE):
        for match in pattern.finditer(text):
            result.update((match.start(), stop) for stop in suffix_ends(text, match.end()))
    words = list(WORDS.finditer(text))
    for i, word in enumerate(words):
        end = word.end()
        for later in words[i + 1:i + 6]:
            if not WORD_CONNECTOR.fullmatch(text[end:later.start()]):
                break
            result.update((word.start(), stop) for stop in suffix_ends(text, end))
            end = later.end()
        result.update((word.start(), stop) for stop in suffix_ends(text, end))
    return result


def numeric_features(surface: str) -> tuple[float, ...]:
    match = NUMBER.search(surface)
    unit = UNIT.match(surface, match.end()) if match else None
    suffix = surface[match.end():].strip().lower() if match else surface.lower()
    millions = bool(re.match(r"мл|миллион|лям|мульт|м\b", suffix))
    thousands = bool(re.match(r"ты[сщ]|[ктkm]", suffix)) and not millions
    raw = re.sub(SPACE + r"|['’]", "", match.group()) if match else ""
    if re.fullmatch(r"\d+(?:[.,]\d{3})+", raw):
        raw = re.sub(r"[.,]", "", raw)
    elif raw.count(".") + raw.count(",") > 1:
        raw = re.sub(r"[.,](?=.*[.,])", "", raw)
    amount = float(raw.replace(",", ".")) if raw and len(raw) < 30 else 0
    multiplier = 10 ** (6 if millions else 3 if thousands else 0)
    return (
        len(surface), sum(c.isdigit() for c in surface), math.log1p(amount),
        math.log1p(amount * multiplier), thousands, millions, bool(unit),
        not match, "," in surface, "." in surface, " " in surface,
        surface.endswith("."), bool(re.search(r"[₽€$]|руб", surface, re.I)),
        len(suffix),
    )


def neighbor(messages: tuple, index: int, from_end: bool) -> str:
    if not 0 <= index < len(messages):
        return ""
    seller, text = messages[index]
    snippet = text[-120:] if from_end else text[:120]
    return ("продавец: " if seller else "покупатель: ") + snippet


def candidates(chat: Chat) -> list[Candidate]:
    found = []
    for turn, (seller, message) in enumerate(chat.messages):
        if seller:
            continue
        positions = sorted(spans(message))
        for start, end in positions:
            surface = message[start:end]
            left = message[max(0, start - 110):start]
            right = message[end:end + 110]
            parts = (left[-45:], right[:45], message,
                     neighbor(chat.messages, turn - 1, True),
                     neighbor(chat.messages, turn + 1, False))
            cues = tuple(bool(pattern.search(part)) for part in parts for pattern in CUES.values())
            values = numeric_features(surface)
            features = values + (
                VERTICALS.index(chat.vertical), turn, len(chat.messages) - turn - 1,
                start, len(message) - end, len(message), len(positions),
                "?" in right[:12], left.endswith(("-", "–", "—")),
                bool(RANGE.search(left[-10:])), bool(RANGE.search(right[:10])),
                bool(left and left[-1].isalpha()), bool(right and right[0].isalpha()),
                sum(a == start for a, _ in positions),
                sum(a == start and b > end for a, b in positions),
            ) + cues
            context = (
                f"{chat.vertical} | покупатель: {left} [ {surface} ] {right}"
                f" | до: {parts[-2]} | после: {parts[-1]}"
            )
            found.append((surface, context, features))
    largest = max((features[3] for _, _, features in found), default=0)
    return [
        Candidate(surface, context, features + (features[3] - largest, len(found)))
        for surface, context, features in found
    ]
