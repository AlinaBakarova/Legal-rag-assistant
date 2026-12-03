import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from threading import local

import snowballstemmer

CHUNKING_VERSION = "hierarchical-v1:70-100:120:no-overlap"
TARGET_TOKENS = 100
MIN_TARGET_TOKENS = 70
MAX_TOKENS = 120
NUMBER = r"\d+(?:\.\d+)*"
UNIT = re.compile(
    rf"(?im)^[^\S\n]*(?P<kind>статья|глава|раздел|часть|параграф|§)[^\S\n]*"
    rf"(?P<number>{NUMBER}|[IVXLCDM]+)(?=[.\s:–—-]|$)[^\S\n]*\.?[^\S\n]*"
)
# Keep legal abbreviations and decimal references within the same sentence.
SENTENCE = re.compile(r"(?<!\bст)(?<!\bч)(?<!\bп)(?<!\bг)[.!?][^\S\n]+(?=[А-ЯЁA-Z])")
ITEM = re.compile(rf"(?m)^[^\S\n]*(?P<number>{NUMBER})(?P<mark>[.)])(?=[^\S\n]+\S)")
CONTRACT_CLAUSE = re.compile(r"(?m)^[^\S\n]*(?P<number>\d+(?:\.\d+)+)(?=[^\S\n]+\S)")
DOC_HEADING = re.compile(
    r"(?im)^[^\S\n]*(?:#{1,6}\s+.+|(?:приложение|тема|лекция|раздел)\s+[^\n]+)"
)
INLINE_BODY = re.compile(
    r"\b(?:является|представляет|означает|призна[её]тся|влеч[её]т|составляет|"
    r"налагается|назначается|обязан[аоы]?|вправе|запрещ\w*|подлеж\w*|рассматрива\w*)\b",
    re.I,
)
WORD = re.compile(r"\w+", re.UNICODE)
_THREAD = local()


def normalize(text: str) -> str:
    text = re.sub(r"\bст\.\s*(?=\d)", "статья ", text, flags=re.I)
    words = WORD.findall(text.lower().replace("ё", "е"))
    if not hasattr(_THREAD, "stemmer"):
        _THREAD.stemmer = snowballstemmer.stemmer("russian")
    return " ".join(_THREAD.stemmer.stemWords(words))


@dataclass(frozen=True)
class Range:
    span_id: int
    start: int
    end: int
    document_start: int
    document_end: int
    part: str | None
    point: str | None


@dataclass(frozen=True)
class Fragment:
    span_id: int
    offset: int
    start: int
    text: str
    part: str | None = None
    point: str | None = None

    def slice(self, left, right):
        return replace(self, start=self.start + left, text=self.text[left:right])

    def coordinates(self):
        end = self.start + len(self.text)
        return Range(
            self.span_id,
            self.start,
            end,
            self.offset + self.start,
            self.offset + end,
            self.part,
            self.point,
        )


@dataclass
class Parent:
    key: int
    heading: str = ""
    section: str | None = None
    chapter: str | None = None
    article: str | None = None
    fragments: list[Fragment] = field(default_factory=list)


@dataclass(frozen=True)
class Piece:
    text: str
    heading: str
    embedding_text: str
    parent_key: int
    chapter: str | None
    article: str | None
    structure: dict
    ranges: list[dict]


def join_fragments(fragments):
    text: list[str] = []
    previous = None
    for fragment in fragments:
        if previous is not None and fragment.span_id != previous:
            text.append("\n")
        text.append(fragment.text)
        previous = fragment.span_id
    return "".join(text)


def _parents(spans: Iterable[dict], *, legal: bool) -> Iterator[Parent]:
    parent = Parent(0)
    section = chapter = article = part = point = None
    heading = ""
    for span in spans:
        text = span["text"]
        units = {match.start(): match for match in UNIT.finditer(text)}
        doc_headings = {match.start(): match for match in DOC_HEADING.finditer(text)}
        items = {match.start(): match for match in ITEM.finditer(text)}
        if not legal:
            items.update(
                (match.start(), match)
                for match in CONTRACT_CLAUSE.finditer(text)
                if match.start() not in items
            )
        if span.get("locator", {}).get("heading_level") and not units:
            if parent.fragments:
                yield parent
            heading = text.strip()
            parent = Parent(span["start"], heading)
            continue
        paragraphs = {match.end() for match in re.finditer(r"\n[^\S\n]*\n", text)}
        boundaries = sorted({0, len(text), *units, *doc_headings, *items, *paragraphs})
        for left, right in zip(boundaries, boundaries[1:], strict=False):
            region = text[left:right]
            new_parent = False
            if match := units.get(left):
                kind, number = match["kind"].casefold(), match["number"].upper()
                line = region.split("\n", 1)[0]
                title = line.strip()
                if kind == "статья":
                    article, part, point = number, None, None
                    heading, new_parent = title, True
                    # A title on its own is navigation. Preserve inline operative text.
                    if not INLINE_BODY.search(line):
                        left += len(line) + (len(line) < len(region))
                elif kind == "часть" and article and number.replace(".", "").isdigit():
                    part, point = number, None
                else:
                    if kind in {"раздел", "часть"}:
                        section, chapter = number, None
                    elif kind == "глава":
                        chapter = number
                    article = part = point = None
                    heading, new_parent = title, True
                    left += len(line) + (len(line) < len(region))
            elif match := doc_headings.get(left):
                heading, new_parent = match[0].strip(), True
                article = part = point = None
                left = match.end()
            elif match := items.get(left):
                if article:
                    if match.groupdict().get("mark") == ".":
                        part, point = match["number"], None
                    else:
                        point = match["number"]
                else:
                    point, new_parent = match["number"], True
                    heading = f"Пункт {point}"
            elif article is None and (left == 0 or left in paragraphs):
                # In legal acts carry a numbered clause across page breaks.
                new_parent = not (legal and point and left == 0)
            if new_parent:
                if parent.fragments:
                    yield parent
                parent = Parent(span["start"] + left, heading, section, chapter, article)
            if text[left:right].strip():
                parent.fragments.append(
                    Fragment(span["id"], span["start"], left, text[left:right], part, point)
                )
    if parent.fragments:
        yield parent


def _split(fragment, count, limit):
    if count(fragment.text) <= limit:
        yield fragment
        return
    lines = [m.end() for m in re.finditer(r"\n+", fragment.text)]
    sentences = [m.end() for m in SENTENCE.finditer(fragment.text)]
    boundaries = sorted({0, len(fragment.text), *lines, *sentences})
    for left, right in zip(boundaries, boundaries[1:], strict=False):
        while left < right:
            if count(fragment.text[left:right]) <= limit:
                yield fragment.slice(left, right)
                break
            # Use word boundaries first. A single oversized word still needs a hard cap.
            edges = [left + m.end() for m in re.finditer(r"\S+\s*", fragment.text[left:right])]
            candidates = edges
            for hard_split in (False, True):
                low, high = 0, len(candidates)
                while low < high:
                    middle = (low + high) // 2
                    if count(fragment.text[left : candidates[middle]]) <= limit:
                        low = middle + 1
                    else:
                        high = middle
                if low and count(fragment.text[left : candidates[low - 1]]) <= limit:
                    stop = candidates[low - 1]
                    break
                if not hard_split:
                    candidates = range(left + 1, right + 1)
            else:
                raise ValueError("chunk_token_limit")
            yield fragment.slice(left, stop)
            left = stop


def _pack(fragments, count, limit):
    if count(join_fragments(fragments)) <= limit:
        yield fragments
        return
    current = []
    for fragment in fragments:
        for child in _split(fragment, count, limit):
            size = count(join_fragments([*current, child]))
            current_size = count(join_fragments(current)) if current else 0
            if current and (
                size > limit or size > TARGET_TOKENS and current_size >= MIN_TARGET_TOKENS
            ):
                yield current
                current = []
            current.append(child)
    if current:
        yield current


def chunk_document(spans, embedder, *, legal=False):
    limit = min(MAX_TOKENS, embedder.max_tokens)
    for parent in _parents(spans, legal=legal):
        heading = parent.heading
        label = f"Статья {parent.article}" if parent.article else ""
        # Long titles can use only a fraction of the embedding input.
        prefix = heading or label
        while embedder.token_count(prefix + "\n") > min(45, limit // 2):
            prefix = prefix[: len(prefix) // 2].rstrip() or label
            if prefix == label:
                if embedder.token_count(prefix + "\n") > min(45, limit // 2):
                    prefix = ""
                break

        def embedding_input(value, prefix=prefix):
            return (
                f"{prefix}\n{value}" if prefix and not value.lstrip().startswith(prefix) else value
            )

        def count(value):
            return embedder.token_count(embedding_input(value))

        for fragments in _pack(parent.fragments, count, limit):
            fragments = [fragment for fragment in fragments if fragment.text.strip()]
            if not fragments:
                continue
            value = join_fragments(fragments)
            inputs = embedding_input(value)
            if embedder.token_count(inputs) > limit:
                raise ValueError("chunk_token_limit")
            yield Piece(
                value,
                heading,
                inputs,
                parent.key,
                parent.chapter,
                parent.article,
                {
                    "section": parent.section,
                    "chapter": parent.chapter,
                    "article": parent.article,
                    "parts": list(dict.fromkeys(f.part for f in fragments if f.part)),
                    "points": list(dict.fromkeys(f.point for f in fragments if f.point)),
                },
                [asdict(fragment.coordinates()) for fragment in fragments],
            )
