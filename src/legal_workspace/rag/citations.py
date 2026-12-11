import re

from legal_workspace.llm.ollama import LLMError
from legal_workspace.retrieval.evidence import (
    ARTICLE_REFERENCE,
    CHAPTER_REFERENCE,
    MONEY,
    amount_value,
    chapter_references,
    mentions_subject,
)


def locate_quote(source, proposed):
    locations = source.get("segments") or [
        {
            "span_id": source["span_id"],
            "start": source["start"],
            "document_start": source["start"],
            "text_start": 0,
            "text_end": len(source["text"]),
            "locator": source["locator"],
        }
    ]
    # Ollama may append a typographical ellipsis. Only the exact source text is published.
    trimmed = re.sub(r"(?:…|\.\.\.)$", "", proposed).rstrip()
    for quote in dict.fromkeys((proposed, trimmed)):
        if len(quote) < 8:
            continue
        for match in re.finditer(re.escape(quote), source["text"]):
            left, right = match.span()
            covered = [
                (location, max(left, location["text_start"]), min(right, location["text_end"]))
                for location in locations
                if location["text_start"] < right and location["text_end"] > left
            ]
            if not covered or covered[0][1] != left or covered[-1][2] != right:
                continue
            # The chunk joins source blocks with a newline. Equal offsets prove that
            # the blocks were contiguous in the canonical text before chunking.
            offsets = {
                location["document_start"] - location["text_start"] for location, _, _ in covered
            }
            if len(offsets) == 1:
                return quote, covered
    raise LLMError("invalid_citations")


def validate_citations(draft, sources, *, subject=None):
    if not draft.sufficient:
        if draft.claims:
            raise LLMError("invalid_citations")
        return []
    if not draft.claims:
        raise LLMError("invalid_citations")
    return [
        citation
        for ordinal, claim in enumerate(draft.claims)
        for citation in validate_claim(claim, sources, ordinal, subject=subject)
    ]


class ClaimEvidenceError(LLMError):
    def __init__(self, code, reason):
        super().__init__(code)
        self.reason = reason
        self.code_stage = (
            "citation_validation" if code == "invalid_citations" else "claim_validation"
        )


def validate_claim(claim, sources, ordinal, *, subject=None):
    verified = []
    quotes = []
    for citation in claim.citations:
        source = sources.get(citation.source_id)
        if source is None:
            raise ClaimEvidenceError("invalid_citations", "unknown_source_id")
        if not re.search(r"[^\W\d_]", citation.quote):
            raise ClaimEvidenceError("invalid_citations", "empty_quote")
        try:
            quote, ranges = locate_quote(source, citation.quote)
        except LLMError as exc:
            raise ClaimEvidenceError("invalid_citations", "quote_not_verbatim") from exc
        citation.quote = quote
        for location, left, right in ranges:
            start = location["start"] + left - location["text_start"]
            verified.append(
                {
                    "claim_ordinal": ordinal,
                    "document_id": source["document_id"],
                    "text_revision": source["text_revision"],
                    "span_id": location["span_id"],
                    "start": start,
                    "end": start + right - left,
                    "quote": source["text"][left:right],
                    "locator": location["locator"],
                    "title": source["title"],
                    "heading": source["heading"],
                }
            )
        quotes.append(citation.quote)
    article_ids = {sources[c.source_id].get("article") for c in claim.citations}
    claim_text = ARTICLE_REFERENCE.sub(
        lambda match, ids=article_ids: "" if match[1] in ids else match[0], claim.text
    )
    chapter_ids = {sources[c.source_id].get("chapter") for c in claim.citations}
    claim_text = CHAPTER_REFERENCE.sub(
        lambda match, ids=chapter_ids: (
            "" if set(chapter_references(match[0])).issubset(ids) else match[0]
        ),
        claim_text,
    )
    evidence = " ".join(quotes)
    if subject and not mentions_subject(evidence, subject):
        raise ClaimEvidenceError("unsupported_answer", "subject_of_question_not_cited")
    if not _numbers(claim_text).issubset(_numbers(evidence)):
        raise ClaimEvidenceError("unsupported_answer", "unsupported_numbers")
    return verified


def same_offence(amount, condition):
    parent = (amount["document_id"], amount.get("parent_key"))
    if parent != (condition["document_id"], condition.get("parent_key")):
        return False
    amount_parts = set((amount.get("structure") or {}).get("parts", []))
    condition_parts = set((condition.get("structure") or {}).get("parts", []))
    return not (amount_parts and condition_parts) or bool(amount_parts & condition_parts)


def _numbers(value):
    amounts = set()
    for match in MONEY.finditer(value):
        for key in ("low", "high"):
            if match[key]:
                amounts.add(str(amount_value(match[key])))
    return amounts | set(re.findall(r"\d+(?:[.,]\d+)*", MONEY.sub("", value)))
