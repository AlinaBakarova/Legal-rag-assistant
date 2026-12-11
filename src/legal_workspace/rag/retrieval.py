import re
from itertools import zip_longest

from legal_workspace.retrieval.evidence import chapter_references, numeric_constraint

TRAFFIC_QUERY = re.compile(r"\bпдд\b|дорожн\w*\s+движен", re.I)


def find_sources(search, settings, question, scope, plan, *, traffic_koap=False, trace=None):
    if scope == []:
        return [], False
    chapters = chapter_references(question)
    chapter = chapters[0] if len(chapters) == 1 else None
    if traffic_koap and not chapters:
        chapter = "12"
    intent = plan.intent
    per_query = {
        "FACT": settings.retrieval_fact_hits,
        "ANALYSIS": settings.retrieval_analysis_hits,
        "ENUMERATION": settings.retrieval_enumeration_hits,
    }[intent]
    queries = [question]
    if intent != "FACT":
        queries.extend(plan.subqueries)
        if intent == "ANALYSIS" and not plan.subqueries:
            queries.extend(
                part.strip()
                for part in re.split(
                    r"[;?]|\s+(?:и как|а также|в сравнении с)\s+", question, flags=re.I
                )
                if 15 <= len(part.strip()) < len(question)
            )
        if intent == "ENUMERATION":
            # Search for operative wording as well as the user's description.
            queries.extend(
                [
                    question + " влечет наложение административного штрафа",
                    question + " нарушение условия основания исключения",
                ]
            )
    queries = list(dict.fromkeys(queries))[: settings.retrieval_max_queries]
    groups, partial = [], False
    for number in chapters:
        # Read by chapter metadata even if the chapter title isn't indexed as evidence.
        anchors, truncated = search.chapter_sources(scope, number, per_query)
        groups.append(anchors)
        partial |= truncated
    constraint = numeric_constraint(question) if intent == "ENUMERATION" else None
    amounts = []
    if constraint:
        amounts, truncated = search.numeric_sources(
            scope,
            chapter,
            constraint,
            settings.retrieval_numeric_candidates,
        )
        groups.append(amounts)
        partial |= truncated
    for query in queries:
        if len(query) > 1500:
            continue
        mode = (
            "lexical"
            if search.embedder.token_count(query) > search.embedder.max_tokens
            else "hybrid"
        )
        groups.append(
            search.search(
                query,
                mode=mode,
                document_ids=scope,
                limit=per_query,
                evidence=True,
                chapter=chapter,
                trace=trace,
            )
        )
    # A standalone sanction paragraph needs the immediately preceding condition
    # in the same part of the same article before unrelated search hits fill the budget.
    paired = {}
    for amount in amounts[: settings.retrieval_numeric_pairs]:
        neighbours, _ = search.parent_sources(amount, limit=3)
        parts = set(amount["structure"]["parts"])
        for neighbour in neighbours:
            if neighbour["ordinal"] == amount["ordinal"] - 1 and parts.intersection(
                neighbour["structure"]["parts"]
            ):
                paired[amount["id"]] = neighbour
                break
    anchors = {}
    # Round robin reserves room for independent aspects before hitting the context budget.
    for row in zip_longest(*groups):
        for item in row:
            if item is not None:
                anchors.setdefault(item["id"], item)
                if companion := paired.get(item["id"]):
                    anchors.setdefault(companion["id"], companion)
    candidate_limit = settings.retrieval_context_candidates
    partial |= len(anchors) > candidate_limit
    anchors = dict(list(anchors.items())[:candidate_limit])
    if trace:
        trace.emit(
            "retrieval_results",
            chunk_ids=list(anchors),
            query_count=len(queries),
            intent=intent,
            chapters=chapters,
        )
    parent_limit = (
        settings.retrieval_fact_parent_chunks
        if intent == "FACT"
        else settings.retrieval_parent_chunks
    )
    parents, continuations = set(), {}
    for item in anchors.values():
        key = item["generation_id"], item["parent_key"]
        if key in parents:
            continue
        parents.add(key)
        room = candidate_limit - len(anchors) - len(continuations)
        if room <= 0:
            partial = True
            break
        children, truncated = search.parent_sources(item, min(parent_limit, room + 1))
        partial |= truncated
        for child in children:
            if child["id"] not in anchors:
                if len(anchors) + len(continuations) == candidate_limit:
                    partial = True
                    break
                continuations[child["id"]] = child
    if trace:
        trace.emit(
            "context_candidates",
            candidate_chunk_ids=[*anchors, *continuations],
            added_neighbour_chunk_ids=list(continuations),
            duplicate_chunk_ids=[],
            dropped_before_build_context=[],
            expansion="parent_child",
            numeric_pairs={k: v["id"] for k, v in paired.items()},
        )
    return [*anchors.values(), *continuations.values()], partial
