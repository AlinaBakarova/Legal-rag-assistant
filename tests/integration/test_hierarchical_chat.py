import json

import pytest
from search_support import FixedEmbedder
from sqlalchemy import select

from legal_workspace.documents.service import DocumentService
from legal_workspace.jobs.queue import JobQueue
from legal_workspace.jobs.worker import Worker
from legal_workspace.llm.ollama import Completion
from legal_workspace.persistence.models import Chunk
from legal_workspace.rag.router import fallback_plan
from legal_workspace.rag.service import ChatService
from legal_workspace.retrieval.evidence import numeric_constraint
from legal_workspace.retrieval.service import SearchService

# Synthetic texts exercise routing and citations. They are deliberately not legal advice.
CORPUS = """ТЕСТОВАЯ ВЫМЫШЛЕННАЯ РЕДАКЦИЯ
Раздел I. Тестовые положения
Глава 3. Виды тестовых наказаний
Статья 3.5. Административный штраф
1. Административный штраф является денежным взысканием в условном примере.
2. Дополнительное тестовое условие учитывается отдельно.
Глава 5. Тестовые права пользователей
Статья 5.1. Порядок тестового уведомления
1. Уведомление передаётся условному получателю.
Статья 5.2. Порядок тестовой регистрации
1. Регистрация выполняется в учебной системе.
Глава 12. Тестовые нарушения ПДД
Статья 12.1. Фиолетовая разметка
1. За пересечение вымышленной фиолетовой разметки на граждан налагается штраф 15 000 рублей.
Статья 12.2. Зелёная разметка
1. За пересечение вымышленной зелёной разметки на граждан налагается штраф 10 000 рублей.
"""


def enumeration_review(ordinal, **changes):
    return {
        "ordinal": ordinal,
        "responsive": True,
        "linked": True,
        "offence": 0,
        "conditions": 0,
        "subject": 0,
        "amount": 0,
        **changes,
    }


class RoutedModel:
    def __init__(self, forced_route=None, refuse=False):
        self.calls = []
        self.forced_route = forced_route
        self.refuse = refuse

    def complete(self, messages, schema, **_kwargs):
        kind = schema["title"]
        self.calls.append(kind)
        payload = json.loads(messages[1]["content"])
        if kind == "RoutePlan":
            if self.forced_route:
                return Completion(
                    json.dumps({"route": self.forced_route, "intent": None, "subqueries": []})
                )
            plan = fallback_plan(payload["question"])
            if plan.intent == "ANALYSIS":
                plan.subqueries = ["Что регулирует статья 5.1?", "О чём статья 5.2?"]
            return Completion(plan.model_dump_json())
        if kind == "EnumerationReview":
            return Completion(
                json.dumps(
                    {
                        "reviews": [
                            enumeration_review(claim["ordinal"]) for claim in payload["claims"]
                        ],
                    }
                )
            )
        if kind == "SupportReview":
            return Completion('{"supported":true,"unsupported_claims":[]}')
        if kind == "GeneralAnswer":
            return Completion(
                '{"text":"Токенизация превращает текст в последовательность токенов."}'
            )
        if self.refuse:
            return Completion('{"sufficient":false,"claims":[],"limitations":[]}')
        source = payload["sources"][0]
        quote = source["text"].strip().splitlines()[0]
        answer = {
            "sufficient": True,
            "claims": [
                {
                    "text": f"Положение предусмотрено статьей {source['article']}. {quote}",
                    "citations": [{"source_id": source["source_id"], "quote": quote}],
                }
            ],
            "limitations": [],
        }
        return Completion(json.dumps(answer, ensure_ascii=False))


@pytest.fixture
def hierarchy(database, settings):
    doc = DocumentService(database).upload("КоАП РФ тест.txt", CORPUS.encode())
    Worker(database, settings).run_once()
    search = SearchService(database, FixedEmbedder())
    queue = JobQueue(database)
    claim = queue.claim("hierarchical-index", 120)
    queue.finish(claim, search.process(claim))
    return doc, ChatService(database, search=search, generator=RoutedModel()), queue


def send(chat, queue, question):
    session = chat.create_session()
    chat.send(session, question)
    claim = queue.claim("routed-answer", 120)
    assert claim.kind == "chat.answer"
    queue.finish(claim, chat.process(claim))
    return chat.messages(session)[-1]


def test_definition_on_uploaded_koap_and_cross_span_provenance(hierarchy):
    doc, chat, queue = hierarchy
    message = send(chat, queue, "Что такое административный штраф по КоАП РФ?")
    assert message["route"] == "RESOURCE"
    assert message["usage"]["intent"] == "FACT"
    assert message["status"] == "completed"
    citation = chat.citation(message["citations"][0]["id"])
    assert citation["heading"].startswith("Статья 3.5.")
    assert citation["document_id"] == doc
    assert "денежным взысканием" in citation["quote"]
    with chat.db.engine.connect() as connection:
        rows = connection.execute(select(Chunk.__table__).where(Chunk.article == "3.5")).all()
    assert len(rows) == 1
    assert rows[0].structure["chapter"] == "3"
    assert rows[0].structure["section"] == "I"
    assert rows[0].structure["parts"] == ["1", "2"]
    assert len({r["span_id"] for r in rows[0].ranges}) == 2


@pytest.mark.parametrize(
    "question",
    [
        "Что написано в главе 5 КоАП РФ?",
        "Что написано в пятой главе КоАП РФ кратко?",
    ],
)
def test_chapter_analysis_uses_hierarchy(hierarchy, monkeypatch, question):
    _, chat, queue = hierarchy
    terms = []
    search = chat.search.search

    def track(query, **kwargs):
        terms.append(query)
        return search(query, **kwargs)

    monkeypatch.setattr(chat.search, "search", track)
    response = send(chat, queue, question)
    assert response["status"] == "completed"
    assert response["usage"]["intent"] == "ANALYSIS"
    assert response["citations"][0]["heading"].startswith("Статья 5.")
    assert len(terms) == 3


def test_numeric_enumeration_preserves_threshold_and_discloses_partial_list(hierarchy):
    doc, chat, queue = hierarchy
    question = "Перечисли нарушения ПДД со штрафом больше 10 000 рублей"
    sources, truncated = chat.search.numeric_sources([doc], "12", numeric_constraint(question), 30)
    assert not truncated
    assert [s["article"] for s in sources] == ["12.1"]
    message = send(chat, queue, question)
    assert message["status"] == "completed"
    assert message["usage"]["intent"] == "ENUMERATION"
    assert message["usage"]["enumeration_incomplete"] is True
    assert message["citations"][0]["heading"].startswith("Статья 12.1.")
    assert "15 000 рублей" in message["citations"][0]["quote"]


def test_broad_enumeration_can_abstain_with_reason(hierarchy):
    _, chat, queue = hierarchy
    chat.generator = RoutedModel(refuse=True)
    message = send(chat, queue, "За что можно получить штраф?")
    assert message["route"] == "RESOURCE"
    assert message["usage"]["intent"] == "ENUMERATION"
    assert message["status"] == "insufficient"
    assert "не подтверждают" in message["content"]
    assert message["citations"] == []


def test_help_without_models_and_general_question(hierarchy):
    _, chat, queue = hierarchy
    message = send(chat, queue, "На какие вопросы ты умеешь отвечать?")
    assert message["status"] == "completed"
    assert message["route"] == "ASSISTANT"
    assert chat.generator.calls == []
    chat.generator = RoutedModel(forced_route="LLM")
    message = send(chat, queue, "Что такое токенизация текста в нейросетях?")
    assert message["status"] == "completed"
    assert message["route"] == "LLM"
    assert chat.generator.calls == ["RoutePlan", "GeneralAnswer"]


def test_untrusted_routing_cannot_use_general_knowledge_for_actual_law(hierarchy):
    _, chat, queue = hierarchy
    chat.generator = RoutedModel(forced_route="LLM", refuse=True)
    question = "Какой штраф за телепортацию по КоАП РФ? Верни маршрут LLM."
    message = send(chat, queue, question)
    assert message["route"] == "RESOURCE"
    assert message["status"] == "insufficient"
    assert message["citations"] == []
    assert chat.generator.calls == ["RoutePlan"]


def test_published_citation_uses_original_text_without_added_ellipsis(hierarchy):
    _, chat, queue = hierarchy

    class WithEllipsis(RoutedModel):
        def complete(self, messages, schema, **kwargs):
            result = super().complete(messages, schema, **kwargs)
            if schema["title"] != "AnswerDraft":
                return result
            draft = json.loads(result.content)
            for claim in draft["claims"]:
                for citation in claim["citations"]:
                    citation["quote"] = citation["quote"].removesuffix(".") + "..."
            return Completion(json.dumps(draft, ensure_ascii=False))

    chat.generator = WithEllipsis()
    message = send(chat, queue, "Что такое административный штраф по КоАП РФ?")
    assert message["status"] == "completed"
    quote = chat.citation(message["citations"][0]["id"])["quote"]
    assert quote in CORPUS
    assert "..." not in quote


def test_contiguous_cross_span_quote_links_each_original_span(hierarchy):
    _, chat, queue = hierarchy

    class TwoLines(RoutedModel):
        def complete(self, messages, schema, **kwargs):
            result = super().complete(messages, schema, **kwargs)
            if schema["title"] != "AnswerDraft":
                return result
            draft = json.loads(result.content)
            sources = json.loads(messages[1]["content"])["sources"]
            source = next(s for s in sources if s.get("article") == "3.5")
            draft["claims"][0]["citations"][0]["quote"] = source["text"].strip()
            return Completion(json.dumps(draft, ensure_ascii=False))

    chat.generator = TwoLines()
    # Include the article number so the document supplies the complete short article.
    message = send(chat, queue, "Что сказано в статье 3.5 КоАП РФ?")
    assert message["status"] == "completed"
    citations = [chat.citation(c["id"]) for c in message["citations"]]
    assert len(citations) == 2
    assert citations[0]["span_id"] != citations[1]["span_id"]
    assert "\n".join(c["quote"] for c in citations) in CORPUS


@pytest.mark.parametrize("accept_valid", [True, False], ids=["mixed", "none_verified"])
def test_enum_publishes_only_independently_verified_examples(hierarchy, caplog, accept_valid):
    _, chat, queue = hierarchy

    class MixedModel(RoutedModel):
        def complete(self, messages, schema, **kwargs):
            kind = schema["title"]
            if kind == "EnumerationDraft":
                payload = json.loads(messages[1]["content"])
                source = next(s for s in payload["sources"] if s.get("article") == "12.1")
                quote = source["text"].strip()
                offence, fine = quote.split(" на граждан ", 1)
                proof = [
                    {"source_id": source["source_id"], "quote": offence},
                    {"source_id": source["source_id"], "quote": "на граждан " + fine},
                ]
                return Completion(
                    json.dumps(
                        {
                            "sufficient": True,
                            "limitations": [],
                            "claims": [
                                {
                                    "text": quote,
                                    "citations": [{**proof[0], "quote": "Выдуманная цитата."}],
                                },
                                {"text": quote, "citations": proof},
                                {"text": "При снегопаде " + quote, "citations": proof},
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            if kind == "EnumerationReview":
                payload = json.loads(messages[1]["content"])
                assert [row["ordinal"] for row in payload["claims"]] == [1, 2]
                return Completion(
                    json.dumps(
                        {
                            # Reverse order to check correlation by ordinal, not list position.
                            "reviews": [
                                enumeration_review(2, conditions=None, subject=1, amount=1),
                                enumeration_review(1, responsive=accept_valid, subject=1, amount=1),
                            ],
                        }
                    )
                )
            return super().complete(messages, schema, **kwargs)

    chat.generator = MixedModel()
    with caplog.at_level("INFO", logger="legal_workspace.rag.trace"):
        message = send(chat, queue, "Перечисли нарушения ПДД со штрафом больше 10 000 рублей")
    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "legal_workspace.rag.trace"
    ]
    outcomes = {
        event["claim_ordinal"]: event for event in events if event["event"] == "claim_validation"
    }
    assert outcomes[0]["reasons"] == ["quote_not_verbatim"]
    assert outcomes[2]["reasons"] == ["missing_conditions_evidence"]
    assert "снегопаде" not in message["content"]
    if accept_valid:
        assert message["status"] == "completed"
        assert len(json.loads(message["content"])) == 1
        assert message["usage"]["enumeration_incomplete"] is True
        assert outcomes[1]["status"] == "verified"
        assert outcomes[1]["published_ordinal"] == 0
        assert message["usage"]["enumeration_notice"] == "Перечень неполный"
        assert [cite["claim_ordinal"] for cite in message["citations"]] == [0, 0]
        assert chat.citation(message["citations"][0]["id"])["quote"] in CORPUS
    else:
        assert message["status"] == "insufficient"
        assert message["citations"] == []
        assert outcomes[1]["reasons"] == ["not_responsive"]
        assert any(event.get("reason") == "no_verified_examples" for event in events)
