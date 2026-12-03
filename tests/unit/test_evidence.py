import pytest

from legal_workspace.retrieval.evidence import (
    article_key,
    query_terms,
    retrieval_query,
    structural_only,
)


@pytest.mark.parametrize(
    "text",
    [
        "Кодекс Российской Федерации об административных правонарушениях",
        "Глава 3. Административное наказание",
        "Статья 3.5. Административный штраф",
        "Раздел I. Общая часть\nГлава 3. Административное наказание",
    ],
)
def test_navigation_is_not_evidence(text):
    assert structural_only(text, text)


@pytest.mark.parametrize(
    "text",
    [
        "Статья 3.5. Административный штраф является денежным взысканием. Синтетический тест.",
        "Неустойка составляет 17 рублей.",
        "Срок оплаты — 17 дней.",
        "Статья 1. Тест\nЕсли поставка просрочена, платёж откладывается.",
    ],
)
def test_short_substantive_text_is_preserved(text):
    assert not structural_only(text, text)


def test_independent_question_does_not_inherit_previous_topic():
    history = [{"role": "user", "content": "Расскажи за что можно получить штраф"}]
    question = "Что такое административный штраф по КоАП РФ?"
    assert retrieval_query(question, history) == question
    assert query_terms(question) == ["административн", "штраф"]
    assert "штраф" in retrieval_query("А если оплатить позже?", history)
    assert article_key("Статья 3.5. Административный штраф") == "3.5"
    assert article_key("Глава 3. Общие положения") is None


def test_strict_monetary_threshold_matches_russian_word_forms_and_ranges():
    from legal_workspace.retrieval.evidence import matches_money, numeric_constraint

    threshold = numeric_constraint("Перечисли штрафы больше 10 000 рублей")
    assert threshold == ("больше", 10_000)
    assert matches_money("наложение штрафа в размере сорока пяти тысяч рублей", threshold)
    assert matches_money("штраф от пяти тысяч до двадцати тысяч рублей", threshold)
    assert not matches_money("штраф от пяти тысяч до десяти тысяч рублей", threshold)
    assert not matches_money("штраф 10 000 рублей", threshold)
    assert not matches_money("штраф 1 500 рублей", threshold)


def test_sanction_paragraph_alone_does_not_identify_the_offence():
    from legal_workspace.retrieval.evidence import quotes_offence

    assert not quotes_offence(
        "влечет наложение административного штрафа на должностных лиц, "
        "ответственных за эксплуатацию транспортных средств, - от пятнадцати тысяч рублей"
    )
    assert quotes_offence(
        "3. Установка на транспортном средстве заведомо подложных государственных "
        "регистрационных знаков"
    )
