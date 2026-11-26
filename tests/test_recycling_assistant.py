"""Tests for the Stage 7 retrieval-augmented recycling assistant."""

from __future__ import annotations

import pytest

from src.config import CLASS_NAMES
from src.recycling_assistant import (
    LOCAL_RULES_DISCLAIMER,
    RecyclingAssistant,
    RecyclingAssistantError,
    RecyclingConfig,
    TfidfRetriever,
    extract_bullets,
    load_guide_sections,
)


def make_config(**overrides) -> RecyclingConfig:
    values = dict(
        hf_token=None,
        llm_model_id="stub/llm",
        embedding_model_id="stub/embeddings",
        provider="auto",
        use_llm=False,
        allow_model_download=False,
        top_k=3,
        timeout_seconds=5.0,
        max_new_tokens=64,
        temperature=0.0,
    )
    values.update(overrides)
    return RecyclingConfig(**values)


@pytest.fixture(scope="module")
def sections():
    return load_guide_sections()


@pytest.fixture()
def assistant(sections) -> RecyclingAssistant:
    return RecyclingAssistant(
        config=make_config(),
        retriever=TfidfRetriever(sections),
        sections=sections,
    )


class StubLLM:
    name = "stub-llm"

    def __init__(self, text: str | None = None, error: Exception | None = None):
        self.text = text
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return self.text or ""


def test_guide_has_unique_sections(sections) -> None:
    assert len(sections) >= 10
    titles = [section.title for section in sections]
    assert "Cardboard" in titles
    assert "Plastic" in titles
    assert "Local rules disclaimer" in titles
    ids = [section.chunk_id for section in sections]
    assert len(ids) == len(set(ids))
    for section in sections:
        assert section.text.startswith("## ")


def test_bullets_join_wrapped_lines(sections) -> None:
    special = next(
        section
        for section in sections
        if section.title == "Items that need special handling"
    )
    bullets = extract_bullets(special.text)
    assert any("Batteries can cause fires" in bullet for bullet in bullets)
    assert any("battery drop-off" in bullet for bullet in bullets)
    assert all(not bullet.endswith(" Take") for bullet in bullets)


def test_tfidf_retrieval_finds_battery_guidance(sections) -> None:
    retriever = TfidfRetriever(sections)
    results = retriever.search("Where do I take old batteries?", top_k=3)
    assert results
    assert results[0].section == "Items that need special handling"
    assert "battery" in results[0].text.lower()


def test_class_guidance_is_available_for_every_class(assistant) -> None:
    for class_name in CLASS_NAMES:
        bullets = assistant.guidance_for_class(class_name)
        assert len(bullets) >= 3, class_name


def test_unknown_class_raises(assistant) -> None:
    with pytest.raises(RecyclingAssistantError, match="Unknown class"):
        assistant.guidance_for_class("compost")
    with pytest.raises(RecyclingAssistantError, match="Unknown class"):
        assistant.answer("What is this?", predicted_class="compost")


def test_extractive_answer_uses_class_section_and_disclaimer(assistant) -> None:
    answer = assistant.answer(
        "Can I recycle this jar?",
        predicted_class="glass",
    )

    assert answer.used_llm is False
    assert answer.backend == "extractive-guide"
    assert answer.retrieval == "tfidf-keywords"
    assert answer.sources
    assert answer.sources[0].section == "Glass"
    assert "Rinse bottles and jars" in answer.answer
    assert LOCAL_RULES_DISCLAIMER in answer.answer
    assert answer.latency_seconds >= 0.0


def test_stub_language_model_is_used_when_available(sections) -> None:
    llm = StubLLM("Rinse the jar and leave the lid off [Glass].")
    assistant = RecyclingAssistant(
        config=make_config(),
        retriever=TfidfRetriever(sections),
        llm=llm,
        sections=sections,
    )
    answer = assistant.answer("How do I recycle a jar?", predicted_class="glass")

    assert answer.used_llm is True
    assert answer.backend == "stub-llm"
    assert answer.answer == "Rinse the jar and leave the lid off [Glass]."
    assert len(llm.calls) == 1
    assert "Glass" in llm.calls[0][1]


def test_language_model_failure_falls_back_to_extraction(sections) -> None:
    llm = StubLLM(error=RuntimeError("provider timeout"))
    assistant = RecyclingAssistant(
        config=make_config(),
        retriever=TfidfRetriever(sections),
        llm=llm,
        sections=sections,
    )
    answer = assistant.answer("How do I recycle a can?", predicted_class="metal")

    assert answer.used_llm is False
    assert answer.error is not None
    assert "provider timeout" in answer.error
    assert answer.warning is not None
    assert "extracted directly" in answer.warning
    assert LOCAL_RULES_DISCLAIMER in answer.answer


def test_empty_question_gets_a_default(assistant) -> None:
    answer = assistant.answer("   ")
    assert answer.question == "How should I recycle this item?"
    assert answer.answer
    assert answer.sources


def test_search_returns_class_section_first(assistant) -> None:
    chunks = assistant.search("How do I prepare this?", class_name="plastic")
    assert chunks
    assert chunks[0].section == "Plastic"
