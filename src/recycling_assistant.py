"""Stage 7: retrieval-augmented recycling guidance with LangChain.

The assistant retrieves sections from ``knowledge_base/recycling_guide.txt``
and answers questions using either a Hugging Face chat model or a deterministic
extractive fallback. The fallback keeps the application usable without a token
or an internet connection, and every answer cites the local guide.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from src.config import CLASS_NAMES, KNOWLEDGE_BASE_DIR, PROJECT_ROOT

KNOWLEDGE_BASE_PATH: Path = KNOWLEDGE_BASE_DIR / "recycling_guide.txt"
DEFAULT_LLM_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 3

# Maps a classifier label to the matching section title in the guide.
CLASS_SECTION_TITLES: dict[str, str] = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Trash and general waste",
}

LOCAL_RULES_DISCLAIMER = (
    "Recycling rules differ by municipality. Confirm this guidance with your "
    "local waste-management authority before disposing of the item."
)


class RecyclingAssistantError(RuntimeError):
    """Raised when the guide or a required component cannot be loaded."""


def _clean(value: str | None) -> str | None:
    cleaned = (value or "").strip()
    return cleaned or None


def _env_bool(name: str, default: bool) -> bool:
    value = _clean(os.getenv(name))
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    value = _clean(os.getenv(name))
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as error:
        raise RecyclingAssistantError(f"{name} must be a number.") from error
    if not minimum <= parsed <= maximum:
        raise RecyclingAssistantError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return parsed


def _env_int(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = _clean(os.getenv(name))
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise RecyclingAssistantError(f"{name} must be an integer.") from error
    if not minimum <= parsed <= maximum:
        raise RecyclingAssistantError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return parsed


@dataclass(frozen=True)
class RecyclingConfig:
    """Configuration for the RAG assistant, read from environment variables."""

    hf_token: str | None
    llm_model_id: str
    embedding_model_id: str
    provider: str
    use_llm: bool
    allow_model_download: bool
    top_k: int
    timeout_seconds: float
    max_new_tokens: int
    temperature: float

    @classmethod
    def from_env(cls) -> "RecyclingConfig":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        return cls(
            hf_token=_clean(os.getenv("HF_TOKEN"))
            or _clean(os.getenv("HUGGINGFACEHUB_API_TOKEN")),
            llm_model_id=_clean(os.getenv("LLM_MODEL_ID"))
            or DEFAULT_LLM_MODEL_ID,
            embedding_model_id=_clean(os.getenv("EMBEDDING_MODEL_ID"))
            or DEFAULT_EMBEDDING_MODEL_ID,
            provider=_clean(os.getenv("RECYCLING_RAG_PROVIDER")) or "auto",
            use_llm=_env_bool("RECYCLING_RAG_USE_LLM", True),
            allow_model_download=_env_bool(
                "RECYCLING_RAG_ALLOW_MODEL_DOWNLOAD", True
            ),
            top_k=_env_int("RECYCLING_RAG_TOP_K", DEFAULT_TOP_K, 1, 8),
            timeout_seconds=_env_float(
                "RECYCLING_RAG_TIMEOUT_SECONDS", 60.0, 1.0, 600.0
            ),
            max_new_tokens=_env_int(
                "RECYCLING_RAG_MAX_NEW_TOKENS", 350, 32, 2048
            ),
            temperature=_env_float("RECYCLING_RAG_TEMPERATURE", 0.2, 0.0, 2.0),
        )


@dataclass(frozen=True)
class GuideSection:
    """One retrievable section of the local recycling guide."""

    chunk_id: str
    title: str
    text: str

    @property
    def body(self) -> str:
        """Section text without the heading line."""
        lines = self.text.splitlines()
        if lines and lines[0].startswith("## "):
            return "\n".join(lines[1:]).strip()
        return self.text.strip()


@dataclass(frozen=True)
class RetrievedChunk:
    """A guide section returned by the retriever."""

    chunk_id: str
    section: str
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "section": self.section,
            "text": self.text,
            "score": round(self.score, 6),
        }


@dataclass(frozen=True)
class RecyclingAnswer:
    """Structured answer returned by the recycling assistant."""

    question: str
    answer: str
    predicted_class: str | None
    sources: tuple[RetrievedChunk, ...]
    backend: str
    retrieval: str
    used_llm: bool
    warning: str | None
    error: str | None
    latency_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "predicted_class": self.predicted_class,
            "sources": [source.to_dict() for source in self.sources],
            "backend": self.backend,
            "retrieval": self.retrieval,
            "used_llm": self.used_llm,
            "warning": self.warning,
            "error": self.error,
            "latency_seconds": round(self.latency_seconds, 3),
        }


class Retriever(Protocol):
    """Minimal retrieval interface used by the assistant."""

    name: str

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        class_name: str | None = None,
    ) -> list[RetrievedChunk]: ...


class LLMBackend(Protocol):
    """Minimal chat-model interface used by the assistant."""

    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "section"


def load_guide_sections(
    path: str | Path = KNOWLEDGE_BASE_PATH,
) -> tuple[GuideSection, ...]:
    """Parse the recycling guide into sections split on '## ' headings."""
    guide_path = Path(path)
    if not guide_path.exists():
        raise RecyclingAssistantError(
            f"Recycling guide not found: {guide_path}"
        )
    try:
        raw_text = guide_path.read_text(encoding="utf-8")
    except OSError as error:
        raise RecyclingAssistantError(
            f"Could not read the recycling guide: {error}"
        ) from error

    if not raw_text.strip():
        raise RecyclingAssistantError(
            f"Recycling guide is empty: {guide_path}"
        )

    sections: list[GuideSection] = []
    current_title = "Overview"
    current_lines: list[str] = []
    used_ids: set[str] = set()

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        title = current_title
        chunk_id = _slugify(title)
        suffix = 2
        while chunk_id in used_ids:
            chunk_id = f"{_slugify(title)}-{suffix}"
            suffix += 1
        used_ids.add(chunk_id)
        sections.append(
            GuideSection(
                chunk_id=chunk_id,
                title=title,
                text=f"## {title}\n\n{body}",
            )
        )

    for line in raw_text.splitlines():
        if line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()

    if not sections:
        raise RecyclingAssistantError(
            f"No sections could be parsed from {guide_path}."
        )
    return tuple(sections)


def extract_bullets(text: str, limit: int = 6) -> tuple[str, ...]:
    """Return the leading bullet points of a guide section.

    Bullets in the guide wrap across lines, so continuation lines are joined
    until the next bullet, heading, or blank line.
    """
    bullets: list[str] = []
    current: str | None = None

    def flush() -> None:
        nonlocal current
        if current:
            cleaned = re.sub(r"\s+", " ", current).strip()
            if cleaned and cleaned not in bullets and len(bullets) < limit:
                bullets.append(cleaned)
        current = None

    for line in text.splitlines():
        if line.startswith("- "):
            flush()
            current = line[2:].strip()
        elif current is not None and line.strip() and line.startswith((" ", "\t")):
            current = f"{current} {line.strip()}"
        else:
            flush()
    flush()
    return tuple(bullets)


class TfidfRetriever:
    """Deterministic keyword retriever used when embeddings are unavailable."""

    name = "tfidf-keywords"

    # Curated hints keep the offline fallback useful for safety topics that
    # share vocabulary with several short sections.
    _SECTION_HINTS: dict[str, tuple[str, ...]] = {
        "special handling": (
            "batter",
            "battery",
            "electronic",
            "e-waste",
            "hazard",
            "chemical",
            "paint",
            "medicine",
            "bulb",
            "syringe",
            "textile",
            "aerosol",
        ),
        "contamination": (
            "grease",
            "greasy",
            "contaminat",
            "pizza",
            "dirty",
            "wet",
            "food",
        ),
    }

    def __init__(self, sections: tuple[GuideSection, ...]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        if not sections:
            raise RecyclingAssistantError("No guide sections to index.")
        self.sections = sections
        self._cosine_similarity = cosine_similarity
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(
            [section.text for section in sections]
        )

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        class_name: str | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            query = "recycling guidance"
        query_vector = self.vectorizer.transform([query])
        scores = self._cosine_similarity(query_vector, self.matrix).ravel()

        ranked = list(range(len(self.sections)))
        if class_name:
            target_title = CLASS_SECTION_TITLES.get(class_name, "").lower()
            for index in ranked:
                title = self.sections[index].title.lower()
                if target_title and title == target_title:
                    scores[index] += 0.2
                elif class_name in title:
                    scores[index] += 0.1

        query_lower = query.lower()
        for index in ranked:
            title = self.sections[index].title.lower()
            for hint, keywords in self._SECTION_HINTS.items():
                if hint in title and any(
                    keyword in query_lower for keyword in keywords
                ):
                    scores[index] += 0.15

        ranked.sort(key=lambda index: scores[index], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=self.sections[index].chunk_id,
                section=self.sections[index].title,
                text=self.sections[index].text,
                score=float(scores[index]),
            )
            for index in ranked[: max(1, min(top_k, len(ranked)))]
        ]


class EmbeddingRetriever:
    """LangChain FAISS retriever backed by Sentence Transformers."""

    name = "faiss-embeddings"

    def __init__(
        self,
        sections: tuple[GuideSection, ...],
        embedding_model_id: str,
        allow_download: bool,
    ) -> None:
        if not sections:
            raise RecyclingAssistantError("No guide sections to index.")
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_core.documents import Document
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as error:
            raise RecyclingAssistantError(
                "LangChain embedding support is not installed. Run "
                "pip install -r requirements.txt."
            ) from error

        if not allow_download:
            model_kwargs = {"local_files_only": True}
        else:
            model_kwargs = {}

        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model_id,
                model_kwargs=model_kwargs,
                encode_kwargs={"normalize_embeddings": True},
            )
            documents = [
                Document(
                    page_content=section.text,
                    metadata={
                        "chunk_id": section.chunk_id,
                        "section": section.title,
                    },
                )
                for section in sections
            ]
            self.store = FAISS.from_documents(documents, embeddings)
        except Exception as error:
            raise RecyclingAssistantError(
                f"Could not build the embedding index: {error}"
            ) from error

        self.embedding_model_id = embedding_model_id

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        class_name: str | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            query = "recycling guidance"
        bounded_k = max(1, min(top_k, 8))
        try:
            pairs = self.store.similarity_search_with_score(
                query,
                k=max(bounded_k * 2, 4),
            )
        except Exception as error:
            raise RecyclingAssistantError(
                f"Embedding search failed: {error}"
            ) from error

        results: list[RetrievedChunk] = []
        for document, distance in pairs:
            section = str(document.metadata.get("section", "Guide"))
            # Embeddings are normalized, so squared L2 distance d satisfies
            # d = 2 - 2*cosine. Convert back to a bounded cosine similarity.
            similarity = max(-1.0, min(1.0, 1.0 - float(distance) / 2.0))
            adjusted = similarity
            if class_name:
                target_title = CLASS_SECTION_TITLES.get(class_name, "").lower()
                if target_title and section.lower() == target_title:
                    adjusted += 0.2
            results.append(
                RetrievedChunk(
                    chunk_id=str(document.metadata.get("chunk_id", "")),
                    section=section,
                    text=document.page_content,
                    score=adjusted,
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:bounded_k]


class HuggingFaceChatModel:
    """Chat completions through the Hugging Face Inference API."""

    name = "huggingface-llm"

    def __init__(
        self,
        model_id: str,
        token: str | None,
        provider: str,
        timeout_seconds: float,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        if not token:
            raise RecyclingAssistantError(
                "HF_TOKEN is not set, so the language-model backend is "
                "unavailable."
            )
        if not model_id:
            raise RecyclingAssistantError("LLM_MODEL_ID is empty.")
        try:
            from huggingface_hub import InferenceClient
        except ImportError as error:
            raise RecyclingAssistantError(
                "huggingface_hub is not installed. Run "
                "pip install -r requirements.txt."
            ) from error

        try:
            self.client = InferenceClient(
                model=model_id,
                provider=provider or "auto",
                token=token,
                timeout=timeout_seconds,
            )
        except Exception as error:
            raise RecyclingAssistantError(
                f"Could not create the Hugging Face chat client: {error}"
            ) from error

        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self.client.chat_completion(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=0.9,
            )
        except Exception as error:
            raise RecyclingAssistantError(
                f"Language-model request failed: {error}"
            ) from error

        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        if not choices:
            raise RecyclingAssistantError(
                "Language model returned an empty response."
            )
        first = choices[0]
        message = getattr(first, "message", None)
        if message is None and isinstance(first, dict):
            message = first.get("message", {})
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        text = (content or "").strip()
        if not text:
            raise RecyclingAssistantError(
                "Language model returned an empty response."
            )
        return text


SYSTEM_PROMPT = (
    "You are the recycling assistant inside EcoVision AI, a waste-classification "
    "student project. Answer using ONLY the numbered context sections supplied "
    "by the user. Cite sections like [Plastic]. Do not invent local laws, "
    "collection days, fees, or addresses. If the context does not cover the "
    "question, say what is missing and recommend checking the local "
    "municipality. Never guarantee that an item is recyclable. Keep the answer "
    "under 120 words and use short sentences."
)


def build_context(chunks: tuple[RetrievedChunk, ...]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{index}] {chunk.section}\n{chunk.text}")
    return "\n\n".join(blocks)


class RecyclingAssistant:
    """Retrieve local guidance and answer recycling questions."""

    def __init__(
        self,
        config: RecyclingConfig | None = None,
        retriever: Retriever | None = None,
        llm: LLMBackend | None = None,
        sections: tuple[GuideSection, ...] | None = None,
    ) -> None:
        self.config = config or RecyclingConfig.from_env()
        self.sections = sections or load_guide_sections()
        self.retrieval_error: str | None = None
        self.llm_error: str | None = None

        if retriever is None:
            retriever = self._create_retriever()
        self.retriever = retriever

        if llm is None and self.config.use_llm:
            try:
                llm = HuggingFaceChatModel(
                    model_id=self.config.llm_model_id,
                    token=self.config.hf_token,
                    provider=self.config.provider,
                    timeout_seconds=self.config.timeout_seconds,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                )
            except RecyclingAssistantError as error:
                self.llm_error = str(error)
        self.llm = llm
        self.backend_name = getattr(llm, "name", "extractive-guide")

    def _create_retriever(self) -> Retriever:
        try:
            return EmbeddingRetriever(
                sections=self.sections,
                embedding_model_id=self.config.embedding_model_id,
                allow_download=self.config.allow_model_download,
            )
        except RecyclingAssistantError as error:
            self.retrieval_error = str(error)
            return TfidfRetriever(self.sections)

    def _find_section(self, title: str) -> GuideSection | None:
        target = title.strip().lower()
        for section in self.sections:
            if section.title.strip().lower() == target:
                return section
        return None

    def guidance_for_class(self, class_name: str) -> tuple[str, ...]:
        """Return the guide bullet points for a classifier label."""
        if class_name not in CLASS_SECTION_TITLES:
            raise RecyclingAssistantError(
                f"Unknown class '{class_name}'. Expected one of: "
                f"{', '.join(CLASS_NAMES)}."
            )
        section = self._find_section(CLASS_SECTION_TITLES[class_name])
        if section is None:
            return ()
        return extract_bullets(section.body, limit=6)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        class_name: str | None = None,
    ) -> tuple[RetrievedChunk, ...]:
        """Retrieve the most relevant guide sections for a query."""
        bounded_k = top_k or self.config.top_k
        chunks = self.retriever.search(
            query,
            top_k=bounded_k,
            class_name=class_name,
        )
        if class_name:
            section = self._find_section(
                CLASS_SECTION_TITLES.get(class_name, "")
            )
            if section is not None and all(
                chunk.chunk_id != section.chunk_id for chunk in chunks
            ):
                chunks = [
                    RetrievedChunk(
                        chunk_id=section.chunk_id,
                        section=section.title,
                        text=section.text,
                        score=0.0,
                    )
                ] + chunks
                chunks = chunks[:bounded_k]
        return tuple(chunks)

    def answer(
        self,
        question: str,
        predicted_class: str | None = None,
        top_k: int | None = None,
    ) -> RecyclingAnswer:
        """Answer a recycling question using retrieved local context."""
        started = time.perf_counter()
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            cleaned_question = "How should I recycle this item?"

        if predicted_class is not None and predicted_class not in CLASS_NAMES:
            raise RecyclingAssistantError(
                f"Unknown class '{predicted_class}'. Expected one of: "
                f"{', '.join(CLASS_NAMES)}."
            )

        query = cleaned_question
        if predicted_class:
            query = f"{query} {predicted_class} recycling preparation"

        warnings: list[str] = []
        try:
            chunks = self.search(
                query,
                top_k=top_k,
                class_name=predicted_class,
            )
        except Exception as error:
            raise RecyclingAssistantError(
                f"Could not retrieve recycling guidance: {error}"
            ) from error

        if self.retrieval_error:
            warnings.append(
                "Embedding search was unavailable, so keyword retrieval was "
                "used instead."
            )

        answer_text: str | None = None
        error_text: str | None = None
        used_llm = False

        if self.llm is not None:
            user_prompt = (
                f"Question: {cleaned_question}\n"
                f"Classifier label: {predicted_class or 'not provided'}\n\n"
                f"Context sections:\n{build_context(chunks)}"
            )
            try:
                answer_text = self.llm.generate(SYSTEM_PROMPT, user_prompt)
                used_llm = True
            except Exception as error:
                error_text = str(error)
                warnings.append(
                    "The language model could not answer, so guidance was "
                    "extracted directly from the local guide."
                )
        else:
            if self.llm_error:
                warnings.append(
                    "No language model is configured; guidance was extracted "
                    "directly from the local guide."
                )
                error_text = self.llm_error

        if not answer_text:
            answer_text = self._extractive_answer(
                cleaned_question,
                predicted_class,
                chunks,
            )

        if not chunks:
            warnings.append(
                "No guide section matched the question; check the local "
                "municipality for authoritative rules."
            )

        return RecyclingAnswer(
            question=cleaned_question,
            answer=answer_text.strip(),
            predicted_class=predicted_class,
            sources=chunks,
            backend=self.backend_name if used_llm else "extractive-guide",
            retrieval=getattr(self.retriever, "name", "unknown"),
            used_llm=used_llm,
            warning=" ".join(warnings) if warnings else None,
            error=error_text,
            latency_seconds=time.perf_counter() - started,
        )

    def _extractive_answer(
        self,
        question: str,
        predicted_class: str | None,
        chunks: tuple[RetrievedChunk, ...],
    ) -> str:
        parts: list[str] = []
        seen_bullets: set[str] = set()
        class_section_used = False
        if predicted_class:
            steps = self.guidance_for_class(predicted_class)
            if steps:
                parts.append(
                    f"General guidance for {predicted_class}, taken from the "
                    "local recycling guide:"
                )
                parts.extend(f"- {step}" for step in steps[:5])
                seen_bullets.update(steps[:5])
                class_section_used = True

        question_terms = {
            term
            for term in re.findall(r"[a-z]{4,}", question.lower())
            if term not in {"what", "when", "where", "should", "could", "would",
                            "this", "that", "with", "have", "does", "item"}
        }
        relevant = [
            chunk
            for chunk in chunks
            if question_terms
            and question_terms.intersection(
                set(re.findall(r"[a-z]{4,}", chunk.text.lower()))
            )
        ]
        if not relevant:
            relevant = list(chunks[:1])

        class_section = (
            CLASS_SECTION_TITLES.get(predicted_class, "").lower()
            if predicted_class
            else ""
        )
        for chunk in relevant[:1]:
            if class_section_used and chunk.section.lower() == class_section:
                continue
            bullets = extract_bullets(chunk.text, limit=4)
            fresh = [bullet for bullet in bullets if bullet not in seen_bullets]
            if not fresh:
                continue
            parts.append(
                f"From the '{chunk.section}' section of the local guide:"
            )
            parts.extend(f"- {bullet}" for bullet in fresh)
            seen_bullets.update(fresh)

        if not parts:
            parts.append(
                "The local guide does not contain a specific answer to this "
                "question."
            )
        parts.append(LOCAL_RULES_DISCLAIMER)
        return "\n".join(parts)


@lru_cache(maxsize=1)
def get_recycling_assistant() -> RecyclingAssistant:
    """Return the process-wide cached recycling assistant."""
    return RecyclingAssistant()


def clear_recycling_assistant_cache() -> None:
    """Clear the cached assistant, mainly for tests or config changes."""
    get_recycling_assistant.cache_clear()


def print_answer(answer: RecyclingAnswer) -> None:
    print(f"Question: {answer.question}")
    if answer.predicted_class:
        print(f"Classifier label: {answer.predicted_class}")
    print(f"Backend: {answer.backend} (retrieval: {answer.retrieval})")
    print()
    print(answer.answer)
    print()
    print("Sources:")
    for source in answer.sources:
        print(
            f"  - {source.section} "
            f"(chunk {source.chunk_id}, score {source.score:.3f})"
        )
    if answer.warning:
        print(f"\nWarning: {answer.warning}")
    if answer.error:
        print(f"Note: {answer.error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask the EcoVision recycling assistant a question."
    )
    parser.add_argument("--query", help="Question to answer.")
    parser.add_argument(
        "--class",
        dest="class_name",
        choices=CLASS_NAMES,
        help="Classifier label to focus the guidance.",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--extractive",
        action="store_true",
        help="Skip the language model and answer from the guide only.",
    )
    parser.add_argument(
        "--sections",
        action="store_true",
        help="List the parsed knowledge-base sections and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the answer as JSON.",
    )
    args = parser.parse_args()

    if not args.sections and not args.query:
        parser.error("--query is required unless --sections is used.")
    if args.top_k is not None and not 1 <= args.top_k <= 8:
        parser.error("--top-k must be between 1 and 8.")
    return args


def main() -> int:
    args = parse_args()
    try:
        if args.sections:
            sections = load_guide_sections()
            print(f"Guide sections: {len(sections)}")
            for section in sections:
                print(f"  - {section.title} ({section.chunk_id})")
            return 0

        config = RecyclingConfig.from_env()
        if args.extractive:
            config = replace(config, use_llm=False)

        assistant = RecyclingAssistant(config=config)
        answer = assistant.answer(
            args.query,
            predicted_class=args.class_name,
            top_k=args.top_k,
        )
        if args.json:
            print(json.dumps(answer.to_dict(), indent=2))
        else:
            print_answer(answer)
        return 0
    except RecyclingAssistantError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
