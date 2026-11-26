"""Recycling assistant page: retrieval-augmented chat over the local guide."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app import components
from src.config import CLASS_NAMES
from src.recycling_assistant import (
    RecyclingAssistant,
    RecyclingAssistantError,
    get_recycling_assistant,
)

_MESSAGES_KEY = "rag_messages"
_PENDING_KEY = "rag_pending"

_WELCOME = (
    "Ask me about preparing or disposing of a waste item. I answer from the "
    "project's local recycling guide and cite the sections I used. I cannot "
    "see your image here, so select the predicted class if it helps. Local "
    "rules differ, so always confirm with your municipality."
)


def _initial_message() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": _WELCOME,
        "sources": [],
        "warning": None,
        "used_llm": False,
        "retrieval": "",
        "backend": "",
    }


def _queue_example(question: str) -> None:
    st.session_state[_PENDING_KEY] = question


def _process(
    prompt: str,
    assistant: RecyclingAssistant,
    class_name: str | None,
    top_k: int,
) -> None:
    messages = st.session_state.setdefault(_MESSAGES_KEY, [_initial_message()])
    messages.append(
        {
            "role": "user",
            "content": prompt,
            "sources": [],
            "warning": None,
            "used_llm": False,
            "retrieval": "",
            "backend": "",
        }
    )
    try:
        answer = assistant.answer(
            prompt,
            predicted_class=class_name,
            top_k=top_k,
        )
    except RecyclingAssistantError as error:
        messages.append(
            {
                "role": "assistant",
                "content": f"I could not retrieve guidance: {error}",
                "sources": [],
                "warning": None,
                "used_llm": False,
                "retrieval": "",
                "backend": "",
            }
        )
        return

    payload = answer.to_dict()
    messages.append(
        {
            "role": "assistant",
            "content": payload["answer"],
            "sources": payload["sources"],
            "warning": payload["warning"],
            "used_llm": payload["used_llm"],
            "retrieval": payload["retrieval"],
            "backend": payload["backend"],
        }
    )


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        sources = message.get("sources") or []
        if sources:
            with st.expander(f"Sources from the local guide ({len(sources)})"):
                for source in sources:
                    title = str(source.get("section", "Guide"))
                    text = str(source.get("text", "")).strip()
                    if text.startswith("## "):
                        text = text.split("\n", 1)[-1].strip()
                    st.markdown(
                        f'<div class="ev-source">'
                        f'<div class="ev-source-title">{title}</div>'
                        f"{text}</div>",
                        unsafe_allow_html=True,
                    )
                st.caption(
                    "Retrieved with "
                    f"{message.get('retrieval') or 'keyword search'}. "
                    "Answers are limited to this local guide."
                )

        if message.get("warning"):
            st.caption(f"⚠️ {message['warning']}")

        if message["role"] == "assistant" and message.get("content"):
            mode = (
                "language model"
                if message.get("used_llm")
                else "guide-only extractive answer"
            )
            st.caption(f"Mode: {mode}")


def render() -> None:
    components.hero(
        "Recycling assistant",
        "A retrieval-augmented assistant that searches the project's curated "
        "recycling guide before answering. It cites its sources and refuses to "
        "invent local regulations.",
        pill="Stage 7 · LangChain RAG",
    )

    try:
        with st.spinner("Loading the local knowledge base..."):
            assistant = get_recycling_assistant()
    except RecyclingAssistantError as error:
        st.error(f"The recycling assistant is unavailable: {error}")
        components.disclaimer()
        return

    st.caption(
        "Retrieval: "
        f"`{getattr(assistant.retriever, 'name', 'unknown')}` · "
        + (
            "Language model: configured"
            if assistant.llm is not None
            else "Guide-only mode (no HF_TOKEN, answers are extracted from the guide)"
        )
    )

    controls = st.columns([1.2, 1.2, 1])
    with controls[0]:
        selected = st.selectbox(
            "Focus class (optional)",
            options=["Not sure"] + list(CLASS_NAMES),
            help="Adds the matching guide section to the retrieved context.",
        )
    with controls[1]:
        top_k = st.slider(
            "Guide sections to retrieve",
            min_value=1,
            max_value=5,
            value=3,
        )
    with controls[2]:
        st.write("")
        st.write("")
        if st.button("Clear conversation", width="stretch"):
            st.session_state[_MESSAGES_KEY] = [_initial_message()]
            st.rerun()

    class_name = None if selected == "Not sure" else selected
    messages = st.session_state.setdefault(_MESSAGES_KEY, [_initial_message()])

    st.markdown("**Try an example**")
    examples = [
        "Can I recycle a greasy pizza box?",
        "Where do I take old batteries?",
        "Are plastic bags accepted in the bin?",
    ]
    example_columns = st.columns(len(examples))
    for column, question in zip(example_columns, examples):
        with column:
            st.button(
                question,
                key=f"example_{question}",
                on_click=_queue_example,
                args=(question,),
                width="stretch",
            )

    pending = st.session_state.pop(_PENDING_KEY, None)
    if pending:
        _process(pending, assistant, class_name, top_k)

    prompt = st.chat_input("Ask about a waste item...")
    if prompt:
        _process(prompt, assistant, class_name, top_k)

    for message in messages:
        _render_message(message)

    if assistant.llm_error:
        with st.expander("Why is the language model unavailable?"):
            st.caption(assistant.llm_error)

    if assistant.retrieval_error:
        with st.expander("Retrieval fallback"):
            st.caption(assistant.retrieval_error)

    components.disclaimer()
