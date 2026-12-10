import json

import pytest

from papermind.parser import TextChunk
from papermind.query_references import generate_question_references


def _chunk(chunk_id: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        text=text,
        page_num=chunk_id + 1,
        section_name="Results",
        char_count=len(text),
    )


def test_generated_questions_align_with_source_chunks(monkeypatch):
    chunks = [
        _chunk(0, "The method uses contrastive learning."),
        _chunk(1, "Accuracy improved."),
    ]
    monkeypatch.setattr(
        "papermind.query_references._complete",
        lambda *_args: json.dumps(
            {
                "references": [
                    {"chunk": 1, "questions": ["  What improved?  ", "What improved?"]},
                    {"chunk": 0, "questions": ["How does the method learn?", 4]},
                    {"chunk": 9, "questions": ["Ignore invalid ids"]},
                ]
            }
        ),
    )

    references = generate_question_references(chunks, provider="ollama")

    assert references == [["How does the method learn?"], ["What improved?"]]


def test_question_reference_generation_requires_explicit_model_provider():
    with pytest.raises(ValueError, match="OpenAI or Ollama"):
        generate_question_references([_chunk(0, "Example text")], provider="offline")


def test_openai_question_references_require_api_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        generate_question_references([_chunk(0, "Example text")], provider="openai")


def test_invalid_model_json_fails_clearly(monkeypatch):
    monkeypatch.setattr(
        "papermind.query_references._complete", lambda *_args: "not json"
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        generate_question_references([_chunk(0, "Example text")], provider="ollama")
