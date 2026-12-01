"""Answer generation: retries, safe fallback, and follow-up rewriting."""

import json

import httpx
import pytest
from groq import APIConnectionError

from app.exceptions.custom_exceptions import LLMServiceUnavailableError
from app.generation.answer import (
    ABSTENTION,
    condense_question,
    generate_answer,
)

CONTEXT = [
    "[Source: handbook.pdf, chunk: 3]\nEmployees receive 20 days of leave."
]


def good():
    return json.dumps({
        "answer": "Employees receive 20 days of leave.",
        "citations": [{"source": "handbook.pdf", "chunk_index": 3}],
        "is_answerable": True,
    })


def fabricated():
    return json.dumps({
        "answer": "Employees receive 30 days.",
        "citations": [{"source": "made-up.pdf", "chunk_index": 1}],
        "is_answerable": True,
    })


class TestStrictMode:
    """The default is unchanged, so evaluation scripts still see errors."""

    def test_valid_answer_passes(self, groq):
        groq.answer_outputs = [good()]
        result = generate_answer("How many days?", CONTEXT, groq)
        assert result.is_answerable and result.citations[0].chunk_index == 3

    def test_invalid_json_raises(self, groq):
        groq.answer_outputs = ["not json"]
        with pytest.raises(RuntimeError):
            generate_answer("q", CONTEXT, groq)

    def test_fabricated_citation_raises(self, groq):
        groq.answer_outputs = [fabricated()]
        with pytest.raises(RuntimeError, match="Citation validation failed"):
            generate_answer("q", CONTEXT, groq)

    def test_reworded_abstention_raises(self, groq):
        groq.answer_outputs = [json.dumps({
            "answer": "Sorry, I cannot tell.",
            "citations": [], "is_answerable": False,
        })]
        with pytest.raises(RuntimeError, match="exact abstention"):
            generate_answer("q", CONTEXT, groq)

    def test_makes_a_single_call_by_default(self, groq):
        groq.answer_outputs = ["not json", good()]
        with pytest.raises(RuntimeError):
            generate_answer("q", CONTEXT, groq)
        assert len(groq.calls) == 1


class TestResilientMode:
    """What the API uses: retry once, then abstain instead of erroring."""

    def kwargs(self):
        return {"max_attempts": 2, "fallback_to_abstention": True}

    def test_recovers_on_second_attempt(self, groq):
        groq.answer_outputs = ["not json", good()]
        result = generate_answer("q", CONTEXT, groq, **self.kwargs())
        assert result.is_answerable
        assert len(groq.calls) == 2

    def test_persistent_garbage_becomes_abstention(self, groq):
        groq.answer_outputs = ["not json", "still not json"]
        result = generate_answer("q", CONTEXT, groq, **self.kwargs())
        assert result.answer == ABSTENTION
        assert result.is_answerable is False and result.citations == []

    def test_fabricated_citation_never_reaches_the_user(self, groq):
        groq.answer_outputs = [fabricated(), fabricated()]
        result = generate_answer("q", CONTEXT, groq, **self.kwargs())
        assert result.is_answerable is False

    def test_reworded_abstention_is_canonicalised_without_retry(self, groq):
        groq.answer_outputs = [json.dumps({
            "answer": "Sorry, I cannot tell.",
            "citations": [], "is_answerable": False,
        })]
        result = generate_answer("q", CONTEXT, groq, **self.kwargs())
        assert result.answer == ABSTENTION
        assert len(groq.calls) == 1

    def test_provider_outage_is_not_swallowed(self, groq):
        def down(**_):
            raise APIConnectionError(
                request=httpx.Request("POST", "http://llm.invalid")
            )

        groq.chat.completions.create = down
        with pytest.raises(LLMServiceUnavailableError):
            generate_answer("q", CONTEXT, groq, **self.kwargs())


class TestCondenseQuestion:
    HISTORY = [
        {"role": "user", "content": "How many vacation days do employees get?"},
        {"role": "assistant", "content": "Employees get 20 days."},
    ]

    def test_no_history_means_no_llm_call(self, groq):
        assert condense_question("Anything?", [], groq) == "Anything?"
        assert groq.calls == []

    def test_follow_up_is_rewritten_using_history(self, groq):
        groq.rewrite_to = "How many vacation days do contractors get?"
        result = condense_question("What about contractors?", self.HISTORY, groq)

        assert result == "How many vacation days do contractors get?"
        prompt = groq.rewrite_calls[0]["messages"][0]["content"]
        assert "vacation days do employees get" in prompt
        assert "What about contractors?" in prompt

    def test_only_the_first_line_is_used_and_quotes_are_stripped(self, groq):
        groq.rewrite_to = '"What do contractors get?"\nHere is why: ...'
        assert (
            condense_question("And contractors?", self.HISTORY, groq)
            == "What do contractors get?"
        )

    def test_runaway_output_falls_back_to_the_original(self, groq):
        groq.rewrite_to = "x" * 5000
        assert condense_question("Original?", self.HISTORY, groq) == "Original?"

    def test_empty_output_falls_back_to_the_original(self, groq):
        groq.rewrite_to = "   "
        assert condense_question("Original?", self.HISTORY, groq) == "Original?"

    def test_llm_failure_falls_back_to_the_original(self, groq):
        def boom(**_):
            raise RuntimeError("provider exploded")

        groq.chat.completions.create = boom
        assert condense_question("Original?", self.HISTORY, groq) == "Original?"
