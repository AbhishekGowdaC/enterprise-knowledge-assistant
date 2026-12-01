"""The chat flow over HTTP: scoping, follow-ups, persistence, failures."""

import pytest

from app.exceptions.custom_exceptions import LLMServiceUnavailableError
from app.generation.answer import ABSTENTION

HANDBOOK = (
    "Vacation policy. Full time employees receive twenty five vacation days "
    "every year. Unused vacation days may be carried over for one quarter."
).encode()


def upload(env, account, name="handbook.txt", content=HANDBOOK):
    response = env.client.post(
        "/api/v1/documents/upload",
        headers=account.headers,
        files={"file": (name, content, "text/plain")},
    )
    assert response.status_code == 202, response.text
    return response.json()["id"]


def ask(env, account, question, conversation_id=None):
    return env.client.post(
        "/api/v1/chat",
        headers=account.headers,
        json={"question": question, "conversation_id": conversation_id},
    )


def messages(env, account, conversation_id):
    response = env.client.get(
        f"/api/v1/conversations/{conversation_id}/messages",
        headers=account.headers,
    )
    assert response.status_code == 200, response.text
    return response.json()


def conversations(env, account):
    return env.client.get("/api/v1/conversations", headers=account.headers).json()


class TestUploadedDocumentsAreAnswerable:
    """The original bug: uploads were indexed but chat could never find them."""

    def test_user_can_chat_about_their_upload(self, env, alice):
        upload(env, alice)

        body = ask(env, alice, "How many vacation days do employees receive?").json()

        assert body["is_answerable"] is True
        assert body["citations"][0]["source"] == "handbook.txt"
        assert "twenty five vacation days" in env.groq.answer_prompts[-1]

    def test_hybrid_mode_works_for_uploads_too(self, env, alice, make_retriever):
        env.app.state.retriever = make_retriever("hybrid")
        upload(env, alice)

        body = ask(env, alice, "vacation days carried over").json()

        assert body["is_answerable"] is True
        assert body["citations"][0]["source"] == "handbook.txt"

    def test_a_document_uploaded_mid_session_is_found_straight_away(
        self, env, alice, make_retriever
    ):
        env.app.state.retriever = make_retriever("hybrid")

        assert ask(env, alice, "vacation days").json()["is_answerable"] is False
        upload(env, alice)
        assert ask(env, alice, "vacation days").json()["is_answerable"] is True


class TestIsolation:
    def test_another_user_gets_no_answer_and_the_model_never_sees_the_text(
        self, env, alice, bob
    ):
        upload(env, alice)

        body = ask(env, bob, "How many vacation days do employees receive?").json()

        assert body["is_answerable"] is False
        assert body["answer"] == ABSTENTION
        assert body["citations"] == []
        # Retrieval found nothing, so the LLM was never even called.
        assert env.groq.answer_prompts == []

    def test_users_cannot_read_each_others_conversations(self, env, alice, bob):
        upload(env, alice)
        conversation_id = ask(env, alice, "vacation days").json()["conversation_id"]

        assert conversations(env, bob) == []
        assert env.client.get(
            f"/api/v1/conversations/{conversation_id}/messages", headers=bob.headers
        ).status_code == 404
        assert ask(env, bob, "hello", conversation_id).status_code == 404
        assert env.client.delete(
            f"/api/v1/conversations/{conversation_id}", headers=bob.headers
        ).status_code == 404

    def test_requires_authentication(self, env):
        response = env.client.post("/api/v1/chat", json={"question": "hi"})
        assert response.status_code in (401, 403)


class TestPersistence:
    def test_citations_survive_a_reload(self, env, alice):
        upload(env, alice)
        conversation_id = ask(env, alice, "vacation days").json()["conversation_id"]

        user_message, assistant_message = messages(env, alice, conversation_id)

        assert user_message["role"] == "user"
        assert user_message["citations"] is None
        assert assistant_message["role"] == "assistant"
        assert assistant_message["is_answerable"] is True
        assert assistant_message["citations"] == [
            {"source": "handbook.txt", "chunk_index": 0}
        ]

    def test_abstentions_are_saved_as_unanswerable(self, env, alice):
        conversation_id = ask(env, alice, "anything at all").json()["conversation_id"]

        assistant_message = messages(env, alice, conversation_id)[1]

        assert assistant_message["content"] == ABSTENTION
        assert assistant_message["is_answerable"] is False
        assert assistant_message["citations"] == []

    def test_a_failed_answer_leaves_no_trace(self, env, alice, monkeypatch):
        upload(env, alice)

        def outage(*args, **kwargs):
            raise LLMServiceUnavailableError("provider down")

        monkeypatch.setattr("app.api.routes.generate_answer", outage)

        assert ask(env, alice, "vacation days").status_code == 502
        # No orphaned conversation and no unanswered question.
        assert conversations(env, alice) == []

    def test_a_failed_follow_up_does_not_add_a_dangling_question(
        self, env, alice, monkeypatch
    ):
        upload(env, alice)
        conversation_id = ask(env, alice, "vacation days").json()["conversation_id"]

        monkeypatch.setattr(
            "app.api.routes.generate_answer",
            lambda *a, **k: (_ for _ in ()).throw(
                LLMServiceUnavailableError("provider down")
            ),
        )

        assert ask(env, alice, "and carry over?", conversation_id).status_code == 502
        assert len(messages(env, alice, conversation_id)) == 2

    def test_a_flaky_model_degrades_to_an_abstention_not_an_error(self, env, alice):
        upload(env, alice)
        env.groq.answer_outputs = ["garbage", "more garbage"]

        response = ask(env, alice, "vacation days")

        assert response.status_code == 200
        assert response.json()["answer"] == ABSTENTION


class TestFollowUps:
    def test_first_question_is_not_rewritten(self, env, alice):
        upload(env, alice)
        ask(env, alice, "vacation days")

        assert env.groq.rewrite_calls == []

    def test_follow_up_is_rewritten_before_retrieval(self, env, alice):
        upload(env, alice)
        first = ask(env, alice, "How many vacation days do employees receive?").json()

        env.groq.rewrite_to = "How many vacation days carried over quarter?"
        second = ask(
            env, alice, "And what can be carried over?", first["conversation_id"]
        )

        assert second.status_code == 200
        prompt = env.groq.rewrite_calls[0]["messages"][0]["content"]
        assert "How many vacation days do employees receive?" in prompt
        # The answer step received the standalone question...
        assert (
            "USER QUESTION:\nHow many vacation days carried over quarter?"
            in env.groq.answer_prompts[-1]
        )
        # ...but the conversation shows what the user actually typed.
        assert messages(env, alice, first["conversation_id"])[-2]["content"] == (
            "And what can be carried over?"
        )

    def test_follow_up_still_works_if_rewriting_fails(self, env, alice):
        upload(env, alice)
        first = ask(env, alice, "vacation days").json()

        original = env.groq.chat.completions.create

        def flaky(**kwargs):
            if not kwargs.get("response_format"):
                raise RuntimeError("rewrite provider down")
            return original(**kwargs)

        env.groq.chat.completions.create = flaky

        second = ask(env, alice, "vacation days carried over", first["conversation_id"])

        assert second.status_code == 200
        assert second.json()["is_answerable"] is True


@pytest.mark.parametrize("bad_body", [
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 2001},
    {"question": "ok", "conversation_id": 0},
    {"question": "ok", "unexpected": 1},
])
def test_invalid_requests_are_rejected(env, alice, bad_body):
    response = env.client.post("/api/v1/chat", headers=alice.headers, json=bad_body)
    assert response.status_code == 422
