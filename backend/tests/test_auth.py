"""Login throttling, timing parity and the basic auth round trip."""

import pytest

from app.api.auth import login_throttle
from app.core.rate_limit import FailureThrottle
from app.core.settings import LOGIN_MAX_FAILURES


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestFailureThrottle:
    def make(self):
        clock = Clock()
        return FailureThrottle(3, 60, clock=clock), clock

    def test_allows_attempts_until_the_limit(self):
        throttle, _ = self.make()
        for _ in range(2):
            throttle.record_failure("k")
        assert throttle.retry_after("k") == 0

    def test_blocks_at_the_limit_and_reports_a_wait(self):
        throttle, _ = self.make()
        for _ in range(3):
            throttle.record_failure("k")
        assert 1 <= throttle.retry_after("k") <= 61

    def test_unblocks_after_the_window(self):
        throttle, clock = self.make()
        for _ in range(3):
            throttle.record_failure("k")
        clock.advance(61)
        assert throttle.retry_after("k") == 0

    def test_keys_are_independent(self):
        throttle, _ = self.make()
        for _ in range(3):
            throttle.record_failure("a")
        assert throttle.retry_after("b") == 0

    def test_reset_clears_failures(self):
        throttle, _ = self.make()
        for _ in range(3):
            throttle.record_failure("k")
        throttle.reset("k")
        assert throttle.retry_after("k") == 0


class TestLoginEndpoint:
    def login(self, env, email, password):
        return env.client.post(
            "/api/v1/auth/login", json={"email": email, "password": password}
        )

    def test_correct_credentials_return_a_token(self, env, alice):
        response = self.login(env, alice.email, alice.password)
        assert response.status_code == 200
        assert response.json()["token_type"] == "bearer"

    def test_wrong_password_and_unknown_email_look_identical(self, env, alice):
        wrong = self.login(env, alice.email, "not-the-password")
        unknown = self.login(env, "nobody@mail.com", "whatever-password")

        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()

    def test_unknown_email_still_costs_a_password_check(
        self, env, alice, monkeypatch
    ):
        from app.core.security import DUMMY_PASSWORD_HASH

        calls = []
        real = __import__("app.api.auth", fromlist=["verify_password"]).verify_password

        def spy(plain, hashed):
            calls.append(hashed)
            return real(plain, hashed)

        monkeypatch.setattr("app.api.auth.verify_password", spy)
        self.login(env, "nobody@mail.com", "whatever-password")

        assert calls == [DUMMY_PASSWORD_HASH]

    def test_repeated_failures_lock_further_attempts(self, env, alice):
        for _ in range(LOGIN_MAX_FAILURES):
            assert self.login(env, alice.email, "wrong-password").status_code == 401

        # Even the right password is refused while locked.
        locked = self.login(env, alice.email, alice.password)

        assert locked.status_code == 429
        assert int(locked.headers["Retry-After"]) >= 1

    def test_failures_against_unknown_emails_are_throttled_too(self, env):
        for _ in range(LOGIN_MAX_FAILURES):
            self.login(env, "ghost@mail.com", "wrong-password")

        assert self.login(env, "ghost@mail.com", "wrong-password").status_code == 429

    def test_a_lockout_does_not_affect_other_accounts(self, env, alice, bob):
        for _ in range(LOGIN_MAX_FAILURES):
            self.login(env, alice.email, "wrong-password")

        assert self.login(env, bob.email, bob.password).status_code == 200

    def test_a_successful_login_resets_the_counter(self, env, alice):
        for _ in range(LOGIN_MAX_FAILURES - 1):
            self.login(env, alice.email, "wrong-password")

        assert self.login(env, alice.email, alice.password).status_code == 200

        for _ in range(LOGIN_MAX_FAILURES - 1):
            assert self.login(env, alice.email, "wrong-password").status_code == 401

    def test_me_requires_a_valid_token(self, env, alice):
        assert env.client.get("/api/v1/auth/me", headers=alice.headers).json()["email"] == alice.email
        assert env.client.get(
            "/api/v1/auth/me", headers={"Authorization": "Bearer forged.token.here"}
        ).status_code == 401
