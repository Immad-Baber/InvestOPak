"""Integration & Unit Tests for PostgreSQL-backed Authentication (/api/auth/*)."""
from __future__ import annotations

import uuid
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from backend.auth import ensure_auth_schema, hash_password, verify_password
from backend.db import database
from backend.main import app


def test_password_hashing_round_trip():
    """Verify salted PBKDF2-HMAC-SHA256 hashing & constant-time verification."""
    h1 = hash_password("InvestOPak2026")
    h2 = hash_password("InvestOPak2026")
    assert h1 != h2  # Unique random salt per hash
    assert h1.startswith("pbkdf2_sha256$600000$")
    assert verify_password("InvestOPak2026", h1) is True
    assert verify_password("WrongPass123", h1) is False
    assert verify_password("InvestOPak2026", None) is False


@pytest.mark.skipif(not database.is_postgres_available(), reason="PostgreSQL not available")
def test_auth_full_lifecycle(monkeypatch):
    """End-to-end test: register -> duplicate 409 -> /me -> profile update -> logout -> revoked 401 -> login."""
    monkeypatch.delenv("RECAPTCHA_SITE_KEY", raising=False)
    monkeypatch.delenv("RECAPTCHA_SECRET_KEY", raising=False)
    assert ensure_auth_schema() is True

    test_email = f"pytest_auth_{uuid.uuid4().hex[:10]}@investopak.test"
    client = TestClient(app)

    try:
        # 1. Guest /me returns 401
        r_guest = client.get("/api/auth/me")
        assert r_guest.status_code == 401

        # 2. Weak password rejected (422)
        r_weak = client.post("/api/auth/register", json={
            "full_name": "Test User",
            "email": test_email,
            "password": "onlyletters",
            "investor_profile": "Retail Investor",
        })
        assert r_weak.status_code == 422

        # 3. Valid registration creates user in app.users + sets session cookie
        r_reg = client.post("/api/auth/register", json={
            "full_name": "Taha Test",
            "email": test_email,
            "password": "Password123",
            "investor_profile": "Quantitative Analyst / Fund Manager",
        })
        assert r_reg.status_code == 201, r_reg.text
        body = r_reg.json()
        assert body["authenticated"] is True
        assert body["user"]["email"] == test_email
        assert body["user"]["full_name"] == "Taha Test"
        assert body["user"]["initials"] == "TT"
        assert "investopak_session" in r_reg.cookies

        # 4. Duplicate email rejected with 409 Conflict
        r_dup = client.post("/api/auth/register", json={
            "full_name": "Duplicate User",
            "email": test_email.upper(),
            "password": "Password123",
        })
        assert r_dup.status_code == 409

        # 5. Authenticated /me succeeds via session cookie
        r_me = client.get("/api/auth/me")
        assert r_me.status_code == 200
        assert r_me.json()["user"]["email"] == test_email

        # 6. Profile update persists in PostgreSQL
        r_prof = client.put("/api/auth/profile", json={"full_name": "Taha Salam"})
        assert r_prof.status_code == 200
        assert r_prof.json()["user"]["full_name"] == "Taha Salam"

        # 7. Logout revokes session in app.user_sessions
        r_out = client.post("/api/auth/logout")
        assert r_out.status_code == 200
        assert r_out.json()["authenticated"] is False

        # 8. /me after logout returns 401
        assert client.get("/api/auth/me").status_code == 401

        # 9. Wrong password login returns 401
        r_bad = client.post("/api/auth/login", json={
            "email": test_email,
            "password": "WrongPassword99",
        })
        assert r_bad.status_code == 401

        # 10. Valid login succeeds and updates last_login_at
        r_login = client.post("/api/auth/login", json={
            "email": test_email,
            "password": "Password123",
            "remember_me": True,
        })
        assert r_login.status_code == 200
        assert r_login.json()["authenticated"] is True
        assert r_login.json()["user"]["full_name"] == "Taha Salam"
        assert r_login.json()["user"]["last_login_at"] is not None

        # 11. Authenticated password change via PUT /api/auth/profile
        r_wrong_cur = client.put("/api/auth/profile", json={
            "current_password": "WrongPassword99",
            "new_password": "ChangedPass456",
        })
        assert r_wrong_cur.status_code == 401

        r_chg = client.put("/api/auth/profile", json={
            "current_password": "Password123",
            "new_password": "ChangedPass456",
        })
        assert r_chg.status_code == 200

        # 12. Forgot password -> reset code -> reset password -> old session revoked -> login with new password
        r_fp_unknown = client.post("/api/auth/forgot-password", json={
            "email": "definitely_nonexistent_9999@investopak.test",
        })
        assert r_fp_unknown.status_code in (200, 404)

        r_fp = client.post("/api/auth/forgot-password", json={"email": test_email})
        assert r_fp.status_code == 200, r_fp.text
        fp_body = r_fp.json()
        assert fp_body["status"] == "ok"
        reset_code = fp_body.get("demo_reset_code")
        assert reset_code and len(reset_code) == 6

        # Wrong code rejected
        r_bad_code = client.post("/api/auth/reset-password", json={
            "email": test_email,
            "reset_code": "000000" if reset_code != "000000" else "999999",
            "new_password": "ResetPassword789",
        })
        assert r_bad_code.status_code == 400

        # Valid code succeeds & revokes active session
        r_reset = client.post("/api/auth/reset-password", json={
            "email": test_email,
            "reset_code": reset_code,
            "new_password": "ResetPassword789",
        })
        assert r_reset.status_code == 200, r_reset.text

        # Code cannot be reused
        r_reuse = client.post("/api/auth/reset-password", json={
            "email": test_email,
            "reset_code": reset_code,
            "new_password": "AnotherPass999",
        })
        assert r_reuse.status_code == 400

        # Old session was revoked
        assert client.get("/api/auth/me").status_code == 401

        # Old password rejected, new password accepted
        assert client.post("/api/auth/login", json={
            "email": test_email,
            "password": "ChangedPass456",
        }).status_code == 401

        r_new_login = client.post("/api/auth/login", json={
            "email": test_email,
            "password": "ResetPassword789",
        })
        assert r_new_login.status_code == 200
        assert r_new_login.json()["authenticated"] is True
    finally:
        # Clean up test user (CASCADE removes user_sessions + investment_preferences)
        if database.engine is not None:
            with database.engine.begin() as conn:
                conn.execute(text("DELETE FROM app.users WHERE LOWER(email) = :email"), {"email": test_email})


@pytest.mark.skipif(not database.is_postgres_available(), reason="PostgreSQL not available")
def test_login_recaptcha_enforcement(monkeypatch):
    """Verify /api/auth/config and server-side reCAPTCHA enforcement on /api/auth/login."""
    import httpx

    monkeypatch.setenv("RECAPTCHA_SITE_KEY", "test_site_key_123")
    monkeypatch.setenv("RECAPTCHA_SECRET_KEY", "test_secret_key_456")
    client = TestClient(app)

    # 1. Public config exposes site key (never secret key)
    r_cfg = client.get("/api/auth/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert cfg["recaptcha_enabled"] is True
    assert cfg["recaptcha_site_key"] == "test_site_key_123"
    assert "test_secret_key_456" not in r_cfg.text

    # 2. Missing recaptcha_token rejected with 400
    r_missing = client.post("/api/auth/login", json={
        "email": "someone@example.com",
        "password": "Password123",
    })
    assert r_missing.status_code == 400

    # 3. Failed Google verification rejected with 400
    class _FakeResp:
        def __init__(self, payload):
            self._payload = payload
        def json(self):
            return self._payload

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp({"success": False, "error-codes": ["invalid-input-response"]}))
    r_bad = client.post("/api/auth/login", json={
        "email": "someone@example.com",
        "password": "Password123",
        "recaptcha_token": "bad_token",
    })
    assert r_bad.status_code == 400

    # 4. Successful Google verification passes reCAPTCHA check and reaches credential lookup (401 for nonexistent user)
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp({"success": True}))
    r_ok_cap = client.post("/api/auth/login", json={
        "email": "nonexistent_recaptcha_test@investopak.test",
        "password": "Password123",
        "recaptcha_token": "valid_token",
    })
    assert r_ok_cap.status_code == 401
