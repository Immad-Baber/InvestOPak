"""PostgreSQL-backed Authentication & Session Management for InvestOPak.

Implements secure local email/password registration, login, session persistence
(`app.user_sessions`), logout revocation, and profile updates on top of `app.users`.
Uses stdlib PBKDF2-HMAC-SHA256 (600,000 iterations) + SHA-256 hashed session tokens
stored in HttpOnly SameSite=Lax cookies (and optional Bearer header).
"""
from __future__ import annotations

import datetime
from email.message import EmailMessage
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import smtplib
from pathlib import Path
from typing import Any, Dict, Optional
import urllib.parse
import urllib.request

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from .db import database

logger = logging.getLogger("investopak.auth")

SESSION_COOKIE_NAME = "investopak_session"
SESSION_DAYS_DEFAULT = 7
SESSION_DAYS_REMEMBER = 30
RESET_TOKEN_TTL_MINUTES = 15
PBKDF2_ITERATIONS = 600_000
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

_SCHEMA_READY = False

auth_router = APIRouter(prefix="/api/auth", tags=["Authentication"])


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    investor_profile: str = Field(default="Retail Investor", max_length=60)
    remember_me: bool = Field(default=True)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = Field(default=False)
    recaptcha_token: Optional[str] = Field(default=None, max_length=4096)


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    investor_profile: Optional[str] = Field(default=None, max_length=60)
    current_password: Optional[str] = Field(default=None, max_length=128)
    new_password: Optional[str] = Field(default=None, min_length=8, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)


class ResetPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    reset_code: str = Field(..., min_length=4, max_length=64)
    new_password: str = Field(..., min_length=8, max_length=128)


# ---------------------------------------------------------------------------
# Cryptographic Helpers
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 and a 16-byte random salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: Optional[str]) -> bool:
    """Constant-time verification of a password against its PBKDF2 hash."""
    if not stored_hash or "$" not in stored_hash:
        return False
    try:
        algo, iter_s, salt_hex, dk_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _hash_reset_code(user_id: str, raw_code: str) -> str:
    clean = re.sub(r"[\s\-]+", "", raw_code or "").upper()
    return hashlib.sha256(f"reset:{user_id}:{clean}".encode("utf-8")).hexdigest()


def _send_reset_email_if_configured(to_email: str, full_name: str, reset_code: str) -> tuple[bool, Optional[str]]:
    """Send password reset OTP email via SMTP when SMTP_HOST is configured.

    Returns (sent_ok, error_message). If SMTP_HOST is not set, returns (False, None).
    Supports STARTTLS (port 587) and SSL/TLS (port 465).
    """
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    if not smtp_host:
        return False, None

    smtp_port = int(os.getenv("SMTP_PORT", "587").strip() or "587")
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASSWORD", "").strip()
    smtp_from = os.getenv("SMTP_FROM", smtp_user or "no-reply@investopak.local").strip()

    display_name = full_name or "Investor"
    msg = EmailMessage()
    msg["Subject"] = f"InvestOPak Password Reset OTP: {reset_code}"
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(
        f"Hi {display_name},\n\n"
        f"Your one-time InvestOPak password reset code (OTP) is: {reset_code}\n\n"
        f"This code expires in {RESET_TOKEN_TTL_MINUTES} minutes. "
        "If you did not request a password reset, you can safely ignore this email.\n\n"
        "— InvestOPak Quantitative Intelligence\n"
    )
    msg.add_alternative(
        f"""
        <div style="font-family: 'Segoe UI', Arial, sans-serif; max-width: 480px; margin: 0 auto; padding: 24px; background: #f8fafc; border-radius: 12px; border: 1px solid #e2e8f0;">
            <h2 style="margin: 0 0 8px; color: #0f172a;">Invest<span style="color: #2563eb;">OPak</span></h2>
            <p style="color: #475569; font-size: 14px; margin: 0 0 18px;">Hi {display_name}, use the one-time password (OTP) below to reset your account password:</p>
            <div style="background: #0f172a; color: #ffffff; font-size: 28px; font-weight: 800; letter-spacing: 8px; text-align: center; padding: 16px; border-radius: 10px; margin-bottom: 18px;">
                {reset_code}
            </div>
            <p style="color: #64748b; font-size: 12px; margin: 0;">This OTP expires in <strong>{RESET_TOKEN_TTL_MINUTES} minutes</strong>. Completing a password reset automatically signs out all prior sessions.</p>
        </div>
        """,
        subtype="html",
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=12) as server:
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=12) as server:
                server.ehlo()
                if smtp_port in (587, 25):
                    server.starttls()
                    server.ehlo()
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        logger.info("Password reset OTP email sent via SMTP to %s", to_email)
        return True, None
    except Exception as exc:
        logger.error("SMTP password reset email failed for %s: %s", to_email, exc)
        return False, str(exc)


def _get_recaptcha_keys() -> tuple[str, str]:
    site_key = os.getenv("RECAPTCHA_SITE_KEY", "").strip()
    secret_key = os.getenv("RECAPTCHA_SECRET_KEY", "").strip()
    return site_key, secret_key


def _verify_recaptcha_token(token: Optional[str], remote_ip: Optional[str] = None) -> None:
    """Verify a Google reCAPTCHA v2 token when RECAPTCHA_SITE_KEY and RECAPTCHA_SECRET_KEY are set."""
    site_key, secret_key = _get_recaptcha_keys()
    if not site_key or not secret_key:
        return

    cleaned = (token or "").strip()
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Please complete the \"I'm not a robot\" verification before signing in.",
        )

    form_data: Dict[str, str] = {"secret": secret_key, "response": cleaned}
    if remote_ip:
        form_data["remoteip"] = remote_ip

    try:
        try:
            import httpx
            res = httpx.post(
                "https://www.google.com/recaptcha/api/siteverify",
                data=form_data,
                timeout=8.0,
            )
            payload = res.json()
        except ImportError:
            encoded = urllib.parse.urlencode(form_data).encode("utf-8")
            req = urllib.request.Request(
                "https://www.google.com/recaptcha/api/siteverify",
                data=encoded,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        logger.error("reCAPTCHA verification request failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Could not verify reCAPTCHA with Google right now. Please try again.",
        )

    if not payload.get("success"):
        logger.warning("reCAPTCHA verification rejected: %s", payload.get("error-codes"))
        raise HTTPException(
            status_code=400,
            detail="reCAPTCHA verification failed or expired. Please complete the check again.",
        )


def _validate_email(raw_email: str) -> str:
    email = raw_email.strip().lower()
    if not EMAIL_REGEX.match(email):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    return email


def _validate_password_strength(password: str) -> None:
    if len(password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters long.")
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        raise HTTPException(
            status_code=422,
            detail="Password must contain at least one letter and one number.",
        )


def _extract_raw_token(request: Request) -> Optional[str]:
    cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return None


def _set_session_cookie(response: Response, raw_token: str, max_age_seconds: int) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=max_age_seconds,
        path="/",
    )


def _serialize_user(row: Any) -> Dict[str, Any]:
    full_name = (row["full_name"] or "").strip()
    email = (row["email"] or "").strip()
    display_name = full_name or (email.split("@")[0] if email else "Investor")
    parts = [p for p in display_name.split() if p]
    if len(parts) >= 2:
        initials = (parts[0][0] + parts[-1][0]).upper()
    elif parts:
        initials = parts[0][:2].upper()
    else:
        initials = "IN"

    return {
        "user_id": str(row["user_id"]),
        "full_name": full_name or display_name,
        "initials": initials,
        "email": email,
        "investor_profile": row["investor_profile"] or "Retail Investor",
        "role": row["role"] or "user",
        "account_status": row["account_status"] or "active",
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
        "last_login_at": row["last_login_at"].isoformat() if row.get("last_login_at") else None,
    }


# ---------------------------------------------------------------------------
# Schema Migration Helper
# ---------------------------------------------------------------------------

def ensure_auth_schema() -> bool:
    """Idempotently ensure auth columns on app.users and app.user_sessions table exist."""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return True
    if not database.is_postgres_available() or database.engine is None:
        return False

    sql_path = Path(__file__).resolve().parent / "db" / "migrate_auth.sql"
    try:
        with database.engine.begin() as conn:
            if sql_path.exists():
                raw_sql = sql_path.read_text(encoding="utf-8")
                # Strip BEGIN/COMMIT wrapper since engine.begin() manages the transaction
                stmts = [
                    s.strip()
                    for s in raw_sql.split(";")
                    if s.strip() and s.strip().upper() not in ("BEGIN", "COMMIT")
                ]
                for stmt in stmts:
                    # Skip comment-only blocks
                    non_comment = "\n".join(
                        ln for ln in stmt.splitlines() if not ln.strip().startswith("--")
                    ).strip()
                    if non_comment and non_comment.upper() not in ("BEGIN", "COMMIT"):
                        conn.execute(text(non_comment))
            else:
                conn.execute(text("""
                    ALTER TABLE app.users
                        ADD COLUMN IF NOT EXISTS full_name TEXT,
                        ADD COLUMN IF NOT EXISTS password_hash TEXT,
                        ADD COLUMN IF NOT EXISTS investor_profile VARCHAR(60) NOT NULL DEFAULT 'Retail Investor',
                        ADD COLUMN IF NOT EXISTS role VARCHAR(20) NOT NULL DEFAULT 'user',
                        ADD COLUMN IF NOT EXISTS last_login_at TIMESTAMPTZ
                """))
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS app.user_sessions (
                        session_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        user_id UUID NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
                        token_hash TEXT NOT NULL UNIQUE,
                        user_agent TEXT,
                        ip_address TEXT,
                        expires_at TIMESTAMPTZ NOT NULL,
                        revoked_at TIMESTAMPTZ,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """))
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS app.password_reset_tokens (
                        reset_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        user_id UUID NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
                        token_hash TEXT NOT NULL UNIQUE,
                        expires_at TIMESTAMPTZ NOT NULL,
                        used_at TIMESTAMPTZ,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """))
        _SCHEMA_READY = True
        logger.info("Authentication schema verified (app.users + app.user_sessions).")
        return True
    except Exception as exc:
        logger.error("Failed to verify auth schema: %s", exc)
        return False


def _require_db() -> Any:
    if not database.is_postgres_available() or database.engine is None:
        raise HTTPException(
            status_code=503,
            detail="Database connection unavailable. Please check PostgreSQL / Tailscale connection.",
        )
    if not ensure_auth_schema():
        raise HTTPException(status_code=503, detail="Authentication database schema could not be initialized.")
    return database.engine


def _create_session(conn: Any, user_id: str, request: Request, remember_me: bool) -> tuple[str, int]:
    raw_token = secrets.token_urlsafe(32)
    tok_hash = _hash_token(raw_token)
    days = SESSION_DAYS_REMEMBER if remember_me else SESSION_DAYS_DEFAULT
    expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=days)
    user_agent = (request.headers.get("User-Agent") or "")[:300]
    ip_addr = request.client.host if request.client else None

    conn.execute(
        text("""
            INSERT INTO app.user_sessions (user_id, token_hash, user_agent, ip_address, expires_at)
            VALUES (CAST(:user_id AS uuid), :token_hash, :user_agent, :ip_address, :expires_at)
        """),
        {
            "user_id": str(user_id),
            "token_hash": tok_hash,
            "user_agent": user_agent,
            "ip_address": ip_addr,
            "expires_at": expires_at,
        },
    )
    return raw_token, days * 86400


def get_current_user_from_request(request: Request) -> Optional[Dict[str, Any]]:
    """Resolve authenticated user from cookie or Bearer token; return None if guest/invalid."""
    raw_token = _extract_raw_token(request)
    if not raw_token:
        return None
    if not database.is_postgres_available() or database.engine is None:
        return None
    if not ensure_auth_schema():
        return None

    tok_hash = _hash_token(raw_token)
    with database.engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT u.user_id, u.full_name, u.email, u.investor_profile, u.role,
                       u.account_status, u.created_at, u.last_login_at
                FROM app.user_sessions s
                JOIN app.users u ON u.user_id = s.user_id
                WHERE s.token_hash = :tok_hash
                  AND s.revoked_at IS NULL
                  AND s.expires_at > NOW()
                  AND u.account_status = 'active'
                LIMIT 1
            """),
            {"tok_hash": tok_hash},
        ).mappings().first()

    return _serialize_user(row) if row else None


# ---------------------------------------------------------------------------
# FastAPI Auth Endpoints
# ---------------------------------------------------------------------------

@auth_router.get("/config")
def get_auth_config() -> Dict[str, Any]:
    """Return public client-safe authentication settings (e.g., reCAPTCHA site key)."""
    site_key, secret_key = _get_recaptcha_keys()
    enabled = bool(site_key and secret_key)
    return {
        "recaptcha_enabled": enabled,
        "recaptcha_site_key": site_key if enabled else None,
    }


@auth_router.post("/register", status_code=201)
def register_user(payload: RegisterRequest, request: Request, response: Response) -> Dict[str, Any]:
    """Create a new user account in PostgreSQL (`app.users`) and start a logged-in session."""
    eng = _require_db()
    full_name = payload.full_name.strip()
    if len(full_name) < 2:
        raise HTTPException(status_code=422, detail="Full name must be at least 2 characters.")
    email = _validate_email(payload.email)
    _validate_password_strength(payload.password)
    profile = (payload.investor_profile or "Retail Investor").strip()[:60] or "Retail Investor"
    pw_hash = hash_password(payload.password)

    try:
        with eng.begin() as conn:
            existing = conn.execute(
                text("SELECT user_id FROM app.users WHERE LOWER(email) = :email LIMIT 1"),
                {"email": email},
            ).first()
            if existing:
                raise HTTPException(
                    status_code=409,
                    detail="An account with this email already exists. Please sign in instead.",
                )

            user_row = conn.execute(
                text("""
                    INSERT INTO app.users (
                        auth_provider, auth_subject, full_name, email,
                        password_hash, investor_profile, role, account_status, last_login_at
                    )
                    VALUES (
                        'local', :email, :full_name, :email,
                        :password_hash, :investor_profile, 'user', 'active', NOW()
                    )
                    RETURNING user_id, full_name, email, investor_profile, role,
                              account_status, created_at, last_login_at
                """),
                {
                    "email": email,
                    "full_name": full_name,
                    "password_hash": pw_hash,
                    "investor_profile": profile,
                },
            ).mappings().first()

            if not user_row:
                raise HTTPException(status_code=500, detail="Could not create account.")

            # Initialize default preferences row so downstream preferences pages work immediately
            conn.execute(
                text("""
                    INSERT INTO app.investment_preferences (user_id)
                    VALUES (CAST(:uid AS uuid))
                    ON CONFLICT (user_id) DO NOTHING
                """),
                {"uid": str(user_row["user_id"])},
            )

            raw_token, max_age = _create_session(conn, str(user_row["user_id"]), request, payload.remember_me)
    except HTTPException:
        raise
    except IntegrityError:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    except Exception as exc:
        logger.error("Registration failed: %s", exc)
        raise HTTPException(status_code=500, detail="Could not create account. Please try again.")

    _set_session_cookie(response, raw_token, max_age)
    return {
        "authenticated": True,
        "user": _serialize_user(user_row),
        "message": "Account created successfully.",
    }


@auth_router.post("/login")
def login_user(payload: LoginRequest, request: Request, response: Response) -> Dict[str, Any]:
    """Authenticate an existing user against `app.users` and issue an HttpOnly session cookie."""
    eng = _require_db()
    email = _validate_email(payload.email)
    _verify_recaptcha_token(payload.recaptcha_token, request.client.host if request.client else None)

    with eng.begin() as conn:
        user_row = conn.execute(
            text("""
                SELECT user_id, full_name, email, password_hash, investor_profile,
                       role, account_status, created_at, last_login_at
                FROM app.users
                WHERE LOWER(email) = :email
                LIMIT 1
            """),
            {"email": email},
        ).mappings().first()

        if not user_row or not verify_password(payload.password, user_row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        if user_row["account_status"] != "active":
            raise HTTPException(status_code=403, detail="This account is currently inactive or suspended.")

        updated_row = conn.execute(
            text("""
                UPDATE app.users
                SET last_login_at = NOW(), updated_at = NOW()
                WHERE user_id = CAST(:uid AS uuid)
                RETURNING user_id, full_name, email, investor_profile, role,
                          account_status, created_at, last_login_at
            """),
            {"uid": str(user_row["user_id"])},
        ).mappings().first()

        if not updated_row:
            raise HTTPException(status_code=500, detail="Failed to update login session.")

        raw_token, max_age = _create_session(conn, str(user_row["user_id"]), request, payload.remember_me)

    _set_session_cookie(response, raw_token, max_age)
    return {
        "authenticated": True,
        "user": _serialize_user(updated_row),
        "message": "Signed in successfully.",
    }


@auth_router.post("/logout")
def logout_user(request: Request, response: Response) -> Dict[str, Any]:
    """Revoke current session in PostgreSQL and clear the session cookie."""
    raw_token = _extract_raw_token(request)
    if raw_token and database.is_postgres_available() and database.engine is not None and ensure_auth_schema():
        try:
            with database.engine.begin() as conn:
                conn.execute(
                    text("""
                        UPDATE app.user_sessions
                        SET revoked_at = NOW()
                        WHERE token_hash = :tok_hash AND revoked_at IS NULL
                    """),
                    {"tok_hash": _hash_token(raw_token)},
                )
        except Exception as exc:
            logger.warning("Logout revocation warning: %s", exc)

    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False, "status": "signed_out"}


@auth_router.get("/me")
def get_me(request: Request) -> Dict[str, Any]:
    """Return the currently authenticated user's profile, or 401 when guest/unauthenticated."""
    user = get_current_user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return {"authenticated": True, "user": user}


@auth_router.put("/profile")
def update_profile(payload: ProfileUpdateRequest, request: Request) -> Dict[str, Any]:
    """Update the signed-in user's name, investor profile, or password."""
    eng = _require_db()
    user = get_current_user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")

    updates: Dict[str, Any] = {"uid": user["user_id"]}
    set_clauses = ["updated_at = NOW()"]

    if payload.full_name is not None:
        cleaned = payload.full_name.strip()
        if len(cleaned) < 2:
            raise HTTPException(status_code=422, detail="Full name must be at least 2 characters.")
        set_clauses.append("full_name = :full_name")
        updates["full_name"] = cleaned

    if payload.investor_profile is not None:
        cleaned_prof = payload.investor_profile.strip()[:60]
        if cleaned_prof:
            set_clauses.append("investor_profile = :investor_profile")
            updates["investor_profile"] = cleaned_prof

    with eng.begin() as conn:
        if payload.new_password is not None:
            if not payload.current_password:
                raise HTTPException(status_code=422, detail="Current password is required to set a new password.")
            cur_row = conn.execute(
                text("SELECT password_hash FROM app.users WHERE user_id = CAST(:uid AS uuid)"),
                {"uid": user["user_id"]},
            ).mappings().first()
            if not cur_row or not verify_password(payload.current_password, cur_row["password_hash"]):
                raise HTTPException(status_code=401, detail="Current password is incorrect.")
            _validate_password_strength(payload.new_password)
            set_clauses.append("password_hash = :password_hash")
            updates["password_hash"] = hash_password(payload.new_password)

        updated = conn.execute(
            text(f"""
                UPDATE app.users
                SET {', '.join(set_clauses)}
                WHERE user_id = CAST(:uid AS uuid)
                RETURNING user_id, full_name, email, investor_profile, role,
                          account_status, created_at, last_login_at
            """),
            updates,
        ).mappings().first()

        if not updated:
            raise HTTPException(status_code=404, detail="User account not found.")

    return {"authenticated": True, "user": _serialize_user(updated), "message": "Profile updated."}


@auth_router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest) -> Dict[str, Any]:
    """Generate a 15-minute one-time password reset code stored hashed in PostgreSQL."""
    eng = _require_db()
    email = _validate_email(payload.email)
    smtp_configured = bool(os.getenv("SMTP_HOST", "").strip())

    with eng.begin() as conn:
        user_row = conn.execute(
            text("""
                SELECT user_id, full_name, email, account_status
                FROM app.users
                WHERE LOWER(email) = :email
                LIMIT 1
            """),
            {"email": email},
        ).mappings().first()

        if not user_row or user_row["account_status"] != "active":
            if smtp_configured:
                return {
                    "status": "ok",
                    "delivery": "smtp",
                    "expires_in_minutes": RESET_TOKEN_TTL_MINUTES,
                    "message": "If an active account exists for that email, a reset code has been sent.",
                }
            raise HTTPException(
                status_code=404,
                detail="No active account found with that email address.",
            )

        uid = str(user_row["user_id"])
        raw_code = f"{secrets.randbelow(1_000_000):06d}"
        tok_hash = _hash_reset_code(uid, raw_code)
        expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
            minutes=RESET_TOKEN_TTL_MINUTES
        )

        # Invalidate previous unused codes for this user
        conn.execute(
            text("""
                UPDATE app.password_reset_tokens
                SET used_at = NOW()
                WHERE user_id = CAST(:uid AS uuid) AND used_at IS NULL
            """),
            {"uid": uid},
        )

        conn.execute(
            text("""
                INSERT INTO app.password_reset_tokens (user_id, token_hash, expires_at)
                VALUES (CAST(:uid AS uuid), :token_hash, :expires_at)
            """),
            {"uid": uid, "token_hash": tok_hash, "expires_at": expires_at},
        )

    sent_via_smtp, smtp_err = _send_reset_email_if_configured(email, str(user_row["full_name"] or ""), raw_code)
    if sent_via_smtp:
        return {
            "status": "ok",
            "delivery": "smtp",
            "expires_in_minutes": RESET_TOKEN_TTL_MINUTES,
            "message": f"A 6-digit password reset OTP has been emailed to {email}. Check your inbox (and spam folder).",
        }

    if smtp_configured and smtp_err:
        raise HTTPException(
            status_code=502,
            detail=f"SMTP email delivery failed ({smtp_err}). Check SMTP_HOST/SMTP_USER/SMTP_PASSWORD in .env.",
        )

    return {
        "status": "ok",
        "delivery": "local_preview",
        "expires_in_minutes": RESET_TOKEN_TTL_MINUTES,
        "demo_reset_code": raw_code,
        "message": (
            "SMTP email is not configured in .env yet — "
            f"use the one-time OTP below (valid for {RESET_TOKEN_TTL_MINUTES} minutes), or add SMTP_* credentials to .env to send via email."
        ),
    }


@auth_router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest, response: Response) -> Dict[str, Any]:
    """Verify a one-time reset code, update password_hash in app.users, and revoke old sessions."""
    eng = _require_db()
    email = _validate_email(payload.email)
    _validate_password_strength(payload.new_password)

    with eng.begin() as conn:
        user_row = conn.execute(
            text("""
                SELECT user_id, account_status
                FROM app.users
                WHERE LOWER(email) = :email
                LIMIT 1
            """),
            {"email": email},
        ).mappings().first()

        if not user_row or user_row["account_status"] != "active":
            raise HTTPException(
                status_code=400,
                detail="Invalid or expired reset code. Please request a new code.",
            )

        uid = str(user_row["user_id"])
        tok_hash = _hash_reset_code(uid, payload.reset_code)

        token_row = conn.execute(
            text("""
                SELECT reset_id
                FROM app.password_reset_tokens
                WHERE user_id = CAST(:uid AS uuid)
                  AND token_hash = :tok_hash
                  AND used_at IS NULL
                  AND expires_at > NOW()
                LIMIT 1
            """),
            {"uid": uid, "tok_hash": tok_hash},
        ).mappings().first()

        if not token_row:
            raise HTTPException(
                status_code=400,
                detail="Invalid or expired reset code. Please request a new code.",
            )

        new_hash = hash_password(payload.new_password)

        # Mark reset code(s) as used
        conn.execute(
            text("""
                UPDATE app.password_reset_tokens
                SET used_at = NOW()
                WHERE user_id = CAST(:uid AS uuid) AND used_at IS NULL
            """),
            {"uid": uid},
        )

        # Update password hash
        conn.execute(
            text("""
                UPDATE app.users
                SET password_hash = :pw_hash, updated_at = NOW()
                WHERE user_id = CAST(:uid AS uuid)
            """),
            {"pw_hash": new_hash, "uid": uid},
        )

        # Revoke all existing sessions so old sessions are logged out
        conn.execute(
            text("""
                UPDATE app.user_sessions
                SET revoked_at = NOW()
                WHERE user_id = CAST(:uid AS uuid) AND revoked_at IS NULL
            """),
            {"uid": uid},
        )

    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {
        "status": "ok",
        "message": "Your password has been reset. You can now sign in with your new password.",
    }
