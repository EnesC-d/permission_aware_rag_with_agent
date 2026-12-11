from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
import pytest

from permrag.auth import (
    AuthError,
    MissingCredentials,
    Principal,
    authenticate,
    mint_token,
    principal_from_token,
)
from permrag.config import Settings


def _settings(**overrides) -> Settings:
    values = {
        "jwt_secret": "test-secret-that-is-definitely-long-enough-123456",
        "jwt_issuer": "permrag-test",
        "jwt_audience": "permrag-test",
        "jwt_ttl_seconds": 3600,
        "api_keys": {},
    }
    values.update(overrides)
    return Settings(**values)


def test_token_roundtrip_adds_public_role():
    settings = _settings()
    token = mint_token("alice", ["hr"], settings, tenant_id="acme")
    principal = principal_from_token(token, settings)
    assert principal.subject == "alice"
    assert principal.roles == frozenset({"public", "hr"})
    assert principal.role_list == ["public", "hr"]
    assert principal.tenant_id == "acme"
    assert principal.auth_method == "jwt"


def test_unknown_role_is_rejected_when_minting():
    with pytest.raises(AuthError):
        mint_token("alice", ["finance"], _settings())


def test_expired_token_is_rejected():
    settings = _settings()
    token = mint_token("alice", ["public"], settings, ttl_seconds=-1)
    with pytest.raises(AuthError, match="expired"):
        principal_from_token(token, settings)


def test_wrong_secret_is_rejected():
    token = mint_token("alice", ["public"], _settings())
    with pytest.raises(AuthError, match="invalid"):
        principal_from_token(
            token, _settings(jwt_secret="another-secret-that-is-also-long-enough-9876")
        )


def test_token_without_roles_is_rejected():
    settings = _settings()
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "sub": "alice",
            "tenant_id": "acme",
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
            "iat": now,
            "exp": now + timedelta(hours=1),
        },
        settings.resolved_jwt_secret,
        algorithm="HS256",
    )
    with pytest.raises(AuthError):
        principal_from_token(token, settings)


def test_api_key_authentication():
    settings = _settings(api_keys={"demo-key": ["engineering"]})
    principal = authenticate(
        authorization=None, api_key="demo-key", settings=settings
    )
    assert principal.auth_method == "api_key"
    assert principal.roles == frozenset({"public", "engineering"})
    assert principal.subject.startswith("api-key:")


def test_invalid_api_key_is_rejected():
    with pytest.raises(AuthError, match="invalid API key"):
        authenticate(
            authorization=None, api_key="nope", settings=_settings(api_keys={"good": ["hr"]})
        )


def test_missing_credentials_are_rejected():
    with pytest.raises(MissingCredentials):
        authenticate(authorization=None, api_key=None, settings=_settings())


def test_bad_authorization_scheme_is_rejected():
    with pytest.raises(AuthError, match="Bearer"):
        authenticate(
            authorization="Basic abc", api_key=None, settings=_settings()
        )


def test_principal_rejects_unknown_roles():
    with pytest.raises(ValueError):
        Principal(subject="alice", roles=frozenset({"finance"}))
