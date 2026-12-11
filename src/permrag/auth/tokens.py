from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

import jwt

from permrag.auth.principal import Principal
from permrag.config import Settings
from permrag.models import ALLOWED_ROLES


class AuthError(RuntimeError):
    """Authentication failed; the message is safe to return."""


class MissingCredentials(AuthError):
    pass


def _normalise_roles(raw: Any) -> frozenset[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise AuthError("credential must carry a non-empty roles list")
    roles = {str(role).strip().lower() for role in raw if str(role).strip()}
    unknown = roles - set(ALLOWED_ROLES)
    if unknown:
        raise AuthError(f"credential carries unknown roles: {sorted(unknown)}")
    if not roles:
        raise AuthError("credential carries no usable roles")
    # Every employee can read public material, even if the issuer omitted it.
    roles.add("public")
    return frozenset(roles)


def mint_token(
    subject: str,
    roles: Iterable[str],
    settings: Settings,
    *,
    tenant_id: str = "acme",
    ttl_seconds: int | None = None,
) -> str:
    subject = subject.strip()
    tenant_id = tenant_id.strip()
    if not subject:
        raise AuthError("subject is required")
    if not tenant_id:
        raise AuthError("tenant_id is required")
    normalised = _normalise_roles(list(roles))
    now = datetime.now(timezone.utc)
    ttl = settings.jwt_ttl_seconds if ttl_seconds is None else ttl_seconds
    payload = {
        "sub": subject,
        "roles": sorted(normalised),
        "tenant_id": tenant_id,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(seconds=ttl),
        "jti": hashlib.sha256(f"{subject}:{now.timestamp()}".encode()).hexdigest()[:16],
    }
    return jwt.encode(payload, settings.resolved_jwt_secret, algorithm="HS256")


def principal_from_token(token: str, settings: Settings) -> Principal:
    if not token or not token.strip():
        raise MissingCredentials("missing bearer token")
    try:
        payload = jwt.decode(
            token.strip(),
            settings.resolved_jwt_secret,
            algorithms=["HS256"],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "roles", "tenant_id"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError("invalid token") from exc

    subject = str(payload.get("sub", "")).strip()
    tenant_id = str(payload.get("tenant_id", "")).strip()
    if not subject or not tenant_id:
        raise AuthError("token is missing sub or tenant_id")

    return Principal(
        subject=subject,
        roles=_normalise_roles(payload.get("roles")),
        tenant_id=tenant_id,
        auth_method="jwt",
        token_id=str(payload.get("jti", "")),
    )


def principal_from_api_key(api_key: str, settings: Settings) -> Principal:
    if not api_key:
        raise MissingCredentials("missing API key")
    matched_roles: list[str] | None = None
    for candidate, roles in settings.api_keys.items():
        # Compare every candidate to avoid an early-exit timing signal.
        if hmac.compare_digest(api_key, candidate):
            matched_roles = list(roles)
    if matched_roles is None:
        raise AuthError("invalid API key")
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:10]
    return Principal(
        subject=f"api-key:{digest}",
        roles=_normalise_roles(matched_roles),
        tenant_id="acme",
        auth_method="api_key",
        token_id=digest,
    )


def authenticate(
    *,
    authorization: str | None,
    api_key: str | None,
    settings: Settings,
) -> Principal:
    """Authenticate from an Authorization header or an X-API-Key header."""
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthError("Authorization header must be 'Bearer <token>'")
        return principal_from_token(token, settings)
    if api_key:
        return principal_from_api_key(api_key, settings)
    raise MissingCredentials("provide a bearer token or an API key")
