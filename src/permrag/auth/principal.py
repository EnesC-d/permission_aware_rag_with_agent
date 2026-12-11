from __future__ import annotations

from dataclasses import dataclass

from permrag.models import ALLOWED_ROLES


@dataclass(frozen=True, slots=True)
class Principal:
    subject: str
    roles: frozenset[str]
    tenant_id: str = "acme"
    auth_method: str = "jwt"
    token_id: str = ""

    def __post_init__(self) -> None:
        if not self.subject:
            raise ValueError("principal subject is required")
        if not self.tenant_id:
            raise ValueError("principal tenant_id is required")
        if not self.roles:
            raise ValueError("principal must have at least one role")
        unknown = set(self.roles) - set(ALLOWED_ROLES)
        if unknown:
            raise ValueError(f"unknown roles: {sorted(unknown)}")

    @property
    def role_list(self) -> list[str]:
        # Deterministic order keeps SQL logs and tests stable.
        return [role for role in ALLOWED_ROLES if role in self.roles]

    def has_role(self, role: str) -> bool:
        return role in self.roles

    @classmethod
    def dev(cls, roles: list[str], *, subject: str = "dev", tenant_id: str = "acme") -> "Principal":
        """Test/CLI helper. Never call this from a request handler."""
        return cls(
            subject=subject,
            roles=frozenset(roles) | {"public"},
            tenant_id=tenant_id,
            auth_method="dev",
        )
