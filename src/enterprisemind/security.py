import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings, get_settings
from .models import Principal

bearer = HTTPBearer(auto_error=False)
_hits: dict[str, deque[float]] = defaultdict(deque)


def issue_token(principal: Principal, settings: Settings, hours: int = 8) -> str:
    if not settings.jwt_secret:
        raise ValueError("Set JWT_SECRET before issuing tokens")
    now = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": principal.subject,
            "tenant": principal.tenant,
            "role": principal.role,
            "iat": now,
            "exp": now + timedelta(hours=hours),
            "iss": "enterprisemind",
        },
        settings.jwt_secret,
        algorithm="HS256",
    )


def current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    settings: Settings = Depends(get_settings),
) -> Principal:
    if not credentials or not settings.jwt_secret:
        raise HTTPException(401, "Bearer token required")
    try:
        data = jwt.decode(
            credentials.credentials,
            settings.jwt_secret,
            algorithms=["HS256"],
            issuer="enterprisemind",
            options={"require": ["sub", "tenant", "role", "exp"]},
        )
        return Principal(subject=data["sub"], tenant=data["tenant"], role=data["role"])
    except (jwt.PyJWTError, ValueError, KeyError):
        raise HTTPException(401, "Invalid or expired token") from None


def require_roles(*roles: str):
    def check(principal: Principal = Depends(current_principal)) -> Principal:
        if principal.role not in roles:
            raise HTTPException(403, "Insufficient role")
        return principal

    return check


def rate_limit(request: Request, principal: Principal = Depends(current_principal)) -> None:
    # Local development limit. Use a shared gateway/Redis limiter for multi-worker deployment.
    key = f"{principal.tenant}:{principal.subject}:{request.url.path}"
    now = time.monotonic()
    recent = _hits[key]
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= 30:
        raise HTTPException(429, "Rate limit exceeded")
    recent.append(now)
