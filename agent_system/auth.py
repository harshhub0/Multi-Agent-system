"""JWT authentication and tool-permission helpers."""

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Iterable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


TOOL_NAMES = frozenset({"sql_query", "web_search", "calculator", "run_python"})
_bearer = HTTPBearer(auto_error=False)


def auth_enabled() -> bool:
    return os.getenv("ASTAPI_AUTH_ENABLED", "true").lower() not in {"0", "false", "no"}


def jwt_secret() -> str:
    secret = os.getenv("ASTAPI_JWT_SECRET", "")
    if not secret:
        raise RuntimeError("ASTAPI_JWT_SECRET must be set when authentication is enabled")
    return secret


def _users() -> dict[str, dict]:
    raw = os.getenv("ASTAPI_USERS_JSON", "")
    if raw:
        try:
            users = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("ASTAPI_USERS_JSON must be valid JSON") from exc
        if not isinstance(users, dict):
            raise RuntimeError("ASTAPI_USERS_JSON must map usernames to user configuration")
        return users
    return {
        "admin": {
            "password": os.getenv("ASTAPI_ADMIN_PASSWORD", "change-me"),
            "permissions": sorted(TOOL_NAMES),
            "role": "admin",
        }
    }


def authenticate(username: str, password: str) -> dict:
    user = _users().get(username)
    if not user or not isinstance(user, dict) or password != user.get("password"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    permissions = set(user.get("permissions", []))
    unknown = permissions - TOOL_NAMES
    if unknown:
        raise RuntimeError(f"Unknown tool permissions: {sorted(unknown)}")
    return {
        "sub": username,
        "role": user.get("role", "user"),
        "tool_permissions": sorted(permissions),
    }


def create_access_token(claims: dict, expires_minutes: int | None = None) -> str:
    lifetime = expires_minutes or int(os.getenv("ASTAPI_JWT_EXPIRE_MINUTES", "60"))
    now = datetime.now(timezone.utc)
    payload = {
        **claims,
        "iat": now,
        "exp": now + timedelta(minutes=lifetime),
    }
    return jwt.encode(payload, jwt_secret(), algorithm="HS256")


def current_principal(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    if not auth_enabled():
        return {
            "sub": os.getenv("ASSISTANT_USER_ID", "default-user"),
            "role": "admin",
            "tool_permissions": sorted(TOOL_NAMES),
        }
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bearer token required")
    try:
        payload = jwt.decode(credentials.credentials, jwt_secret(), algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token") from exc
    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token subject is missing")
    permissions = payload.get("tool_permissions", [])
    if not isinstance(permissions, list) or not set(permissions).issubset(TOOL_NAMES):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid tool permissions")
    return {
        "sub": subject,
        "role": payload.get("role", "user"),
        "tool_permissions": list(permissions),
    }


def require_permission(principal: dict, tool_name: str) -> None:
    if tool_name not in principal["tool_permissions"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Permission denied for tool: {tool_name}")
