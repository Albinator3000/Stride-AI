import os
import base64
import json
import secrets
import datetime as dt
from typing import Optional

import bcrypt
import jwt

JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 15
REFRESH_TOKEN_EXPIRE_DAYS = 30

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
APPLE_CLIENT_ID = os.getenv("APPLE_CLIENT_ID", "")


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------

def create_access_token(user_id: str) -> str:
    expire = dt.datetime.utcnow() + dt.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode({"sub": user_id, "exp": expire}, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token() -> str:
    return secrets.token_urlsafe(48)


def refresh_token_expiry() -> str:
    return (dt.datetime.utcnow() + dt.timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)).isoformat()


def verify_access_token(token: str) -> Optional[str]:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload.get("sub")
    except jwt.PyJWTError:
        return None


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


# ---------------------------------------------------------------------------
# Google OAuth
# ---------------------------------------------------------------------------

def verify_google_token(id_token: str) -> dict:
    from google.oauth2 import id_token as g_id_token
    from google.auth.transport import requests as g_requests
    try:
        info = g_id_token.verify_oauth2_token(id_token, g_requests.Request(), GOOGLE_CLIENT_ID)
        return {"sub": info["sub"], "email": info.get("email"), "name": info.get("name")}
    except Exception as exc:
        raise ValueError(f"Invalid Google token: {exc}")


# ---------------------------------------------------------------------------
# Apple OAuth
# ---------------------------------------------------------------------------

def _b64decode(s: str) -> bytes:
    s += "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s)


def _fetch_apple_jwks() -> list:
    import urllib.request
    with urllib.request.urlopen("https://appleid.apple.com/auth/keys", timeout=10) as resp:
        return json.loads(resp.read())["keys"]


def verify_apple_token(id_token: str) -> dict:
    from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicNumbers
    from cryptography.hazmat.backends import default_backend

    header = json.loads(_b64decode(id_token.split(".")[0]))
    kid = header.get("kid")

    keys = _fetch_apple_jwks()
    jwk = next((k for k in keys if k["kid"] == kid), None)
    if not jwk:
        raise ValueError("Apple public key not found for kid=" + str(kid))

    def _int(s):
        return int.from_bytes(_b64decode(s), "big")

    public_key = RSAPublicNumbers(n=_int(jwk["n"]), e=_int(jwk["e"])).public_key(default_backend())

    try:
        payload = jwt.decode(
            id_token,
            public_key,
            algorithms=["RS256"],
            audience=APPLE_CLIENT_ID,
            issuer="https://appleid.apple.com",
        )
        return {"sub": payload["sub"], "email": payload.get("email"), "name": None}
    except Exception as exc:
        raise ValueError(f"Invalid Apple token: {exc}")
