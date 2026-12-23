"""Accounts and sessions: who is calling the API.

- Passwords are stored as salted scrypt hashes (slow on purpose, so a stolen
  database can't be brute-forced quickly). scrypt is in the standard library.
- Login returns a random session token. The browser sends it back as
  "Authorization: Bearer <token>". Only its SHA-256 is stored, so reading the
  database does not let anyone impersonate a user.
WHY random tokens and not JWTs: they can be revoked (logout deletes the row)
and there is no signing key to manage.
"""
import hashlib
import hmac
import secrets
import time
import uuid

from app.storage.repository import Repository

_N, _R, _P = 2**14, 8, 1


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt = bytes.fromhex(stored.split("$")[0])
    return hmac.compare_digest(hash_password(password, salt), stored)


# Checked when the username is unknown, so both failures take equally long and
# response time does not reveal which usernames exist.
_DUMMY_HASH = hash_password("no such user")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AuthService:
    def __init__(self, repo: Repository, session_days: int) -> None:
        self._repo = repo
        self._session_s = session_days * 86400

    def register(self, username: str, password: str) -> str | None:
        """Create the account and sign in. None if the username is taken."""
        user_id = uuid.uuid4().hex
        if not self._repo.create_user(user_id, username, hash_password(password)):
            return None
        return self._new_session(user_id)

    def login(self, username: str, password: str) -> str | None:
        user = self._repo.get_user(username)
        ok = verify_password(password, user["password_hash"] if user else _DUMMY_HASH)
        return self._new_session(user["user_id"]) if user and ok else None

    def logout(self, token: str) -> None:
        self._repo.delete_session(_token_hash(token))

    def user_id(self, token: str) -> str | None:
        """The user a token belongs to, or None if unknown or expired."""
        return self._repo.session_user(_token_hash(token), time.time())

    def _new_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        self._repo.create_session(_token_hash(token), user_id, time.time() + self._session_s)
        return token
