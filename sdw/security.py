"""Password hashing, at-rest encryption and upload validation.

Assignment section 9 requires encrypted stored originals, restricted access
and deletion controls. Section 3 requires file type and size validation.
"""
from __future__ import annotations

import hmac
import io
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from cryptography.fernet import Fernet, InvalidToken

from sdw.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_PILLOW_FORMATS,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_DIMENSION,
    vault_key,
)

__all__ = [
    "hash_password",
    "verify_password",
    "validate_password_strength",
    "validate_username",
    "ValidationError",
    "validate_image_upload",
    "ValidatedImage",
    "encrypt_to_vault",
    "decrypt_from_vault",
    "VaultError",
]

# --------------------------------------------------------------------------
# Passwords - scrypt (memory-hard) via hashlib, stored as a self-describing
# string so parameters can be upgraded later without breaking old rows.
# --------------------------------------------------------------------------
_SCRYPT_N = 2 ** 15   # CPU/memory cost
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 64
_SALT_BYTES = 16


def hash_password(password: str) -> str:
    """Return ``scrypt$n$r$p$salt_hex$hash_hex``."""
    if not isinstance(password, str) or not password:
        raise ValueError("password must be a non-empty string")
    salt = secrets.token_bytes(_SALT_BYTES)
    dk = _scrypt(password, salt)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def _scrypt(password: str, salt: bytes, n: int = _SCRYPT_N,
            r: int = _SCRYPT_R, p: int = _SCRYPT_P) -> bytes:
    import hashlib

    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p,
        dklen=_SCRYPT_DKLEN, maxmem=256 * 1024 * 1024,
    )


def verify_password(stored: str, candidate: str) -> bool:
    """Constant-time verification against a stored scrypt string."""
    if not stored or not candidate:
        return False
    try:
        scheme, n, r, p, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(hash_hex)
        actual = _scrypt(candidate, bytes.fromhex(salt_hex), int(n), int(r), int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(expected, actual)


_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def validate_username(username: str) -> str:
    username = (username or "").strip()
    if not _USERNAME_RE.match(username):
        raise ValidationError(
            "Username must be 3-32 characters, using letters, digits, "
            "underscore, dot or hyphen only."
        )
    return username


def validate_password_strength(password: str) -> None:
    """Reject trivially weak passwords before they ever reach the database."""
    if len(password or "") < 10:
        raise ValidationError("Password must be at least 10 characters long.")
    classes = (
        bool(re.search(r"[a-z]", password)),
        bool(re.search(r"[A-Z]", password)),
        bool(re.search(r"\d", password)),
        bool(re.search(r"[^A-Za-z0-9]", password)),
    )
    if sum(classes) < 3:
        raise ValidationError(
            "Password must mix at least three of: lowercase, uppercase, "
            "digits, symbols."
        )


class ValidationError(ValueError):
    """Raised for user-correctable input problems."""


class VaultError(RuntimeError):
    """Raised when encrypted vault content cannot be read back."""


# --------------------------------------------------------------------------
# Upload validation (section 3)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ValidatedImage:
    data: bytes
    pillow_format: str
    width: int
    height: int
    mode: str
    extension: str

    @property
    def size_bytes(self) -> int:
        return len(self.data)


def validate_image_upload(filename: str, data: bytes) -> ValidatedImage:
    """Validate an uploaded image by *content*, not just by filename.

    Checks, in order: non-empty, size ceiling, extension allow-list, real
    decodable image, format allow-list, pixel-count ceiling and minimum
    dimensions. A ``.png`` that is actually a ZIP is rejected here.
    """
    if not data:
        raise ValidationError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValidationError(
            f"File is {len(data) / 1048576:.1f} MiB; the limit is "
            f"{MAX_UPLOAD_BYTES // 1048576} MiB."
        )

    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Extension '.{ext or '?'}' is not allowed. Permitted types: "
            + ", ".join(sorted(ALLOWED_EXTENSIONS))
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()                 # integrity pass, consumes the file
        with Image.open(io.BytesIO(data)) as img:
            img.load()                     # second pass to read real pixels
            fmt = (img.format or "").upper()
            width, height, mode = img.width, img.height, img.mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(
            "The file could not be decoded as an image (it may be corrupt or "
            f"its contents do not match its extension): {exc}"
        ) from exc

    if fmt not in ALLOWED_PILLOW_FORMATS:
        raise ValidationError(f"Image format '{fmt}' is not supported.")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValidationError(
            f"Image is {width}x{height} ({width * height:,} pixels); the limit "
            f"is {MAX_IMAGE_PIXELS:,} pixels."
        )
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise ValidationError(
            f"Image must be at least {MIN_IMAGE_DIMENSION}x"
            f"{MIN_IMAGE_DIMENSION} pixels (got {width}x{height})."
        )

    return ValidatedImage(data, fmt, width, height, mode, ext)


# --------------------------------------------------------------------------
# At-rest encryption of registered originals (section 9)
# --------------------------------------------------------------------------
def _fernet() -> Fernet:
    return Fernet(vault_key())


def encrypt_to_vault(data: bytes, destination: str | Path) -> int:
    """Encrypt ``data`` with Fernet (AES-128-CBC + HMAC-SHA256) and write it.

    The plaintext original never touches disk. Returns bytes written.
    """
    token = _fernet().encrypt(data)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(token)
    try:
        tmp.chmod(0o600)
    except OSError:  # pragma: no cover
        pass
    os.replace(tmp, dest)
    return len(token)


def decrypt_from_vault(source: str | Path) -> bytes:
    """Read and decrypt a vault file, raising :class:`VaultError` on tamper."""
    path = Path(source)
    if not path.exists():
        raise VaultError(f"Vault object is missing: {path.name}")
    try:
        return _fernet().decrypt(path.read_bytes())
    except InvalidToken as exc:
        raise VaultError(
            f"Vault object {path.name} failed authentication - it was modified "
            "or encrypted with a different key."
        ) from exc
