import io

import pytest
from PIL import Image

from sdw.config import MAX_UPLOAD_BYTES
from sdw.security import (ValidationError, VaultError, decrypt_from_vault,
                          encrypt_to_vault, hash_password, validate_image_upload,
                          validate_password_strength, validate_username,
                          verify_password)
from tests.conftest import png_bytes


def test_password_hash_is_salted_and_verifies():
    h1, h2 = hash_password("Correct-Horse-9"), hash_password("Correct-Horse-9")
    assert h1 != h2                               # unique salts
    assert h1.startswith("scrypt$")
    assert verify_password(h1, "Correct-Horse-9")
    assert not verify_password(h1, "correct-horse-9")
    assert not verify_password(h1, "")
    assert not verify_password("garbage", "x")
    assert "Correct-Horse-9" not in h1


@pytest.mark.parametrize("pw", ["short1A!", "alllowercaseletters", "NOLOWERNODIGITS",
                                "12345678901234"])
def test_weak_passwords_rejected(pw):
    with pytest.raises(ValidationError):
        validate_password_strength(pw)


def test_strong_password_accepted():
    validate_password_strength("Str0ng!Passw0rd")


@pytest.mark.parametrize("name", ["ab", "has space", "semi;colon", "x" * 33, "<script>"])
def test_bad_usernames_rejected(name):
    with pytest.raises(ValidationError):
        validate_username(name)


def test_valid_username():
    assert validate_username("  alice_01  ") == "alice_01"


def test_upload_accepts_real_png(sample_png):
    v = validate_image_upload("photo.png", sample_png)
    assert v.pillow_format == "PNG" and (v.width, v.height) == (96, 80)


def test_upload_rejects_empty():
    with pytest.raises(ValidationError, match="empty"):
        validate_image_upload("a.png", b"")


def test_upload_rejects_bad_extension(sample_png):
    with pytest.raises(ValidationError, match="not allowed"):
        validate_image_upload("evil.exe", sample_png)
    with pytest.raises(ValidationError):
        validate_image_upload("noextension", sample_png)


def test_upload_rejects_content_extension_mismatch():
    """A ZIP renamed .png must be rejected by content, not by name."""
    with pytest.raises(ValidationError, match="could not be decoded"):
        validate_image_upload("evil.png", b"PK\x03\x04" + b"\x00" * 200)


def test_upload_rejects_truncated_image(sample_png):
    with pytest.raises(ValidationError):
        validate_image_upload("t.png", sample_png[: len(sample_png) // 2])


def test_upload_rejects_oversize():
    with pytest.raises(ValidationError, match="limit"):
        validate_image_upload("big.png", b"\x89PNG" + b"0" * (MAX_UPLOAD_BYTES + 1))


def test_upload_rejects_tiny_image():
    with pytest.raises(ValidationError, match="at least"):
        validate_image_upload("tiny.png", png_bytes(size=(8, 8)))


def test_upload_rejects_unsupported_format():
    buf = io.BytesIO()
    Image.new("RGB", (40, 40)).save(buf, "GIF")
    with pytest.raises(ValidationError):
        validate_image_upload("a.png", buf.getvalue())


def test_vault_roundtrip_and_ciphertext_differs(tmp_path, sample_png):
    p = tmp_path / "obj.bin"
    encrypt_to_vault(sample_png, p)
    raw = p.read_bytes()
    assert raw != sample_png and sample_png[:8] not in raw    # no plaintext
    assert decrypt_from_vault(p) == sample_png


def test_vault_detects_tampering(tmp_path, sample_png):
    p = tmp_path / "obj.bin"
    encrypt_to_vault(sample_png, p)
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    p.write_bytes(bytes(raw))
    with pytest.raises(VaultError, match="authentication"):
        decrypt_from_vault(p)


def test_vault_missing_object(tmp_path):
    with pytest.raises(VaultError, match="missing"):
        decrypt_from_vault(tmp_path / "nope.bin")
