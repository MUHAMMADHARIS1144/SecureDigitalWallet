"""EXIF metadata forensics (assignment section 7).

Extracts available EXIF properties from an authorized image: capture and
modification timestamps, camera make/model, editing software and GPS tags.
Flags missing or internally inconsistent metadata.

PRIVACY / SCOPE STATEMENT (section 7):
    Metadata cannot establish uploader identity or current location. This
    module reads only what is embedded in the image file. It performs no
    lookups, no deanonymisation and no tracking of individuals. GPS
    coordinates, when present, are marked ``sensitive`` and are withheld from
    general views; they are released only into an authorized evidence bundle.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ExifTags, UnidentifiedImageError

__all__ = ["ExifReport", "extract_exif", "extract_exif_from_bytes"]

# Tags we surface by name, mapped from Pillow's numeric EXIF IDs.
_TAG_NAME = {v: k for k, v in ExifTags.TAGS.items()}
_GPS_TAG_NAME = {v: k for k, v in ExifTags.GPSTAGS.items()}

#: Software strings that indicate the image passed through an editor.
_EDITOR_HINTS = (
    "photoshop", "gimp", "lightroom", "affinity", "pixelmator", "paint.net",
    "snapseed", "facetune", "picsart", "canva", "stable diffusion",
    "midjourney", "dall", "faceapp", "remini", "topaz", "luminar",
    "capture one", "darktable", "rawtherapee", "imagemagick", "ffmpeg",
)

_EXIF_DT_FORMAT = "%Y:%m:%d %H:%M:%S"


@dataclass
class ExifReport:
    """Structured result of a metadata forensics pass."""

    has_exif: bool = False
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    software: str | None = None
    datetime_original: str | None = None
    datetime_digitized: str | None = None
    datetime_modified: str | None = None
    orientation: int | None = None
    image_width: int | None = None
    image_height: int | None = None
    color_space: str | None = None
    gps_present: bool = False
    gps_latitude: float | None = None
    gps_longitude: float | None = None
    gps_altitude: float | None = None
    gps_timestamp: str | None = None
    editing_software_detected: bool = False
    flags: list[str] = field(default_factory=list)
    raw_tags: dict[str, str] = field(default_factory=dict)
    error: str | None = None

    # -- derived views ----------------------------------------------------
    @property
    def gps_summary(self) -> str:
        """Non-sensitive statement about GPS presence.

        Deliberately does NOT include coordinates: section 7 restricts
        sensitive location data to authorized evidence handling.
        """
        if not self.gps_present:
            return "No GPS tags present in this image."
        return ("GPS tags ARE present. Coordinates are withheld here and "
                "released only inside an authorized evidence bundle.")

    def to_dict(self, include_sensitive: bool = False) -> dict[str, Any]:
        data = {
            "has_exif": self.has_exif,
            "camera_make": self.camera_make,
            "camera_model": self.camera_model,
            "lens_model": self.lens_model,
            "software": self.software,
            "datetime_original": self.datetime_original,
            "datetime_digitized": self.datetime_digitized,
            "datetime_modified": self.datetime_modified,
            "orientation": self.orientation,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "color_space": self.color_space,
            "gps_present": self.gps_present,
            "editing_software_detected": self.editing_software_detected,
            "flags": list(self.flags),
            "error": self.error,
        }
        if include_sensitive:
            data["gps_latitude"] = self.gps_latitude
            data["gps_longitude"] = self.gps_longitude
            data["gps_altitude"] = self.gps_altitude
            data["gps_timestamp"] = self.gps_timestamp
            data["raw_tags"] = dict(self.raw_tags)
        return data


def _to_float(value: Any) -> float | None:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1]) if value[1] else None
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_to_degrees(dms: Any, ref: Any) -> float | None:
    """Convert EXIF degrees/minutes/seconds rationals to signed decimal."""
    try:
        d, m, s = (_to_float(x) for x in dms)
        if None in (d, m, s):
            return None
        deg = d + m / 60.0 + s / 3600.0
    except (TypeError, ValueError):
        return None
    if isinstance(ref, (bytes, bytearray)):
        ref = ref.decode("ascii", "ignore")
    if str(ref).strip().upper() in {"S", "W"}:
        deg = -deg
    return round(deg, 7)


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    text = str(value).strip().replace("\x00", "")
    return text or None


def _parse_exif_dt(text: str | None) -> datetime | None:
    if not text:
        return None
    cleaned = re.sub(r"\s+", " ", text.strip())[:19]
    try:
        return datetime.strptime(cleaned, _EXIF_DT_FORMAT)
    except ValueError:
        return None


def extract_exif(path: str | Path) -> ExifReport:
    """Read EXIF from an image on disk."""
    try:
        with Image.open(path) as img:
            img.load()
            return _build_report(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        rep = ExifReport(error=f"Could not read image: {exc}")
        rep.flags.append("IMAGE_UNREADABLE")
        return rep


def extract_exif_from_bytes(data: bytes) -> ExifReport:
    import io

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            return _build_report(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        rep = ExifReport(error=f"Could not read image: {exc}")
        rep.flags.append("IMAGE_UNREADABLE")
        return rep


def _build_report(img: Image.Image) -> ExifReport:
    rep = ExifReport()
    rep.image_width, rep.image_height = img.width, img.height

    try:
        exif = img.getexif()
    except Exception:  # pragma: no cover - defensive, Pillow can raise broadly
        exif = None

    if not exif:
        rep.has_exif = False
        rep.flags.append("NO_EXIF_PRESENT")
        rep.flags.append("MISSING_CAMERA_MODEL")
        rep.flags.append("MISSING_CAPTURE_TIMESTAMP")
        return rep

    rep.has_exif = True

    def tag(name: str) -> Any:
        tid = _TAG_NAME.get(name)
        return exif.get(tid) if tid is not None else None

    rep.camera_make = _clean(tag("Make"))
    rep.camera_model = _clean(tag("Model"))
    rep.software = _clean(tag("Software"))
    rep.datetime_modified = _clean(tag("DateTime"))
    rep.orientation = tag("Orientation") if isinstance(tag("Orientation"), int) else None

    # The capture timestamps live in the Exif IFD sub-directory.
    try:
        sub = exif.get_ifd(ExifTags.IFD.Exif) or {}
    except Exception:  # pragma: no cover
        sub = {}
    rep.datetime_original = _clean(sub.get(_TAG_NAME.get("DateTimeOriginal")))
    rep.datetime_digitized = _clean(sub.get(_TAG_NAME.get("DateTimeDigitized")))
    rep.lens_model = _clean(sub.get(_TAG_NAME.get("LensModel")))
    cs = sub.get(_TAG_NAME.get("ColorSpace"))
    if cs is not None:
        rep.color_space = {1: "sRGB", 65535: "Uncalibrated"}.get(cs, str(cs))

    # ---- GPS -----------------------------------------------------------
    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo) or {}
    except Exception:  # pragma: no cover
        gps = {}
    if gps:
        rep.gps_present = True
        lat = gps.get(_GPS_TAG_NAME.get("GPSLatitude"))
        lat_ref = gps.get(_GPS_TAG_NAME.get("GPSLatitudeRef"))
        lon = gps.get(_GPS_TAG_NAME.get("GPSLongitude"))
        lon_ref = gps.get(_GPS_TAG_NAME.get("GPSLongitudeRef"))
        if lat and lat_ref:
            rep.gps_latitude = _dms_to_degrees(lat, lat_ref)
        if lon and lon_ref:
            rep.gps_longitude = _dms_to_degrees(lon, lon_ref)
        alt = gps.get(_GPS_TAG_NAME.get("GPSAltitude"))
        if alt is not None:
            rep.gps_altitude = _to_float(alt)
        ts = gps.get(_GPS_TAG_NAME.get("GPSDateStamp"))
        rep.gps_timestamp = _clean(ts)
        rep.flags.append("GPS_TAGS_PRESENT_SENSITIVE")

    # ---- raw tag dump (evidence bundle only) ---------------------------
    for tid, value in exif.items():
        name = ExifTags.TAGS.get(tid, f"Tag{tid}")
        text = _clean(value)
        if text and len(text) <= 256:
            rep.raw_tags[name] = text

    # ---- consistency flags (section 7) ---------------------------------
    if not rep.camera_model and not rep.camera_make:
        rep.flags.append("MISSING_CAMERA_MODEL")
    if not rep.datetime_original:
        rep.flags.append("MISSING_CAPTURE_TIMESTAMP")

    if rep.software:
        low = rep.software.lower()
        if any(hint in low for hint in _EDITOR_HINTS):
            rep.editing_software_detected = True
            rep.flags.append("EDITING_SOFTWARE_PRESENT")

    dt_orig = _parse_exif_dt(rep.datetime_original)
    dt_mod = _parse_exif_dt(rep.datetime_modified)
    dt_dig = _parse_exif_dt(rep.datetime_digitized)

    if dt_orig and dt_mod and dt_mod < dt_orig:
        rep.flags.append("TIMESTAMP_INCONSISTENT_MODIFIED_BEFORE_CAPTURE")
    if dt_orig and dt_dig and abs((dt_dig - dt_orig).total_seconds()) > 86400:
        rep.flags.append("TIMESTAMP_INCONSISTENT_DIGITIZED_FAR_FROM_CAPTURE")
    if dt_orig and dt_mod and (dt_mod - dt_orig).total_seconds() > 0 and rep.editing_software_detected:
        rep.flags.append("MODIFIED_AFTER_CAPTURE_BY_EDITOR")
    if rep.software and not rep.camera_model:
        rep.flags.append("SOFTWARE_WITHOUT_CAMERA_MODEL")

    # Declared EXIF dimensions vs actual decoded pixels.
    declared_w = sub.get(_TAG_NAME.get("ExifImageWidth"))
    declared_h = sub.get(_TAG_NAME.get("ExifImageHeight"))
    if (isinstance(declared_w, int) and isinstance(declared_h, int)
            and (declared_w, declared_h) != (img.width, img.height)):
        rep.flags.append("DIMENSION_MISMATCH_EXIF_VS_PIXELS")

    return rep
