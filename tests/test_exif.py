import io

import numpy as np
import piexif
from PIL import Image

from sdw.exif_forensics import extract_exif, extract_exif_from_bytes


def _jpeg(exif_dict=None, size=(80, 80)):
    buf = io.BytesIO()
    im = Image.fromarray(np.full((size[1], size[0], 3), 90, np.uint8))
    if exif_dict is None:
        im.save(buf, "JPEG")
    else:
        im.save(buf, "JPEG", exif=piexif.dump(exif_dict))
    return buf.getvalue()


def _exif(**over):
    d = {"0th": {piexif.ImageIFD.Make: b"Canon", piexif.ImageIFD.Model: b"EOS 90D",
                 piexif.ImageIFD.Software: b"Firmware 1.0",
                 piexif.ImageIFD.DateTime: b"2024:03:15 08:30:00"},
         "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2024:03:15 08:30:00",
                  piexif.ExifIFD.DateTimeDigitized: b"2024:03:15 08:30:00"},
         "GPS": {}, "1st": {}, "thumbnail": None}
    for k, v in over.items():
        d[k].update(v)
    return d


def test_missing_metadata_is_flagged():
    r = extract_exif_from_bytes(_jpeg())
    assert not r.has_exif
    assert {"NO_EXIF_PRESENT", "MISSING_CAMERA_MODEL",
            "MISSING_CAPTURE_TIMESTAMP"} <= set(r.flags)


def test_png_without_exif():
    buf = io.BytesIO()
    Image.new("RGB", (40, 40)).save(buf, "PNG")
    assert "NO_EXIF_PRESENT" in extract_exif_from_bytes(buf.getvalue()).flags


def test_full_exif_extracted_and_clean():
    r = extract_exif_from_bytes(_jpeg(_exif()))
    assert r.has_exif and r.camera_make == "Canon" and r.camera_model == "EOS 90D"
    assert r.datetime_original == "2024:03:15 08:30:00"
    assert not r.gps_present and not r.editing_software_detected
    assert r.flags == []


def test_editing_software_detected():
    r = extract_exif_from_bytes(_jpeg(_exif(**{"0th": {
        piexif.ImageIFD.Software: b"Adobe Photoshop 25.3"}})))
    assert r.editing_software_detected and "EDITING_SOFTWARE_PRESENT" in r.flags


def test_modified_before_capture_flagged_inconsistent():
    r = extract_exif_from_bytes(_jpeg(_exif(**{"0th": {
        piexif.ImageIFD.DateTime: b"2023:01:01 00:00:00"}})))
    assert "TIMESTAMP_INCONSISTENT_MODIFIED_BEFORE_CAPTURE" in r.flags


def test_missing_capture_timestamp_only():
    d = _exif()
    d["Exif"] = {}
    r = extract_exif_from_bytes(_jpeg(d))
    assert "MISSING_CAPTURE_TIMESTAMP" in r.flags and "MISSING_CAMERA_MODEL" not in r.flags


def _gps():
    return {"GPS": {piexif.GPSIFD.GPSLatitudeRef: b"N",
                    piexif.GPSIFD.GPSLatitude: ((33, 1), (43, 1), (2340, 100)),
                    piexif.GPSIFD.GPSLongitudeRef: b"W",
                    piexif.GPSIFD.GPSLongitude: ((73, 1), (2, 1), (1500, 100))}}


def test_gps_present_decoded_with_hemisphere_sign():
    r = extract_exif_from_bytes(_jpeg(_exif(**_gps())))
    assert r.gps_present and "GPS_TAGS_PRESENT_SENSITIVE" in r.flags
    assert abs(r.gps_latitude - 33.7231667) < 1e-5
    assert r.gps_longitude < 0                     # West -> negative


def test_gps_coordinates_withheld_from_public_view():
    r = extract_exif_from_bytes(_jpeg(_exif(**_gps())))
    pub = r.to_dict(include_sensitive=False)
    assert pub["gps_present"] is True
    assert "gps_latitude" not in pub and "gps_longitude" not in pub
    assert "withheld" in r.gps_summary
    full = r.to_dict(include_sensitive=True)
    assert full["gps_latitude"] is not None


def test_absent_gps_stated_explicitly():
    r = extract_exif_from_bytes(_jpeg(_exif()))
    assert "No GPS" in r.gps_summary


def test_unreadable_file_does_not_raise(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(b"not an image")
    r = extract_exif(p)
    assert r.error and "IMAGE_UNREADABLE" in r.flags


def test_corpus_covers_all_metadata_cases(corpus):
    modes = set(corpus["counts"]["by_metadata_mode"])
    assert modes == {"full_exif", "exif_with_gps", "exif_inconsistent_timestamps",
                     "no_exif"}
