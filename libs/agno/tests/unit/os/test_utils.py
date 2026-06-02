"""Unit tests for OS utility functions."""

import io
from datetime import datetime, timezone
from typing import Optional

import pytest
from fastapi import HTTPException
from starlette.datastructures import Headers, UploadFile

from agno.media import Audio, File, Image, Video
from agno.os.utils import (
    DOCUMENT_MIME_TYPES,
    classify_upload_file,
    process_audio,
    process_document,
    process_image,
    process_media_uploads,
    process_video,
    to_utc_datetime,
)


def test_returns_none_for_none_input():
    """Test that None input returns None."""
    assert to_utc_datetime(None) is None


def test_converts_int_timestamp():
    """Test conversion of integer Unix timestamp."""
    # Unix timestamp for 2024-01-01 00:00:00 UTC
    timestamp = 1704067200
    result = to_utc_datetime(timestamp)

    assert isinstance(result, datetime)
    assert result.tzinfo == timezone.utc
    assert result.year == 2024
    assert result.month == 1
    assert result.day == 1


def test_converts_float_timestamp():
    """Test conversion of float Unix timestamp with microseconds."""
    # Unix timestamp with fractional seconds
    timestamp = 1704067200.123456
    result = to_utc_datetime(timestamp)

    assert isinstance(result, datetime)
    assert result.tzinfo == timezone.utc
    assert result.microsecond > 0


def test_preserves_utc_datetime():
    """Test that UTC datetime is returned as-is."""
    dt = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    result = to_utc_datetime(dt)

    assert result is dt


def test_adds_utc_to_naive_datetime():
    """Test that naive datetime gets UTC timezone added."""
    dt = datetime(2024, 1, 1, 12, 0, 0)
    result = to_utc_datetime(dt)

    assert result is not None
    assert result.tzinfo == timezone.utc
    assert result.year == 2024
    assert result.month == 1
    assert result.day == 1
    assert result.hour == 12


def test_preserves_non_utc_timezone():
    """Test that datetime with non-UTC timezone is preserved."""
    from datetime import timedelta

    # Create a datetime with +5:30 offset (IST)
    ist = timezone(timedelta(hours=5, minutes=30))
    dt = datetime(2024, 1, 1, 12, 0, 0, tzinfo=ist)
    result = to_utc_datetime(dt)

    # Should preserve the original timezone
    assert result == dt


def test_handles_zero_timestamp():
    """Test handling of zero timestamp (Unix epoch)."""
    result = to_utc_datetime(0)

    assert isinstance(result, datetime)
    assert result.tzinfo == timezone.utc
    assert result.year == 1970
    assert result.month == 1
    assert result.day == 1


def test_handles_negative_timestamp():
    """Test handling of negative timestamp (before Unix epoch)."""
    # One day before Unix epoch
    result = to_utc_datetime(-86400)

    assert isinstance(result, datetime)
    assert result.tzinfo == timezone.utc
    assert result.year == 1969
    assert result.month == 12
    assert result.day == 31


def _make_upload_file(filename: str, content_type: Optional[str], data: bytes = b"content") -> UploadFile:
    """Build an UploadFile mirroring what Starlette passes the routers from a multipart upload."""
    headers = Headers({"content-type": content_type}) if content_type is not None else Headers({})
    return UploadFile(filename=filename, file=io.BytesIO(data), headers=headers)


# Single source of truth for the document formats the API accepts: (extension, canonical MIME).
# Every entry must classify as "document" and produce a FileMedia accepted by File.valid_mime_types().
DOCUMENT_FORMATS = [
    ("doc.pdf", "application/pdf"),
    ("data.json", "application/json"),
    ("script.js", "text/javascript"),
    ("report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ("report.doc", "application/msword"),
    ("deck.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    ("deck.ppt", "application/vnd.ms-powerpoint"),
    ("sheet.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ("sheet.xls", "application/vnd.ms-excel"),
    ("email.msg", "application/vnd.ms-outlook"),
    ("module.py", "text/x-python"),
    ("readme.txt", "text/plain"),
    ("page.html", "text/html"),
    ("style.css", "text/css"),
    ("notes.md", "text/markdown"),
    ("data.csv", "text/csv"),
    ("feed.xml", "text/xml"),
    ("doc.rtf", "text/rtf"),
]


class TestClassifyUploadFile:
    """Tests for classify_upload_file, including the extension fallback for ambiguous content types."""

    @pytest.mark.parametrize(
        "content_type, filename, expected",
        [
            # Images / audio / video route by content type.
            ("image/png", "img.png", "image"),
            ("audio/wav", "clip.wav", "audio"),
            ("video/mp4", "movie.mp4", "video"),
        ],
    )
    def test_routes_known_media_content_types(self, content_type, filename, expected):
        assert classify_upload_file(_make_upload_file(filename, content_type)) == expected

    @pytest.mark.parametrize(
        "content_type, filename, expected",
        [
            ("IMAGE/PNG; charset=binary", "img.png", "image"),
            ("Audio/MPEG; codecs=mp3", "clip.mp3", "audio"),
            ("Video/MP4; codecs=h264", "movie.mp4", "video"),
            ("Text/Markdown; charset=utf-8", "README.md", "document"),
        ],
    )
    def test_routes_normalized_content_types(self, content_type, filename, expected):
        assert classify_upload_file(_make_upload_file(filename, content_type)) == expected

    @pytest.mark.parametrize("filename, content_type", DOCUMENT_FORMATS)
    def test_all_document_content_types_route_to_document(self, filename, content_type):
        assert classify_upload_file(_make_upload_file(filename, content_type)) == "document"

    @pytest.mark.parametrize("filename, _content_type", DOCUMENT_FORMATS)
    @pytest.mark.parametrize("ambiguous", ["application/octet-stream", "", None])
    def test_documents_fall_back_to_extension(self, filename, _content_type, ambiguous):
        """Browsers often send documents (e.g. .md, .pptx) as octet-stream/empty rather than the real MIME."""
        assert classify_upload_file(_make_upload_file(filename, ambiguous)) == "document"

    @pytest.mark.parametrize(
        "filename, expected",
        [
            ("PHOTO.JPG", "image"),
            ("track.MP3", "audio"),
            ("clip.MOV", "video"),
            ("Report.Final.PDF", "document"),
        ],
    )
    @pytest.mark.parametrize("ambiguous", ["application/octet-stream", "APPLICATION/OCTET-STREAM", "", None])
    def test_media_falls_back_to_case_insensitive_extension(self, filename, expected, ambiguous):
        assert classify_upload_file(_make_upload_file(filename, ambiguous)) == expected

    def test_markdown_alternate_extension(self):
        assert classify_upload_file(_make_upload_file("README.markdown", "application/octet-stream")) == "document"

    def test_unsupported_type_returns_none(self):
        """Genuinely unsupported files must still be rejected (router raises 400)."""
        assert classify_upload_file(_make_upload_file("archive.zip", "application/zip")) is None
        assert classify_upload_file(_make_upload_file("mystery.xyz", "application/octet-stream")) is None
        assert classify_upload_file(_make_upload_file("noext", "application/octet-stream")) is None

    def test_specific_content_type_not_overridden_by_extension(self):
        """A recognised content type is trusted even if the extension disagrees."""
        # An image content type with a misleading .txt name is still an image.
        assert classify_upload_file(_make_upload_file("photo.txt", "image/png")) == "image"


class TestProcessDocument:
    """process_document must build a FileMedia with a mime_type accepted by File.valid_mime_types()."""

    @pytest.mark.parametrize("filename, content_type", DOCUMENT_FORMATS)
    def test_known_content_type_is_preserved(self, filename, content_type):
        result = process_document(_make_upload_file(filename, content_type, b"data"))
        assert result is not None
        assert result.mime_type == content_type

    @pytest.mark.parametrize("filename, content_type", DOCUMENT_FORMATS)
    def test_octet_stream_recovers_mime_from_extension(self, filename, content_type):
        """When the browser sends a generic content type, mime_type is recovered from the extension."""
        result = process_document(_make_upload_file(filename, "application/octet-stream", b"data"))
        assert result is not None
        assert result.mime_type == content_type
        assert result.format == filename.rsplit(".", 1)[-1]

    def test_empty_file_raises(self):
        with pytest.raises(HTTPException) as exc_info:
            process_document(_make_upload_file("notes.md", "text/markdown", b""))
        assert exc_info.value.status_code == 400

    def test_normalizes_mime_type(self):
        result = process_document(_make_upload_file("notes.md", "Text/Markdown; charset=utf-8", b"data"))
        assert result is not None
        assert result.mime_type == "text/markdown"


class TestProcessMedia:
    @pytest.mark.parametrize(
        "processor, filename, content_type, expected_mime_type",
        [
            (process_image, "PHOTO.JPG", "APPLICATION/OCTET-STREAM", "image/jpeg"),
            (process_audio, "track.MP3", "application/octet-stream", "audio/mpeg"),
            (process_video, "clip.MOV", "", "video/quicktime"),
            (process_image, "photo.png", "IMAGE/PNG; charset=binary", "image/png"),
        ],
    )
    def test_processors_resolve_canonical_mime_type(self, processor, filename, content_type, expected_mime_type):
        result = processor(_make_upload_file(filename, content_type, b"data"))
        assert result.mime_type == expected_mime_type

    def test_process_media_uploads_returns_grouped_media(self):
        result = process_media_uploads(
            [
                _make_upload_file("PHOTO.JPG", "application/octet-stream", b"img"),
                _make_upload_file("track.MP3", "application/octet-stream", b"audio"),
                _make_upload_file("clip.MOV", "application/octet-stream", b"video"),
                _make_upload_file("Report.Final.PDF", "APPLICATION/OCTET-STREAM", b"pdf"),
            ]
        )

        assert [image.mime_type for image in result.images] == ["image/jpeg"]
        assert [audio.mime_type for audio in result.audio] == ["audio/mpeg"]
        assert [video.mime_type for video in result.videos] == ["video/quicktime"]
        assert [file.mime_type for file in result.files] == ["application/pdf"]

    def test_process_media_uploads_rejects_unsupported_file(self):
        with pytest.raises(HTTPException) as exc_info:
            process_media_uploads([_make_upload_file("archive.zip", "application/zip", b"data")])

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == "Unsupported file type"

    def test_process_media_uploads_rejects_empty_file(self):
        with pytest.raises(HTTPException) as exc_info:
            process_media_uploads([_make_upload_file("empty.png", "image/png", b"")])

        assert exc_info.value.status_code == 400


class TestDocumentMimeTypesConsistency:
    """Guards the invariant that broke .msg: every accepted document type must be valid for FileMedia."""

    @pytest.mark.parametrize("mime_type", sorted(DOCUMENT_MIME_TYPES))
    def test_every_document_mime_type_is_valid_for_filemedia(self, mime_type):
        """If a type is in DOCUMENT_MIME_TYPES but not File.valid_mime_types(), uploads of that type
        return 200 but the file is silently dropped during FileMedia construction."""
        assert mime_type in File.valid_mime_types(), (
            f"{mime_type} is accepted by the upload routers but rejected by File.valid_mime_types(), "
            "so the file would be silently dropped. Add it to File.valid_mime_types()."
        )

    def test_constructing_filemedia_with_each_document_mime_type_succeeds(self):
        for mime_type in DOCUMENT_MIME_TYPES:
            # Should not raise.
            File(content=b"data", mime_type=mime_type)

    def test_filemedia_normalizes_mime_type(self):
        assert File(content=b"data", mime_type="TEXT/PLAIN; charset=utf-8").mime_type == "text/plain"


class TestMediaValidationSourceOfTruth:
    @pytest.mark.parametrize(
        "media_cls, filename, mime_type",
        [
            (Image, "photo.jpg", "image/jpeg"),
            (Audio, "track.mp3", "audio/mpeg"),
            (Video, "clip.mov", "video/quicktime"),
            (File, "notes.md", "text/markdown"),
        ],
    )
    def test_media_classes_resolve_extensions_and_mime_types(self, media_cls, filename, mime_type):
        extension = filename.rsplit(".", 1)[-1]

        assert media_cls.mime_type_for_extension(extension) == mime_type
        assert media_cls.supports_mime_type(mime_type.upper()) is True
