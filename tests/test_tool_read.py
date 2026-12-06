# -*- coding: utf-8 -*-
# Copyright (c) 2026 Jifeng Wu
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

"""Tests for the read tool's offset/limit line selection logic."""

import os

from chatrepl import run_tool, tool_read


PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06"
    b"\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\xdac\xfc\xcf\xc0P\x0f\x00\x04\x85"
    b"\x01\x80\x84\xa9\x8c!\x00\x00\x00\x00IEND\xaeB`\x82"
)


def write_bytes(directory, name, content):
    path = os.path.join(str(directory), name)
    with open(path, "wb") as handle:
        handle.write(content)
    return path


def test_tool_read_full_file(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\nline2\nline3\n")
    result = tool_read(path)
    assert result.text == "line1\nline2\nline3\n"
    assert result.image_urls == []


def test_tool_read_with_limit_returns_remaining_hint(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\nline2\nline3\n")
    result = tool_read(path, offset=2, limit=1)
    assert result.text == "line2\n\n\n[1 more lines in file. Use offset=3 to continue.]"


def test_tool_read_offset_to_end_without_limit(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\nline2\nline3\n")
    result = tool_read(path, offset=2)
    assert result.text == "line2\nline3\n"


def test_tool_read_offset_beyond_eof(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\nline2\n")
    result = tool_read(path, offset=5)
    assert result.text == "Error: offset 5 is beyond end of file (2 lines total)"


def test_tool_read_invalid_offset(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\n")
    assert tool_read(path, offset=0).text == "Error: offset must be >= 1"


def test_tool_read_invalid_limit(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\n")
    assert tool_read(path, limit=-1).text == "Error: limit must be >= 0"


def test_tool_read_missing_file():
    result = tool_read("/nonexistent/path/file.txt")
    assert result.text.startswith("Error reading")


def test_tool_read_empty_file(tmpdir):
    path = write_bytes(tmpdir, "empty.txt", b"")
    assert tool_read(path).text == ""


def test_tool_read_empty_file_offset_beyond(tmpdir):
    path = write_bytes(tmpdir, "empty.txt", b"")
    result = tool_read(path, offset=2)
    assert result.text == "Error: offset 2 is beyond end of file (0 lines total)"


def test_tool_read_unicode(tmpdir):
    path = write_bytes(tmpdir, "uni.txt", u"\u4f60\u597d\n".encode("utf-8"))
    assert tool_read(path).text == u"\u4f60\u597d\n"


def test_tool_read_invalid_utf8_is_replaced(tmpdir):
    path = write_bytes(tmpdir, "bad.txt", b"ok\xff\n")
    result = tool_read(path)
    assert u"\ufffd" in result.text


def test_tool_read_uses_offset_default_of_one(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"only\n")
    result = tool_read(path, offset=1, limit=10)
    assert result.text == "only\n"


def test_tool_read_zero_limit_returns_hint(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"line1\nline2\nline3\n")
    result = tool_read(path, offset=1, limit=0)
    assert "more lines in file" in result.text


def test_tool_read_image_directly(tmpdir):
    path = write_bytes(tmpdir, "pixel.png", PNG_BYTES)
    result = tool_read(path)

    assert result.text == "Read image file [image/png]"
    assert len(result.image_urls) == 1
    assert result.image_urls[0].startswith("data:image/png;base64,")


def test_run_tool_reads_image_as_attachment(tmpdir):
    path = write_bytes(tmpdir, "pixel.png", PNG_BYTES)
    result = run_tool("read", {"path": path})

    assert result.text == "Read image file [image/png]"
    assert len(result.image_urls) == 1
    assert result.image_urls[0].startswith("data:image/png;base64,")


def test_run_tool_reads_text_file_as_text(tmpdir):
    path = write_bytes(tmpdir, "hello.txt", b"hello\n")
    result = run_tool("read", {"path": path})

    assert result.text == "hello\n"
    assert result.image_urls == []


def test_run_tool_image_read_error_is_reported(tmpdir):
    result = run_tool("read", {"path": os.path.join(str(tmpdir), "missing.png")})

    assert result.text.startswith("Error reading")
    assert result.image_urls == []
