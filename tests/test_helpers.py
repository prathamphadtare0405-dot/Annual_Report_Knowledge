import os

import pytest

from core.models import ABSTENTION_MESSAGE, Answer
from utils.helpers import (InvalidUploadError, normalize_text, safe_display_name,
                           temp_pdf, validate_pdf_upload)


def test_valid_pdf_passes():
    validate_pdf_upload(b"%PDF-1.7\n...", max_bytes=1000)


@pytest.mark.parametrize("data", [b"", b"hello world", b"PK\x03\x04zip"])
def test_invalid_files_rejected(data):
    with pytest.raises(InvalidUploadError):
        validate_pdf_upload(data, max_bytes=1000)


def test_oversize_rejected():
    with pytest.raises(InvalidUploadError):
        validate_pdf_upload(b"%PDF-" + b"0" * 2000, max_bytes=1000)


def test_temp_pdf_deleted_even_on_error():
    with pytest.raises(RuntimeError):
        with temp_pdf(b"%PDF-x") as path:
            assert os.path.exists(path)
            saved = path
            raise RuntimeError
    assert not os.path.exists(saved)


def test_safe_display_name():
    assert safe_display_name("..\\..\\evil/report.pdf") == "report.pdf"
    assert safe_display_name("") == "document.pdf"


def test_normalize_text():
    assert normalize_text("a   b\n\tc − 5") == "a b c - 5"


def test_abstain_answer_uses_exact_message():
    a = Answer.abstain()
    assert a.text == "Information not found in the provided document"
    assert a.text == ABSTENTION_MESSAGE
    assert a.found is False and a.citations == []
