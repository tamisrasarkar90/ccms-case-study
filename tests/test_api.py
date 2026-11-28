"""API contract tests. Run: pytest -q  (needs the data pack in raw/ for the PDF cases)."""
import io
import os

import pytest
from fastapi.testclient import TestClient

from app import app
from ccms.knowledge import DEPARTMENTS

client = TestClient(app)
PDFS = os.path.join(os.path.dirname(__file__), "..", "raw", "ccms-ai-case-study", "petitions")
have_pdfs = pytest.mark.skipif(not os.path.isdir(PDFS), reason="data pack not present")


def post(name):
    with open(os.path.join(PDFS, name), "rb") as f:
        return client.post("/api/classify", files={"file": ("x.pdf", f, "application/pdf")})


def check_contract(j):
    assert set(j) == {"party", "department", "confidence", "needs_review", "evidence", "reason"}
    assert j["party"] in ("State", "Central", "Private")
    assert j["department"] is None or j["department"] in DEPARTMENTS
    assert 0.0 <= j["confidence"] <= 1.0
    assert isinstance(j["needs_review"], bool)
    if j["party"] != "State":
        assert j["department"] is None


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_rejects_non_pdf():
    r = client.post("/api/classify", files={"file": ("a.txt", io.BytesIO(b"hello"), "text/plain")})
    assert r.status_code == 400


def test_missing_field():
    assert client.post("/api/classify").status_code == 422


def test_damaged_pdf_goes_to_review():
    r = client.post("/api/classify", files={"file": ("a.pdf", io.BytesIO(b"%PDF-1.4 broken"), "application/pdf")})
    j = r.json()
    check_contract(j)
    assert j["needs_review"] is True


@have_pdfs
@pytest.mark.parametrize("name,party,dept", [
    ("B01-0001.pdf", "State", "Housing and Urban Development"),   # short title hides the department
    ("B90-0069.pdf", "Private", None),                            # 'Tamil Nadu Mercantile Bank' is private
    ("B91-0004.pdf", "Central", None),                            # passport
    ("B99-0001.pdf", "State", "Health and Family Welfare"),       # label has no department; text does
    ("B90-0004.pdf", "State", "Human Resource Management"),       # labelled Private, but State officers are respondents
])
def test_known_cases(name, party, dept):
    j = post(name).json()
    check_contract(j)
    assert j["party"] == party
    assert j["department"] == dept
    assert j["evidence"]


@have_pdfs
def test_mixed_union_and_state_is_flagged():
    j = post("B91-0001.pdf").json()
    check_contract(j)
    assert j["needs_review"] is True
