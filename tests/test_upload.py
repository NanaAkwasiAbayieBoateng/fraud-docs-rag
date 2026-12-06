"""Tests for the web UI (GET /) and document upload (POST /upload).

Uploads run through the real extraction/chunk/embed path with the fake
client, so no Ollama or network is needed — same pattern as test_api.py.
"""

import pytest
from fastapi.testclient import TestClient

from rag_app.index import HybridIndex
from rag_app.main import create_app
from rag_app.ollama_client import FakeOllamaClient, OllamaError

UPLOAD_TEXT = (
    "## Romance scams\n\n"
    "Romance scammers build fake relationships on dating sites, then invent "
    "emergencies and ask victims to send money by wire transfer or gift cards."
)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("RAG_UPLOAD_MAX_MB", raising=False)
    fake = FakeOllamaClient()
    app = create_app(client=fake, index=HybridIndex(), refusal_threshold=0.25, log_path="")
    return TestClient(app)


def test_home_serves_upload_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert 'id="drop"' in resp.text
    assert "/static/styles.css" in resp.text
    assert "/static/app.js" in resp.text


def test_home_has_history_section(client):
    resp = client.get("/")
    assert 'id="history"' in resp.text
    assert 'id="clearHistory"' in resp.text


def test_static_assets_are_served(client):
    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "#drop" in css.text
    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "/upload" in js.text
    assert "/ask" in js.text
    assert "renderHistory" in js.text


def test_upload_txt_then_ask_about_it(client):
    resp = client.post(
        "/upload",
        files={"file": ("romance.md", UPLOAD_TEXT.encode(), "text/markdown")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "romance.md"
    assert body["chunks"] >= 1
    assert body["characters"] == len(UPLOAD_TEXT)

    health = client.get("/health").json()
    assert "romance.md" in health["sources"]
    assert health["chunks"] == body["chunks"]

    ask = client.post(
        "/ask",
        json={
            "question": "How do romance scammers ask victims to send money?",
            "source": "romance.md",
        },
    )
    answer = ask.json()
    assert answer["refused"] is False
    assert answer["citations"]
    assert all(c["source"] == "romance.md" for c in answer["citations"])


def test_upload_same_name_twice_gets_unique_source(client):
    files = {"file": ("notes.txt", UPLOAD_TEXT.encode(), "text/plain")}
    first = client.post("/upload", files=files).json()
    second = client.post("/upload", files=files).json()
    assert first["source"] == "notes.txt"
    assert second["source"] == "notes (2).txt"


def test_upload_rejects_legacy_word_doc(client):
    resp = client.post(
        "/upload",
        files={"file": ("old.doc", b"\xd0\xcf\x11\xe0 fake", "application/msword")},
    )
    assert resp.status_code == 400
    assert "unsupported document format" in resp.json()["detail"]


def test_upload_rejects_file_with_no_text(client):
    resp = client.post(
        "/upload",
        files={"file": ("blank.txt", b"   \n  ", "text/plain")},
    )
    assert resp.status_code == 400
    assert "no readable text" in resp.json()["detail"]


def test_upload_rejects_oversized_file(monkeypatch):
    monkeypatch.setenv("RAG_UPLOAD_MAX_MB", "0.0001")  # ~100 bytes
    fake = FakeOllamaClient()
    app = create_app(client=fake, index=HybridIndex(), refusal_threshold=0.25, log_path="")
    tc = TestClient(app)
    resp = tc.post(
        "/upload",
        files={"file": ("big.txt", UPLOAD_TEXT.encode(), "text/plain")},
    )
    assert resp.status_code == 413


def test_upload_csv_is_indexed(client):
    csv_text = "code,meaning\nK78,Customer says the payment was a scam\n"
    resp = client.post(
        "/upload",
        files={"file": ("codes.csv", csv_text.encode(), "text/csv")},
    )
    assert resp.status_code == 200
    assert resp.json()["source"] == "codes.csv"
    assert resp.json()["chunks"] >= 1


def test_upload_returns_502_when_ollama_embed_fails():
    class FailingEmbedClient(FakeOllamaClient):
        def embed(self, texts):
            raise OllamaError("Ollama request failed: unreachable")

    tc = TestClient(create_app(client=FailingEmbedClient(), index=HybridIndex(), log_path=""))
    resp = tc.post(
        "/upload",
        files={"file": ("notes.txt", UPLOAD_TEXT.encode(), "text/plain")},
    )
    assert resp.status_code == 502
    assert "unreachable" in resp.json()["detail"]


def test_upload_aes_encrypted_pdf_succeeds(client, tmp_path):
    from pathlib import Path
    from pypdf import PdfReader, PdfWriter

    fixture_pdf = Path(__file__).parent / "fixtures" / "guidance.pdf"
    writer = PdfWriter()
    writer.append(PdfReader(str(fixture_pdf)))
    writer.encrypt(user_password="", owner_password="owner-secret", algorithm="AES-256")
    pdf_path = tmp_path / "Transcript (1).pdf"
    with pdf_path.open("wb") as fh:
        writer.write(fh)

    resp = client.post(
        "/upload",
        files={"file": ("Transcript (1).pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "Transcript (1).pdf"
    assert body["chunks"] >= 1
