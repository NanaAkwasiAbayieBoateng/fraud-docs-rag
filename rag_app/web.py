"""The browser UI: one self-contained HTML page, served at GET /.

No build step, no framework, no external assets — the page is a single
string constant so it ships inside the package (and the Docker image)
with zero static-file configuration. It talks to the same JSON API the
tests exercise:

- ``POST /upload``  — multipart form, one document; returns the source
  name the document was indexed under.
- ``POST /ask``     — answers from the corpus, optionally restricted to
  one source; the page restricts to the uploaded document by default.
- ``GET /health``   — lists the indexed sources for the "search all
  documents" view.

A history section under the ask box keeps every question asked on the
page — question, answer or refusal, citations, time, and scope —
newest first, with a clear button. It is client-side only: a reload
wipes it, by design; the durable record is the server's query log.

Uploading is deliberately session-less: the document joins the shared
index under its file name (suffixed if the name is taken), exactly as
if it had been in the docs folder at ingest time. Citations therefore
look the same whether a passage came from the shipped corpus or from
an upload.
"""

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fraud Docs RAG — Upload &amp; Ask</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    margin: 0; padding: 2rem 1rem; line-height: 1.5;
  }
  main { max-width: 760px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
  p.sub { opacity: 0.75; margin-top: 0; }
  section {
    border: 1px solid rgba(128,128,128,0.35); border-radius: 10px;
    padding: 1rem 1.25rem; margin: 1rem 0;
  }
  section h2 { font-size: 1.05rem; margin-top: 0; }
  #drop {
    border: 2px dashed rgba(128,128,128,0.5); border-radius: 10px;
    padding: 1.25rem; text-align: center; cursor: pointer;
  }
  #drop.over { border-color: #4a7ddb; }
  input[type="text"], textarea {
    width: 100%; padding: 0.55rem; border-radius: 6px;
    border: 1px solid rgba(128,128,128,0.5); font: inherit;
    background: transparent; color: inherit;
  }
  button {
    font: inherit; padding: 0.55rem 1.1rem; border-radius: 6px;
    border: 0; background: #4a7ddb; color: #fff; cursor: pointer;
  }
  button:disabled { opacity: 0.5; cursor: default; }
  .row { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; }
  .status { min-height: 1.4em; }
  .ok { color: #2e9e5b; } .err { color: #d9534f; }
  #answer { white-space: pre-wrap; }
  .citation {
    border-left: 3px solid #4a7ddb; padding: 0.25rem 0.75rem;
    margin: 0.5rem 0; opacity: 0.9; font-size: 0.92rem;
  }
  .citation b { opacity: 1; }
  label.check { display: flex; gap: 0.4rem; align-items: center; font-size: 0.95rem; }
  small { opacity: 0.7; }
  .entry { border-top: 1px solid rgba(128,128,128,0.3); padding: 0.75rem 0; }
  .entry:first-of-type { border-top: 0; }
  .entry .q { font-weight: 600; }
  .entry .meta { font-size: 0.85rem; opacity: 0.7; }
  .entry .a { white-space: pre-wrap; margin-top: 0.25rem; }
  button.secondary { background: transparent; color: inherit; border: 1px solid rgba(128,128,128,0.5); }
</style>
</head>
<body>
<main>
  <h1>Fraud Docs RAG</h1>
  <p class="sub">Upload a document, then ask questions answered only from
  what you uploaded — with citations, and a refusal when the document
  doesn't cover the question.</p>

  <section>
    <h2>1. Upload a document</h2>
    <div id="drop">
      <p>Drop a file here or click to choose<br>
      <small>.md, .txt, .pdf, .docx, .xlsx, .csv — max 10 MB</small></p>
      <input type="file" id="file" hidden
             accept=".md,.txt,.pdf,.docx,.xlsx,.csv">
    </div>
    <p class="status" id="uploadStatus"></p>
  </section>

  <section>
    <h2>2. Ask a question</h2>
    <div class="row">
      <textarea id="question" rows="2"
        placeholder="e.g. What should staff do when a customer reports an authorised push payment scam?"></textarea>
    </div>
    <div class="row" style="margin-top:0.6rem">
      <button id="askBtn" disabled>Ask</button>
      <label class="check">
        <input type="checkbox" id="allDocs">
        Search all documents, not just the upload
      </label>
    </div>
    <p class="status" id="askStatus"></p>
    <div id="answer"></div>
    <div id="citations"></div>
  </section>

  <section>
    <h2>3. History</h2>
    <p class="sub">Every question asked on this page, newest first.
    Kept in the page only — reload and it's gone; the server-side
    record is the query log.</p>
    <div id="history"><p class="sub" id="historyEmpty">No questions yet.</p></div>
    <div class="row" style="margin-top:0.6rem">
      <button id="clearHistory" class="secondary" disabled>Clear history</button>
    </div>
  </section>
</main>
<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const uploadStatus = document.getElementById('uploadStatus');
const askBtn = document.getElementById('askBtn');
const askStatus = document.getElementById('askStatus');
const answerEl = document.getElementById('answer');
const citationsEl = document.getElementById('citations');
let uploadedSource = null;
const historyEl = document.getElementById('history');
const clearBtn = document.getElementById('clearHistory');
const historyEntries = [];

function esc(s) {
  return String(s).replace(/[&<>"']/g, c =>
    ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

function citationsHtml(citations) {
  return citations.map((c, i) =>
    '<div class="citation"><b>[' + (i + 1) + '] ' + esc(c.source) +
    '</b> (chunk ' + c.chunk_index + ', score ' + c.score.toFixed(2) +
    ')<br>' + esc(c.excerpt) + '…</div>').join('');
}

function renderHistory() {
  clearBtn.disabled = historyEntries.length === 0;
  if (!historyEntries.length) {
    historyEl.innerHTML = '<p class="sub">No questions yet.</p>';
    return;
  }
  historyEl.innerHTML = historyEntries.map(e =>
    '<div class="entry">' +
    '<div class="q">' + esc(e.question) + '</div>' +
    '<div class="meta">' + esc(e.when) + ' · ' + esc(e.scope) +
    (e.refused ? ' · refused (best score ' + e.best_score.toFixed(2) + ')' : '') +
    '</div>' +
    '<div class="a">' + esc(e.answer) + '</div>' +
    citationsHtml(e.citations) +
    '</div>').join('');
}

clearBtn.addEventListener('click', () => {
  historyEntries.length = 0;
  renderHistory();
});

drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => {
  e.preventDefault(); drop.classList.remove('over');
  if (e.dataTransfer.files.length) upload(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) upload(fileInput.files[0]);
});

async function upload(file) {
  uploadStatus.textContent = 'Uploading and indexing ' + file.name + '…';
  uploadStatus.className = 'status';
  const form = new FormData();
  form.append('file', file);
  try {
    const resp = await fetch('/upload', { method: 'POST', body: form });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || ('HTTP ' + resp.status));
    uploadedSource = body.source;
    uploadStatus.textContent =
      'Indexed as "' + body.source + '" — ' + body.chunks +
      ' chunk(s) from ' + body.characters + ' characters. You can ask questions now.';
    uploadStatus.className = 'status ok';
    askBtn.disabled = false;
  } catch (err) {
    uploadStatus.textContent = 'Upload failed: ' + err.message;
    uploadStatus.className = 'status err';
  }
}

askBtn.addEventListener('click', ask);
document.getElementById('question').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) ask();
});

async function ask() {
  const question = document.getElementById('question').value.trim();
  if (!question) return;
  askStatus.textContent = 'Searching…';
  answerEl.textContent = '';
  citationsEl.innerHTML = '';
  const payload = { question: question };
  const scoped = !document.getElementById('allDocs').checked && uploadedSource;
  if (scoped) {
    payload.source = uploadedSource;
  }
  try {
    const resp = await fetch('/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || ('HTTP ' + resp.status));
    askStatus.textContent = body.refused
      ? 'No answer — the documents do not cover this (best match score ' +
        body.best_score.toFixed(2) + ', below the refusal threshold).'
      : '';
    answerEl.textContent = body.answer;
    citationsEl.innerHTML = citationsHtml(body.citations);
    historyEntries.unshift({
      question: question,
      answer: body.answer,
      citations: body.citations,
      refused: body.refused,
      best_score: body.best_score,
      scope: scoped ? 'document: ' + uploadedSource : 'all documents',
      when: new Date().toLocaleTimeString()
    });
    renderHistory();
  } catch (err) {
    askStatus.textContent = 'Ask failed: ' + err.message;
    askStatus.className = 'status err';
  }
}
</script>
</body>
</html>
"""
