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
  askStatus.className = 'status';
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
    const body = await resp.json().catch(() => ({}));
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
