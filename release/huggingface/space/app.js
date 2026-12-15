import { GENRES, resizeBilinear, toCHW, extractFeatures, linearPredict } from './engine.js';

const ORG = 'https://huggingface.co/judging-book-covers';
const CONFIG = {
  resnetUrl: `${ORG}/book-cover-genre-resnet18/resolve/main/resnet18_book_genre.onnx`,
  cnnUrl: `${ORG}/book-cover-genre-cnn/resolve/main/cnn_book_genre.onnx`,
  testCsvUrl: 'https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre/resolve/main/test.csv',
  linearUrl: 'linear_weights.json',
  ortWasm: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
  ...(window.DEMO_CONFIG || {}),
};
const KEYS = ['fantasy', 'horror', 'science_fiction', 'thriller_mystery', 'romance',
  'memoir_biography', 'history', 'comics_graphic_novels', 'self_help_psychology'];
const MODELS = ['resnet', 'cnn', 'linear'];

const $ = (id) => document.getElementById(id);
const coverCanvas = $('coverCanvas'), camCanvas = $('camCanvas');
const state = { books: [], models: null, current: null, tally: { you: 0, resnet: 0, cnn: 0, linear: 0 } };

// ---------- loading ----------

async function downloadOnce(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onBytes(value.length);
    }
  } catch (e) {
    onBytes(-got); // give back the progress of the failed attempt
    throw e;
  }
  return new Blob(chunks);
}

// Models are kept in the browser's Cache Storage, so a second visit does not download them again,
// and a dropped connection retries the file instead of failing the whole demo.
async function fetchWithProgress(url, onBytes) {
  const cache = await caches.open('book-cover-models-v1').catch(() => null);
  const hit = cache && await cache.match(url);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    onBytes(bytes.length);
    return bytes;
  }
  for (let attempt = 1; ; attempt++) {
    try {
      const blob = await downloadOnce(url, onBytes);
      if (cache) await cache.put(url, new Response(blob)).catch(() => {});
      return new Uint8Array(await blob.arrayBuffer());
    } catch (e) {
      if (attempt === 4) throw e;
      await new Promise((r) => setTimeout(r, 1500 * attempt));
    }
  }
}

async function loadModels() {
  ort.env.wasm.wasmPaths = CONFIG.ortWasm;
  ort.env.wasm.numThreads = 1;
  let loaded = 0;
  const total = 50.5e6;
  const tick = (n) => {
    loaded += n;
    const pct = Math.min(99, Math.round((100 * loaded) / total));
    $('loadingFill').style.width = `${pct}%`;
    $('loadingNote').textContent = `${pct}% of about 50 MB, downloaded once. Everything then runs in your browser.`;
  };
  const [resnetBytes, cnnBytes, linear] = await Promise.all([
    fetchWithProgress(CONFIG.resnetUrl, tick),
    fetchWithProgress(CONFIG.cnnUrl, tick),
    fetch(CONFIG.linearUrl).then((r) => r.json()),
  ]);
  const [resnet, cnn] = await Promise.all([
    ort.InferenceSession.create(resnetBytes), ort.InferenceSession.create(cnnBytes)]);
  return { resnet, cnn, linear };
}

function parseCsv(text) {
  const rows = [];
  let row = [], field = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(field); field = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); rows.push(row); row = []; field = '';
    } else field += ch;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [head, ...body] = rows.filter((r) => r.length > 1);
  return body.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}

// ---------- prediction ----------

async function predict(rgba, w, h) {
  const { resnet, cnn, linear } = state.models;
  const small = resizeBilinear(rgba, w, h, 100, 150, 4);
  const large = resizeBilinear(rgba, w, h, 160, 240, 4);
  const r = await resnet.run({ image: new ort.Tensor('float32', toCHW(large, 160, 240), [1, 3, 240, 160]) });
  const c = await cnn.run({ image: new ort.Tensor('float32', toCHW(small, 100, 150), [1, 3, 150, 100]) });
  const resnetProbs = Array.from(r.probs.data);
  const top = resnetProbs.indexOf(Math.max(...resnetProbs));
  const cam = Array.from(r.cams.data.slice(top * 40, top * 40 + 40)); // 8 x 5 map for the predicted genre
  return {
    resnet: resnetProbs,
    cnn: Array.from(c.probs.data),
    linear: linearPredict(extractFeatures(small), linear),
    cam,
  };
}

function turbo(t) {
  // polynomial approximation of the Turbo colormap (Google, 2019)
  const c = (k) => Math.round(255 * Math.min(1, Math.max(0, k)));
  return [
    c(0.13572 + t * (4.6154 + t * (-42.6603 + t * (132.1311 + t * (-152.9424 + t * 59.2864))))),
    c(0.09140 + t * (2.1942 + t * (4.8430 + t * (-14.1850 + t * (4.2773 + t * 2.8296))))),
    c(0.10667 + t * (12.6419 + t * (-60.5820 + t * (110.3628 + t * (-89.9031 + t * 27.3482))))),
  ];
}

function drawCam(cam) {
  const pos = cam.map((v) => Math.max(v, 0));
  const lo = Math.min(...pos), hi = Math.max(...pos);
  const small = document.createElement('canvas');
  small.width = 5; small.height = 8;
  const img = small.getContext('2d').createImageData(5, 8);
  pos.forEach((v, i) => {
    // classic Grad-CAM look: blue where the model did not look, red where it looked the most
    const t = hi > lo ? (v - lo) / (hi - lo) : 0;
    img.data.set([...turbo(t), Math.round(255 * (0.6 + 0.25 * t))], i * 4);
  });
  small.getContext('2d').putImageData(img, 0, 0);
  const ctx = camCanvas.getContext('2d');
  ctx.clearRect(0, 0, camCanvas.width, camCanvas.height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(small, 0, 0, camCanvas.width, camCanvas.height);
}

// ---------- rendering ----------

function setStatus(text) { $('status').textContent = text; }

function showImage(bitmap) {
  const ctx = coverCanvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, coverCanvas.width, coverCanvas.height); // stretched to 2:3, as the models see it
  $('coverEmpty').hidden = true;
  const full = document.createElement('canvas');
  full.width = bitmap.width; full.height = bitmap.height;
  const fctx = full.getContext('2d');
  fctx.drawImage(bitmap, 0, 0);
  return fctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
}

function renderModels(results, truth) {
  for (const name of MODELS) {
    const probs = results[name];
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    const list = document.querySelector(`.model[data-model='${name}'] .bars`);
    list.innerHTML = '';
    for (const [p, i] of order) {
      const li = document.createElement('li');
      if (i === truth) li.classList.add('is-true');
      li.innerHTML = `<span class="name">${GENRES[i]}</span><span class="track"><span class="fill"></span></span><span class="pct">${Math.round(p * 100)}%</span>`;
      list.append(li);
      requestAnimationFrame(() => { li.querySelector('.fill').style.width = `${Math.max(p * 100, 1)}%`; });
    }
  }
  $('models').hidden = false;
  drawCam(results.cam);
  $('camToggleWrap').hidden = false;
}

function resetPanels() {
  $('models').hidden = true;
  $('answerPanel').hidden = true;
  $('camToggleWrap').hidden = true;
  $('camToggle').checked = false;
  camCanvas.classList.remove('on');
  $('camLegend').hidden = true;
  camCanvas.getContext('2d').clearRect(0, 0, camCanvas.width, camCanvas.height);
}

function buildGenreButtons() {
  const box = $('genreButtons');
  GENRES.forEach((g, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = g;
    b.addEventListener('click', () => reveal(i));
    box.append(b);
  });
}

function setGuessEnabled(on) {
  for (const b of $('genreButtons').children) b.disabled = !on;
  $('revealBtn').disabled = !on;
  $('revealBtn').hidden = state.current ? state.current.revealed || state.current.pending : false;
}

// ---------- flows ----------

async function nextBook() {
  if (!state.books.length) return;
  resetPanels();
  $('guessPanel').hidden = false;
  for (const b of $('genreButtons').children) b.classList.remove('picked');
  setGuessEnabled(false);
  $('nextBtn').disabled = true;
  setStatus('Pulling a book from the test set…');
  for (let attempt = 0; attempt < 5; attempt++) {
    const book = state.books[Math.floor(Math.random() * state.books.length)];
    try {
      const res = await fetch(`${book.cover_url}?default=false`);
      if (!res.ok) continue;
      const bitmap = await createImageBitmap(await res.blob());
      const rgba = showImage(bitmap);
      state.current = { book, rgba, w: bitmap.width, h: bitmap.height, results: null, revealed: false };
      setGuessEnabled(true);
      $('nextBtn').disabled = false;
      setStatus(state.models ? 'Make your guess.' : '');
      if (state.models) state.current.results = await predict(rgba, bitmap.width, bitmap.height);
      return;
    } catch (e) { /* try another book */ }
  }
  $('nextBtn').disabled = false;
  setStatus('Open Library did not send a cover. Try the next book.');
}

async function reveal(guess) {
  const cur = state.current;
  if (!cur || cur.revealed || cur.pending) return;
  cur.pending = true; // one guess per book: ignore further clicks while we wait
  if (guess !== undefined) $('genreButtons').children[guess].classList.add('picked');
  setGuessEnabled(false);
  if (!state.models) {
    setStatus('Guess saved. The answer appears as soon as the models finish loading.');
    await modelsReady;
    if (!state.models) { cur.pending = false; setGuessEnabled(true); return; }
  }
  cur.revealed = true;
  cur.results = cur.results || await predict(cur.rgba, cur.w, cur.h);
  const truth = KEYS.indexOf(cur.book.genre);
  let verdict = '';
  if (guess !== undefined) {
    const right = guess === truth;
    if (right) state.tally.you++;
    verdict = right ? '<span class="verdict-right">You got it.</span> ' : '<span class="verdict-wrong">Not quite.</span> ';
  }
  $('truth').innerHTML = `${verdict}It's ${GENRES[truth].toLowerCase()}.`;
  const year = cur.book.first_publish_year ? ` (${cur.book.first_publish_year})` : '';
  const author = cur.book.author_name ? ` by ${escapeHtml(cur.book.author_name)}` : '';
  $('bookMeta').innerHTML = `<cite>${escapeHtml(cur.book.title)}</cite>${author}${year}`;
  $('answerPanel').hidden = false;
  for (const m of MODELS) {
    const p = cur.results[m];
    if (p.indexOf(Math.max(...p)) === truth) state.tally[m]++;
  }
  updateTally();
  renderModels(cur.results, truth);
  setStatus('');
}

async function onUpload(file) {
  if (!file) return;
  resetPanels();
  $('guessPanel').hidden = true;
  setStatus('Reading your image…');
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const rgba = showImage(bitmap);
    state.current = { book: null, revealed: true };
    if (!state.models) { setStatus('Waiting for the models to finish loading…'); await modelsReady; }
    if (!state.models) return;
    const results = await predict(rgba, bitmap.width, bitmap.height);
    $('truth').textContent = 'Your cover';
    $('bookMeta').textContent = 'The image stays in your browser. Flat, front-facing covers work best.';
    $('answerPanel').hidden = false;
    renderModels(results, -1);
    setStatus('');
  } catch (e) {
    setStatus('That file could not be read as an image. Try a JPG or PNG.');
  }
}

function updateTally() {
  const n = document.querySelectorAll('#tally td');
  n.forEach((td) => { td.textContent = state.tally[td.dataset.who]; });
  $('tally').hidden = false;
}

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

// ---------- start ----------

buildGenreButtons();
setGuessEnabled(false);
const demoParts = document.querySelectorAll('.cover-column, .play-column');
demoParts.forEach((el) => { el.inert = true; }); // no clicks or keyboard focus behind the loading screen
$('nextBtn').addEventListener('click', nextBook);
$('revealBtn').addEventListener('click', () => reveal(undefined));
$('fileInput').addEventListener('change', (e) => { onUpload(e.target.files[0]); e.target.value = ''; });
$('camToggle').addEventListener('change', (e) => {
  camCanvas.classList.toggle('on', e.target.checked);
  $('camLegend').hidden = !e.target.checked;
});

const modelsReady = loadModels().then(async (m) => {
  state.models = m;
  $('loading').hidden = true; // the demo is usable only once the models are ready
  demoParts.forEach((el) => { el.inert = false; });
  const cur = state.current;
  setStatus(cur && cur.pending ? 'Checking your guess…' : cur && !cur.revealed ? 'Make your guess.' : '');
  if (state.current && state.current.book && !state.current.results)
    state.current.results = await predict(state.current.rgba, state.current.w, state.current.h);
}).catch((e) => {
  $('loadingNote').textContent = 'The models could not be loaded. Check your connection and reload the page.';
  setStatus('The models could not be loaded. Check your connection and reload the page.');
  console.error(e);
});

fetch(CONFIG.testCsvUrl).then((r) => r.text()).then((t) => { state.books = parseCsv(t); nextBook(); })
  .catch(() => setStatus('The list of test books could not be loaded. You can still upload a cover.'));
