// Image preprocessing and hand-crafted features, ported from Python so the browser reproduces the
// training pipeline: Pillow's bilinear resize and the scikit-image functions used by the linear model.
// Works in browsers and in Node (used by the tests).

export const GENRES = ['Fantasy', 'Horror', 'Science fiction', 'Thriller / mystery', 'Romance',
  'Memoir / biography', 'History', 'Comics / graphic novels', 'Self-help / psychology'];

// ---------- Pillow Image.resize(..., BILINEAR) for 8-bit RGB, fixed-point like libImaging ----------

const PRECISION_BITS = 32 - 8 - 2;

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = filterscale; // bilinear filter support is 1
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const k = [];
    let total = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      const w = t < 1 ? 1 - t : 0;
      k.push(w);
      total += w;
    }
    // normalize, then convert to fixed point with round-half-away-from-zero (as in libImaging)
    const kk = k.map((w) => {
      const v = total !== 0 ? w / total : 0;
      return v < 0 ? Math.trunc(-0.5 + v * (1 << PRECISION_BITS)) : Math.trunc(0.5 + v * (1 << PRECISION_BITS));
    });
    out.push({ xmin, kk });
  }
  return out;
}

const clip8 = (v) => {
  const x = Math.floor(v / (1 << PRECISION_BITS)); // arithmetic shift for possibly large values
  return x < 0 ? 0 : x > 255 ? 255 : x;
};

/** Resize an RGB(A) pixel buffer (Uint8, `channels` per pixel) to RGB `outW` x `outH`, like Pillow. */
export function resizeBilinear(src, inW, inH, outW, outH, channels = 4) {
  // horizontal pass
  let tmp = src, tmpW = inW, tmpC = channels;
  if (outW !== inW) {
    const cx = coefficients(inW, outW);
    tmp = new Uint8ClampedArray(outW * inH * 3);
    for (let y = 0; y < inH; y++) {
      for (let x = 0; x < outW; x++) {
        const { xmin, kk } = cx[x];
        for (let c = 0; c < 3; c++) {
          let ss = 1 << (PRECISION_BITS - 1);
          for (let i = 0; i < kk.length; i++) ss += src[(y * inW + xmin + i) * channels + c] * kk[i];
          tmp[(y * outW + x) * 3 + c] = clip8(ss);
        }
      }
    }
    tmpW = outW; tmpC = 3;
  }
  // vertical pass
  const out = new Uint8ClampedArray(outW * outH * 3);
  if (outH !== inH) {
    const cy = coefficients(inH, outH);
    for (let y = 0; y < outH; y++) {
      const { xmin, kk } = cy[y];
      for (let x = 0; x < outW; x++) {
        for (let c = 0; c < 3; c++) {
          let ss = 1 << (PRECISION_BITS - 1);
          for (let i = 0; i < kk.length; i++) ss += tmp[((xmin + i) * tmpW + x) * tmpC + c] * kk[i];
          out[(y * outW + x) * 3 + c] = clip8(ss);
        }
      }
    }
  } else {
    for (let i = 0; i < outW * outH; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = tmp[i * tmpC + c];
  }
  return out;
}

/** RGB uint8 (H x W x 3) -> Float32 NCHW tensor data in [0, 1]. */
export function toCHW(rgb, w, h) {
  const out = new Float32Array(3 * w * h);
  for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) out[c * w * h + i] = rgb[i * 3 + c] / 255;
  return out;
}

// ---------- hand-crafted features (scikit-image equivalents) ----------

function rgb2hsv(r, g, b) {
  const v = Math.max(r, g, b);
  const delta = v - Math.min(r, g, b);
  const s = delta === 0 ? 0 : delta / v;
  let h = 0;
  if (delta !== 0) {
    if (b === v) h = 4 + (r - g) / delta;        // later assignments win, as in skimage
    else if (g === v) h = 2 + (b - r) / delta;
    else h = (g - b) / delta;
    h /= 6;
    let r6 = h % 1; // Python float modulo: result takes the sign of the divisor
    if (r6 !== 0 && r6 < 0) r6 += 1;
    h = r6;
  }
  return [h, s, v];
}

function histogram(values, bins) {
  // np.histogram(values, bins, range=(0, 1)): last bin is closed
  const counts = new Float64Array(bins);
  for (const x of values) {
    if (x < 0 || x > 1) continue;
    let i = Math.floor(x * bins);
    if (i === bins) i = bins - 1;
    counts[i]++;
  }
  return counts;
}

function meanStd(values) {
  let m = 0;
  for (const x of values) m += x;
  m /= values.length;
  let v = 0;
  for (const x of values) v += (x - m) * (x - m);
  return [m, Math.sqrt(v / values.length)];
}

// Compensated dot product (Ogita, Rump and Oishi's Dot2): the gray value is rounded once, like the
// fused multiply-adds in NumPy's matmul, so truncation to uint8 lands on the same integer.
function twoSum(a, b) { const s = a + b, bb = s - a; return [s, (a - (s - bb)) + (b - bb)]; }
function split(a) { const c = 134217729 * a, h = c - (c - a); return [h, a - h]; }
function twoProd(a, b) {
  const p = a * b, [ah, al] = split(a), [bh, bl] = split(b);
  return [p, al * bl - (((p - ah * bh) - al * bh) - ah * bl)];
}
function dot3(x, y) {
  let [p, s] = twoProd(x[0], y[0]);
  for (let i = 1; i < 3; i++) {
    const [h, r] = twoProd(x[i], y[i]);
    const [p2, q] = twoSum(p, h);
    p = p2; s += q + r;
  }
  return p + s;
}
const GRAY = [0.2125, 0.7154, 0.0721];

function lbpUniform(gray, w, h) {
  // skimage.feature.local_binary_pattern(gray, P=8, R=1, method='uniform')
  const P = 8;
  const rp = [], cp = [];
  for (let i = 0; i < P; i++) {
    rp.push(Math.round(-Math.sin((2 * Math.PI * i) / P) * 1e5) / 1e5);
    cp.push(Math.round(Math.cos((2 * Math.PI * i) / P) * 1e5) / 1e5);
  }
  const px = (r, c) => (r < 0 || r >= h || c < 0 || c >= w ? 0 : gray[r * w + c]);
  const counts = new Float64Array(P + 2);
  const bits = new Array(P);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const center = gray[r * w + c];
      for (let i = 0; i < P; i++) {
        const rr = r + rp[i], cc = c + cp[i];
        const r0 = Math.floor(rr), c0 = Math.floor(cc), r1 = Math.ceil(rr), c1 = Math.ceil(cc);
        const dr = rr - r0, dc = cc - c0;
        const top = (1 - dc) * px(r0, c0) + dc * px(r0, c1);
        const bottom = (1 - dc) * px(r1, c0) + dc * px(r1, c1);
        bits[i] = (1 - dr) * top + dr * bottom - center >= 0 ? 1 : 0;
      }
      let changes = 0;
      for (let i = 0; i < P - 1; i++) changes += bits[i] !== bits[i + 1] ? 1 : 0;
      let code = 0;
      if (changes <= 2) for (let i = 0; i < P; i++) code += bits[i];
      else code = P + 1;
      counts[code]++;
    }
  }
  return counts;
}

function gaussianMirror(img, w, h, sigma) {
  // scipy.ndimage.gaussian_filter(img, sigma, mode='mirror', truncate=4.0), separable
  const radius = Math.trunc(4 * sigma + 0.5);
  const k = [];
  let sum = 0;
  for (let i = -radius; i <= radius; i++) { const v = Math.exp(-0.5 * (i * i) / (sigma * sigma)); k.push(v); sum += v; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const mirror = (i, n) => {
    if (n === 1) return 0;
    const period = 2 * n - 2;
    i = ((i % period) + period) % period;
    return i < n ? i : period - i;
  };
  const tmp = new Float64Array(w * h), out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -radius; j <= radius; j++) s += k[j + radius] * img[mirror(y + j, h) * w + x];
    tmp[y * w + x] = s;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -radius; j <= radius; j++) s += k[j + radius] * tmp[y * w + mirror(x + j, w)];
    out[y * w + x] = s;
  }
  return out;
}

function resizeAntialiased(img, w, h, outW, outH) {
  // skimage.transform.resize(img, (outH, outW), anti_aliasing=True), order=1, mode='reflect'
  const sy = h / outH, sx = w / outW;
  const smooth = gaussianMirror(img, w, h, Math.max(0, (sy - 1) / 2)); // sy == sx here
  const mirror = (i, n) => {
    const period = 2 * n - 2;
    i = ((i % period) + period) % period;
    return i < n ? i : period - i;
  };
  const out = new Float64Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const y0 = Math.floor(fy), ty = fy - y0;
    for (let x = 0; x < outW; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const x0 = Math.floor(fx), tx = fx - x0;
      const a = smooth[mirror(y0, h) * w + mirror(x0, w)], b = smooth[mirror(y0, h) * w + mirror(x0 + 1, w)];
      const c = smooth[mirror(y0 + 1, h) * w + mirror(x0, w)], d = smooth[mirror(y0 + 1, h) * w + mirror(x0 + 1, w)];
      out[y * outW + x] = (1 - ty) * ((1 - tx) * a + tx * b) + ty * ((1 - tx) * c + tx * d);
    }
  }
  return out;
}

function hogFeatures(img, w, h) {
  // skimage.feature.hog(img, 9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm='L2-Hys')
  const gr = new Float64Array(w * h), gc = new Float64Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 0; x < w; x++) gr[y * w + x] = img[(y + 1) * w + x] - img[(y - 1) * w + x];
  for (let y = 0; y < h; y++) for (let x = 1; x < w - 1; x++) gc[y * w + x] = img[y * w + x + 1] - img[y * w + x - 1];
  const cell = 16, nR = Math.floor(h / cell), nC = Math.floor(w / cell), orient = 9;
  const hist = new Float64Array(nR * nC * orient);
  for (let y = 0; y < nR * cell; y++) for (let x = 0; x < nC * cell; x++) {
    const i = y * w + x;
    const mag = Math.hypot(gc[i], gr[i]);
    let ang = (Math.atan2(gr[i], gc[i]) * 180) / Math.PI;
    ang = ((ang % 180) + 180) % 180;
    const bin = Math.min(Math.floor(ang / (180 / orient)), orient - 1);
    hist[((Math.floor(y / cell)) * nC + Math.floor(x / cell)) * orient + bin] += mag;
  }
  for (let i = 0; i < hist.length; i++) hist[i] /= cell * cell;
  const eps = 1e-5, out = [];
  for (let r = 0; r <= nR - 2; r++) for (let c = 0; c <= nC - 2; c++) {
    const block = [];
    for (let br = 0; br < 2; br++) for (let bc = 0; bc < 2; bc++) for (let o = 0; o < orient; o++)
      block.push(hist[((r + br) * nC + (c + bc)) * orient + o]);
    let n = Math.sqrt(block.reduce((s, v) => s + v * v, 0) + eps * eps);
    let b = block.map((v) => Math.min(v / n, 0.2));
    n = Math.sqrt(b.reduce((s, v) => s + v * v, 0) + eps * eps);
    out.push(...b.map((v) => v / n));
  }
  return out;
}

/** 594 features from a 100x150 RGB uint8 image, matching src/modeling/features.py. */
export function extractFeatures(rgb, w = 100, h = 150) {
  const n = w * h;
  const hs = new Float64Array(n), ss = new Float64Array(n), vs = new Float64Array(n);
  const rs = new Float64Array(n), gs = new Float64Array(n), bs = new Float64Array(n), gray = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3] / 255, g = rgb[i * 3 + 1] / 255, b = rgb[i * 3 + 2] / 255;
    rs[i] = r; gs[i] = g; bs[i] = b;
    [hs[i], ss[i], vs[i]] = rgb2hsv(r, g, b);
    gray[i] = dot3([r, g, b], GRAY);
  }
  const feats = [];
  for (const [vals, bins] of [[hs, 16], [ss, 8], [vs, 8]]) {
    const hcount = histogram(vals, bins);
    const total = Math.max(hcount.reduce((a, b) => a + b, 0), 1);
    feats.push(...hcount.map((x) => x / total));
  }
  const stats = [rs, gs, bs, hs, ss, vs].map(meanStd);
  feats.push(...stats.map((s) => s[0]), ...stats.map((s) => s[1]));
  const gray8 = gray.map((x) => Math.trunc(x * 255)); // .astype(np.uint8)
  const lbp = lbpUniform(gray8, w, h);
  const lbpTotal = Math.max(lbp.reduce((a, b) => a + b, 0), 1);
  feats.push(...lbp.map((x) => x / lbpTotal));
  feats.push(...hogFeatures(resizeAntialiased(gray, w, h, 64, 96), 64, 96));
  return Float32Array.from(feats);
}

/** Logistic regression probabilities from features and the exported scaler/classifier arrays. */
export function linearPredict(feats, wts) {
  const { scaler_mean: mean, scaler_scale: scale, coef, intercept } = wts;
  const x = Array.from(feats, (f, i) => (f - mean[i]) / scale[i]);
  const logits = coef.map((row, k) => row.reduce((s, w, i) => s + w * x[i], intercept[k]));
  const m = Math.max(...logits);
  const e = logits.map((l) => Math.exp(l - m));
  const t = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / t);
}
