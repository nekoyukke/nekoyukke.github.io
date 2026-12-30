// pico-lang: vocab (81 words, 2-kana spellings) + tiny Transformer inference.
// Model: d48, 3 layers, 4 heads, ffn128, 77,232 params, greedy decoding.
const PICO_KANA = ["あ", "い", "か", "く", "し", "た", "て", "な", "ん"];
const PICO_SYMBOLS = ["。", "、", "？", "！", "ー"];
const PICO_CHARS = ["あ", "い", "か", "く", "し", "た", "て", "な", "ん", "。", "、", "？", "！", "ー", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "x", "i", "y", "v", "l", "o", "p", "+", "-", "*", "/", "%"];
const PICO_MEANINGS = ["わたし", "あなた", "かれ", "これ", "それ", "ここ", "ある", "ない", "する", "なる", "いく", "くる", "みる", "きく", "いう", "たべる", "のむ", "ねる", "おおきい", "ちいさい", "あたらしい", "ふるい", "よい", "わるい", "たかい", "やすい", "はやい", "おそい", "あつい", "つめたい", "ひと", "もの", "とき", "ところ", "こと", "かね", "みず", "たべもの", "いえ", "みち", "もし", "そして", "でも", "だから", "なぜ", "なに", "だれ", "いつ", "かず", "くりかえす", "かえす", "かく", "よむ", "おわり", "まえ", "おなじ", "がめん", "てん", "せん", "しかく", "まる", "もじ", "え", "キー", "マウス", "おす", "はなす", "フレーム", "まつ", "いち", "はやさ", "むき", "あたる", "ちかい", "とおい", "らんすう", "おと", "リスト", "かんすう", "ちがう", "やめる"];

const PICO_SLOTS = [];
for (const a of PICO_KANA) if (a !== "ん") for (const b of PICO_KANA) PICO_SLOTS.push(a + b);
for (const b of PICO_KANA) PICO_SLOTS.push("ん" + b);
const PICO_VOCAB = {};
PICO_MEANINGS.forEach((m, i) => { PICO_VOCAB[m] = PICO_SLOTS[i]; });
const PICO_REV = {};
for (const m in PICO_VOCAB) PICO_REV[PICO_VOCAB[m]] = m;
const PICO_C2I = {};
PICO_CHARS.forEach((c, i) => { PICO_C2I[c] = i; });

// --- encode meaning text -> pico spelling (mirrors pico_lang.encode) ---
function picoEncode(text) {
  const words = text.replace(/。/g, " 。 ").replace(/？/g, " ？ ")
                    .replace(/、/g, " 、 ").split(/\s+/).filter(Boolean);
  const isAscii = s => /^[\x00-\x7f]*$/.test(s);
  let out = "";
  words.forEach((w, i) => {
    if (i && isAscii(words[i - 1]) && isAscii(w) &&
        /[0-9a-zA-Z]$/.test(words[i - 1]) &&
        (/^[0-9a-zA-Z]/.test(w) || (w[0] === "-" && w.length > 1))) out += "、";
    out += (w in PICO_VOCAB) ? PICO_VOCAB[w] : w;
  });
  return out;
}

// --- decode pico spelling -> meaning text (mirrors pico_lang.decode) ---
function picoDecode(pico) {
  const res = [];
  let i = 0;
  while (i < pico.length) {
    const c = pico[i];
    if (PICO_SYMBOLS.includes(c)) { res.push(c); i++; continue; }
    if ("+-*/%".includes(c)) {
      if (c === "-" && i + 1 < pico.length && /[0-9]/.test(pico[i + 1]) &&
          (!res.length || PICO_SYMBOLS.includes(res[res.length - 1]) ||
           PICO_MEANINGS.includes(res[res.length - 1]) ||
           "+-*/%".includes(res[res.length - 1]))) {
        let j = i + 1;
        while (j < pico.length && /[0-9]/.test(pico[j])) j++;
        res.push(pico.slice(i, j)); i = j; continue;
      }
      res.push(c); i++; continue;
    }
    const two = pico.slice(i, i + 2);
    if (two in PICO_REV) { res.push(PICO_REV[two]); i += 2; continue; }
    let j = i;
    while (j < pico.length && /[0-9a-zA-Z_]/.test(pico[j])) j++;
    if (j > i) { res.push(pico.slice(i, j)); i = j; continue; }
    res.push(c); i++;
  }
  return res.join(" ");
}

// --- weights ---
let _weights = null;
function picoWeights() {
  if (_weights) return _weights;
  const bin = atob(PICO_WEIGHTS_B64);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const all = new Float32Array(buf);
  _weights = {};
  for (const name in PICO_TENSORS) {
    const t = PICO_TENSORS[name];
    _weights[name] = { shape: t.shape, data: all.subarray(t.offset, t.offset + t.length) };
  }
  return _weights;
}

// --- tiny Transformer forward (last position logits only) ---
const D = 48, HEADS = 4, HD = 12, LAYERS = 3, MAXLEN = 192;

function erf(x) { // Abramowitz-Stegun 7.1.26
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));

function linear(x, W, b, outDim) { // x: Float32Array(in), W: [out,in] row-major
  const y = new Float32Array(outDim);
  const inDim = x.length, w = W.data, bias = b ? b.data : null;
  for (let o = 0; o < outDim; o++) {
    let s = bias ? bias[o] : 0;
    const base = o * inDim;
    for (let i = 0; i < inDim; i++) s += w[base + i] * x[i];
    y[o] = s;
  }
  return y;
}

function layerNorm(x, W, b) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let varr = 0;
  for (let i = 0; i < n; i++) { const d = x[i] - mean; varr += d * d; }
  varr /= n;
  const inv = 1 / Math.sqrt(varr + 1e-5);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * W.data[i] + b.data[i];
  return y;
}

// ids: array of token ids. Returns logits (36) for the next token.
function picoForward(ids) {
  const W = picoWeights();
  const T = ids.length;
  // h[t] = tok_emb + pos_emb
  let h = [];
  for (let t = 0; t < T; t++) {
    const row = new Float32Array(D);
    const te = W["tok_emb.weight"].data, pe = W["pos_emb.weight"].data;
    for (let i = 0; i < D; i++) row[i] = te[ids[t] * D + i] + pe[t * D + i];
    h.push(row);
  }
  for (let L = 0; L < LAYERS; L++) {
    const p = "blocks." + L + ".";
    // attention
    const qkv = h.map(row => linear(layerNorm(row, W[p + "ln1.weight"], W[p + "ln1.bias"]),
                                    W[p + "qkv.weight"], W[p + "qkv.bias"], 3 * D));
    const attOut = [];
    for (let t = 0; t < T; t++) {
      const concat = new Float32Array(D);
      for (let head = 0; head < HEADS; head++) {
        const off = head * HD;
        const scores = new Float32Array(t + 1);
        let mx = -Infinity;
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let i = 0; i < HD; i++) dot += qkv[t][off + i] * qkv[s][D + off + i];
          scores[s] = dot / Math.sqrt(HD);
          if (scores[s] > mx) mx = scores[s];
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) { scores[s] = Math.exp(scores[s] - mx); sum += scores[s]; }
        for (let i = 0; i < HD; i++) {
          let acc = 0;
          for (let s = 0; s <= t; s++) acc += (scores[s] / sum) * qkv[s][2 * D + off + i];
          concat[off + i] = acc;
        }
      }
      attOut.push(linear(concat, W[p + "attn_out.weight"], W[p + "attn_out.bias"], D));
    }
    h = h.map((row, t) => {
      const y = new Float32Array(D);
      for (let i = 0; i < D; i++) y[i] = row[i] + attOut[t][i];
      return y;
    });
    // mlp
    h = h.map(row => {
      const n = layerNorm(row, W[p + "ln2.weight"], W[p + "ln2.bias"]);
      const mid = linear(n, W[p + "mlp.0.weight"], W[p + "mlp.0.bias"], 128);
      for (let i = 0; i < mid.length; i++) mid[i] = gelu(mid[i]);
      const out = linear(mid, W[p + "mlp.2.weight"], W[p + "mlp.2.bias"], D);
      const y = new Float32Array(D);
      for (let i = 0; i < D; i++) y[i] = row[i] + out[i];
      return y;
    });
  }
  const last = layerNorm(h[T - 1], W["ln_f.weight"], W["ln_f.bias"]);
  const te = W["tok_emb.weight"].data;
  const logits = new Float32Array(PICO_CHARS.length);
  for (let v = 0; v < PICO_CHARS.length; v++) {
    let s = 0;
    for (let i = 0; i < D; i++) s += te[v * D + i] * last[i];
    logits[v] = s;
  }
  return logits;
}

// Greedy generation. promptPico: pico spelling. Returns generated pico (no ！).
function picoGenerate(promptPico, maxNew) {
  maxNew = maxNew || 240;
  const ids = [];
  for (const c of promptPico) if (c in PICO_C2I) ids.push(PICO_C2I[c]);
  const endId = PICO_C2I["！"];
  let out = "";
  for (let n = 0; n < maxNew && ids.length < MAXLEN; n++) {
    const logits = picoForward(ids);
    let best = 0;
    for (let v = 1; v < logits.length; v++) if (logits[v] > logits[best]) best = v;
    if (best === endId) break;
    out += PICO_CHARS[best];
    ids.push(best);
  }
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { picoEncode, picoDecode, picoGenerate, PICO_MEANINGS, PICO_VOCAB };
}
