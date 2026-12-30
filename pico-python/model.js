// pico-python: English pico instruction -> Python, tiny Transformer.
// Model: d48, 3 layers, 4 heads, ffn128, tied head, vocab 196,
// 84,528 params, greedy decoding. Pico words, Python additions and Python
// keywords are single tokens; digits/punctuation/identifiers are chars.
// Also contains a small, step-limited interpreter for the Python subset the
// model emits, used only for the demo execution tests.

const PICO100 = ("I you he she this that here there " +
  "be not do become go come see hear say eat drink sleep " +
  "big small new old good bad high low fast slow hot cold " +
  "person thing time place matter money water food house road " +
  "if and but because why what who when " +
  "number repeat return write read end before same " +
  "screen point line square circle letter picture " +
  "key mouse press release frame wait position speed direction " +
  "hit near far random sound list function different stop " +
  "total product reverse sort choose count first rest length string add " +
  "multiply append biggest smallest contain index").split(" ");
const PICO_PY_ADD = "all positive order upper lower len min max clamp".split(" ");
const PICO_PY_KEYWORDS = ["False","None","True","and","as","assert","async",
  "await","break","class","continue","def","del","elif","else","except",
  "finally","for","from","global","if","import","in","is","lambda",
  "nonlocal","not","or","pass","raise","return","try","while","with","yield"];
const PICO_PY_WORDS = [...new Set([...PICO100, ...PICO_PY_ADD,
  ...PICO_PY_KEYWORDS])].sort((a, b) => b.length - a.length);
const PICO_PY_T2I = {};
PICO_PY_TOKENS.forEach((t, i) => { PICO_PY_T2I[t] = i + 4; });
const PICO_PY_PAD = 0, PICO_PY_BOS = 1, PICO_PY_SEP = 2, PICO_PY_EOS = 3;
const PICO_PY_MAXLEN = 184;

// Same tokenization as experiment.py: known words are one token when not
// glued to other word characters; everything else is one character.
function picoPyTokenize(text) {
  const toks = [], unknown = [];
  const isWord = c => c !== undefined && /[A-Za-z0-9_]/.test(c);
  let i = 0;
  while (i < text.length) {
    let hit = null;
    if (!isWord(text[i - 1])) {
      for (const w of PICO_PY_WORDS) {
        if (text.startsWith(w, i) && !isWord(text[i + w.length])) {
          hit = w; break;
        }
      }
    }
    if (hit) { toks.push(hit); i += hit.length; continue; }
    const c = text[i];
    if (PICO_PY_T2I[c] === undefined) unknown.push(c);
    toks.push(c); i++;
  }
  return { toks, unknown };
}

let _picoPyWeights = null;
function picoPyWeights() {
  if (_picoPyWeights) return _picoPyWeights;
  const bin = atob(PICO_PY_WEIGHTS_B64);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const all = new Float32Array(buf);
  _picoPyWeights = {};
  for (const name in PICO_PY_TENSORS) {
    const t = PICO_PY_TENSORS[name];
    _picoPyWeights[name] = {
      shape: t.shape,
      data: all.subarray(t.offset, t.offset + t.length),
    };
  }
  return _picoPyWeights;
}

const PICO_PY_D = 48, PICO_PY_HEADS = 4, PICO_PY_HD = 12, PICO_PY_LAYERS = 3;

function picoPyErf(x) {
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const picoPyGelu = x => 0.5 * x * (1 + picoPyErf(x / Math.SQRT2));

function picoPyLinear(x, W, b, outDim) {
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

function picoPyLayerNorm(x, W, b) {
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

function picoPyNewCache() {
  return Array.from({ length: PICO_PY_LAYERS }, () => ({ k: [], v: [] }));
}

function picoPyForwardStep(tokenId, pos, cache) {
  const W = picoPyWeights();
  const D = PICO_PY_D;
  const te = W["emb.weight"].data, pe = W["pos.weight"].data;
  let h = new Float32Array(D);
  for (let i = 0; i < D; i++) h[i] = te[tokenId * D + i] + pe[pos * D + i];
  for (let L = 0; L < PICO_PY_LAYERS; L++) {
    const p = "blocks." + L + ".";
    const qkv = picoPyLinear(
      picoPyLayerNorm(h, W[p + "ln1.weight"], W[p + "ln1.bias"]),
      W[p + "qkv.weight"], W[p + "qkv.bias"], 3 * D);
    cache[L].k.push(qkv.subarray(D, 2 * D));
    cache[L].v.push(qkv.subarray(2 * D, 3 * D));
    const T = cache[L].k.length;
    const concat = new Float32Array(D);
    for (let head = 0; head < PICO_PY_HEADS; head++) {
      const off = head * PICO_PY_HD;
      const scores = new Float32Array(T);
      let mx = -Infinity;
      for (let s = 0; s < T; s++) {
        let dot = 0;
        for (let i = 0; i < PICO_PY_HD; i++)
          dot += qkv[off + i] * cache[L].k[s][off + i];
        scores[s] = dot / Math.sqrt(PICO_PY_HD);
        if (scores[s] > mx) mx = scores[s];
      }
      let sum = 0;
      for (let s = 0; s < T; s++) {
        scores[s] = Math.exp(scores[s] - mx); sum += scores[s];
      }
      for (let i = 0; i < PICO_PY_HD; i++) {
        let acc = 0;
        for (let s = 0; s < T; s++)
          acc += (scores[s] / sum) * cache[L].v[s][off + i];
        concat[off + i] = acc;
      }
    }
    const attOut = picoPyLinear(concat, W[p + "proj.weight"],
                                W[p + "proj.bias"], D);
    for (let i = 0; i < D; i++) h[i] += attOut[i];
    const n = picoPyLayerNorm(h, W[p + "ln2.weight"], W[p + "ln2.bias"]);
    const mid = picoPyLinear(n, W[p + "mlp.0.weight"], W[p + "mlp.0.bias"], 128);
    for (let i = 0; i < mid.length; i++) mid[i] = picoPyGelu(mid[i]);
    const mlpOut = picoPyLinear(mid, W[p + "mlp.2.weight"],
                                W[p + "mlp.2.bias"], D);
    for (let i = 0; i < D; i++) h[i] += mlpOut[i];
  }
  const last = picoPyLayerNorm(h, W["ln.weight"], W["ln.bias"]);
  const vocab = PICO_PY_TOKENS.length + 4;
  const logits = new Float32Array(vocab);
  for (let v = 0; v < vocab; v++) {
    let s = 0;
    for (let i = 0; i < D; i++) s += te[v * D + i] * last[i];
    logits[v] = s;
  }
  return logits;
}

function picoPyGenerate(instruction, maxNew) {
  maxNew = maxNew || 220;
  const parsed = picoPyTokenize(instruction.trim());
  if (parsed.unknown.length)
    throw new Error("unknown character: " +
      [...new Set(parsed.unknown)].join(" "));
  const ids = [PICO_PY_BOS,
    ...parsed.toks.map(t => PICO_PY_T2I[t]), PICO_PY_SEP];
  if (ids.length >= PICO_PY_MAXLEN) throw new Error("instruction too long");
  const cache = picoPyNewCache();
  let logits = null;
  ids.forEach((id, pos) => { logits = picoPyForwardStep(id, pos, cache); });
  const out = [];
  for (let n = 0; n < maxNew && ids.length < PICO_PY_MAXLEN; n++) {
    let best = 0;
    for (let v = 1; v < logits.length; v++)
      if (logits[v] > logits[best]) best = v;
    if (best === PICO_PY_EOS) break;
    if (best >= 4) out.push(PICO_PY_TOKENS[best - 4]);
    logits = picoPyForwardStep(best, ids.length, cache);
    ids.push(best);
  }
  return out.join("");
}

// ---------- small Python-subset interpreter for demo tests ----------
class PicoPyReturn { constructor(value) { this.value = value; } }

function picoPyLexExpr(src) {
  const toks = [];
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (/\s/.test(c)) { i++; continue; }
    if (c === "#") break;
    const rest = src.slice(i);
    let m = rest.match(/^(?:\d+\.\d+|\d+|\.\d+)/);
    if (m) { toks.push({ t: "num", v: Number(m[0]) }); i += m[0].length; continue; }
    m = rest.match(/^'([^'\\]*)'|^"([^"\\]*)"/);
    if (m) {
      toks.push({ t: "str", v: m[1] !== undefined ? m[1] : m[2] });
      i += m[0].length; continue;
    }
    m = rest.match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (m) { toks.push({ t: "name", v: m[0] }); i += m[0].length; continue; }
    m = rest.match(/^(?:\*\*|\/\/|==|!=|<=|>=|\+=|-=|\*=)/);
    if (m) { toks.push({ t: "op", v: m[0] }); i += m[0].length; continue; }
    if ("+-*/%<>=()[],:.".includes(c)) {
      toks.push({ t: "op", v: c }); i++; continue;
    }
    throw new SyntaxError("bad character " + c);
  }
  return toks;
}

class PicoPyExprParser {
  constructor(src) { this.toks = picoPyLexExpr(src); this.i = 0; }
  peek() { return this.toks[this.i] || null; }
  next(v) {
    const t = this.peek();
    if (v !== undefined && (!t || t.v !== v))
      throw new SyntaxError("expected " + v + " got " + (t && t.v));
    this.i++; return t;
  }
  accept(v) {
    const t = this.peek();
    if (t && t.v === v) { this.i++; return true; }
    return false;
  }
  parse() {
    const e = this.parseOr();
    if (this.i !== this.toks.length) throw new SyntaxError("trailing tokens");
    return e;
  }
  parseMaybeTuple() {
    const first = this.parseOr();
    if (!this.accept(",")) {
      if (this.i !== this.toks.length)
        throw new SyntaxError("trailing tokens");
      return first;
    }
    const items = [first];
    while (this.i < this.toks.length) {
      items.push(this.parseOr());
      if (!this.accept(",")) break;
    }
    if (this.i !== this.toks.length) throw new SyntaxError("trailing tokens");
    return ["tuple", items];
  }
  parseOr() {
    let e = this.parseAnd();
    while (this.accept("or")) e = ["or", e, this.parseAnd()];
    return e;
  }
  parseAnd() {
    let e = this.parseNot();
    while (this.accept("and")) e = ["and", e, this.parseNot()];
    return e;
  }
  parseNot() {
    if (this.accept("not")) return ["not", this.parseNot()];
    return this.parseCmp();
  }
  parseCmp() {
    let e = this.parseAdd();
    for (;;) {
      const t = this.peek();
      if (t && ["==","!=","<",">","<=",">=","in"].includes(t.v)) {
        this.next(); e = ["cmp", t.v, e, this.parseAdd()];
      } else return e;
    }
  }
  parseAdd() {
    let e = this.parseMul();
    for (;;) {
      if (this.accept("+")) e = ["bin", "+", e, this.parseMul()];
      else if (this.accept("-")) e = ["bin", "-", e, this.parseMul()];
      else return e;
    }
  }
  parseMul() {
    let e = this.parseUnary();
    for (;;) {
      const t = this.peek();
      if (t && ["*","/","//","%"].includes(t.v)) {
        this.next(); e = ["bin", t.v, e, this.parseUnary()];
      } else return e;
    }
  }
  parseUnary() {
    if (this.accept("-")) return ["neg", this.parseUnary()];
    if (this.accept("+")) return this.parseUnary();
    return this.parsePower();
  }
  parsePower() {
    const e = this.parsePostfix();
    if (this.accept("**")) return ["bin", "**", e, this.parseUnary()];
    return e;
  }
  parsePostfix() {
    let e = this.parseAtom();
    for (;;) {
      if (this.accept(".")) {
        const name = this.next().v;
        e = ["attr", e, name];
      } else if (this.peek() && this.peek().v === "(") {
        this.next();
        const args = [];
        if (!(this.peek() && this.peek().v === ")")) {
          args.push(this.parseOr());
          while (this.accept(",")) args.push(this.parseOr());
        }
        this.next(")");
        e = ["call", e, args];
      } else if (this.peek() && this.peek().v === "[") {
        this.next();
        let lo = null, hi = null, isSlice = false;
        if (!(this.peek() && this.peek().v === ":")) lo = this.parseOr();
        if (this.accept(":")) {
          isSlice = true;
          if (!(this.peek() && this.peek().v === "]")) hi = this.parseOr();
        }
        this.next("]");
        e = isSlice ? ["slice", e, lo, hi] : ["index", e, lo];
      } else return e;
    }
  }
  parseAtom() {
    const t = this.next();
    if (!t) throw new SyntaxError("unexpected end");
    if (t.t === "num" || t.t === "str") return ["lit", t.v];
    if (t.t === "name") {
      if (t.v === "True") return ["lit", true];
      if (t.v === "False") return ["lit", false];
      if (t.v === "None") return ["lit", null];
      return ["name", t.v];
    }
    if (t.v === "(") {
      if (this.accept(")")) return ["tuple", []];
      const first = this.parseOr();
      if (this.accept(",")) {
        const items = [first];
        while (!(this.peek() && this.peek().v === ")")) {
          items.push(this.parseOr());
          if (!this.accept(",")) break;
        }
        this.next(")");
        return ["tuple", items];
      }
      this.next(")");
      return first;
    }
    if (t.v === "[") {
      if (this.accept("]")) return ["list", []];
      const first = this.parseOr();
      if (this.accept("for")) {
        const varName = this.next().v;
        this.next("in");
        const iter = this.parseOr();
        let cond = null;
        if (this.accept("if")) cond = this.parseOr();
        this.next("]");
        return ["listcomp", first, varName, iter, cond];
      }
      const items = [first];
      while (this.accept(",")) {
        if (this.peek() && this.peek().v === "]") break;
        items.push(this.parseOr());
      }
      this.next("]");
      return ["list", items];
    }
    throw new SyntaxError("bad atom " + t.v);
  }
}

function picoPyTruthy(x) {
  if (Array.isArray(x) || typeof x === "string") return x.length > 0;
  return !!x;
}

function picoPyEqual(a, b) {
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length &&
      a.every((x, i) => picoPyEqual(x, b[i]));
  }
  if (typeof a === "boolean") a = a ? 1 : 0;
  if (typeof b === "boolean") b = b ? 1 : 0;
  return a === b;
}

function picoPyIndex(seq, idx) {
  if (!Array.isArray(seq) && typeof seq !== "string")
    throw new TypeError("not subscriptable");
  const i = idx < 0 ? seq.length + idx : idx;
  if (!Number.isInteger(i) || i < 0 || i >= seq.length)
    throw new RangeError("index out of range: " + idx);
  return seq[i];
}

function picoPySlice(seq, lo, hi) {
  if (!Array.isArray(seq) && typeof seq !== "string")
    throw new TypeError("not subscriptable");
  const n = seq.length;
  const norm = (v, dflt) => {
    if (v === null || v === undefined) return dflt;
    return Math.max(0, Math.min(n, v < 0 ? n + v : v));
  };
  const a = norm(lo, 0), b = norm(hi, n);
  return seq.slice(a, Math.max(a, b));
}

function picoPyEval(e, env, state) {
  if (++state.steps > state.limit) throw new Error("step limit");
  const k = e[0];
  if (k === "lit") return e[1];
  if (k === "name") {
    if (e[1] in env) return env[e[1]];
    if (PICO_PY_BUILTINS[e[1]]) return PICO_PY_BUILTINS[e[1]];
    throw new ReferenceError("unknown name " + e[1]);
  }
  if (k === "list" || k === "tuple")
    return e[1].map(x => picoPyEval(x, env, state));
  if (k === "listcomp") {
    const seq = picoPyEval(e[3], env, state);
    if (!Array.isArray(seq) && typeof seq !== "string")
      throw new TypeError("not iterable");
    const out = [];
    for (const item of seq) {
      if (++state.steps > state.limit) throw new Error("step limit");
      const child = Object.assign({}, env, { [e[2]]: item });
      if (e[4] && !picoPyTruthy(picoPyEval(e[4], child, state))) continue;
      out.push(picoPyEval(e[1], child, state));
    }
    return out;
  }
  if (k === "neg") return -picoPyEval(e[1], env, state);
  if (k === "not") return !picoPyTruthy(picoPyEval(e[1], env, state));
  if (k === "and") {
    const a = picoPyEval(e[1], env, state);
    return picoPyTruthy(a) ? picoPyEval(e[2], env, state) : a;
  }
  if (k === "or") {
    const a = picoPyEval(e[1], env, state);
    return picoPyTruthy(a) ? a : picoPyEval(e[2], env, state);
  }
  if (k === "index")
    return picoPyIndex(picoPyEval(e[1], env, state),
                       picoPyEval(e[2], env, state));
  if (k === "slice")
    return picoPySlice(picoPyEval(e[1], env, state),
      e[2] ? picoPyEval(e[2], env, state) : null,
      e[3] ? picoPyEval(e[3], env, state) : null);
  if (k === "attr") {
    const obj = picoPyEval(e[1], env, state);
    const name = e[2];
    if (typeof obj === "string" && name === "upper") return () => obj.toUpperCase();
    if (typeof obj === "string" && name === "lower") return () => obj.toLowerCase();
    if (Array.isArray(obj) && name === "append")
      return v => { obj.push(v); return null; };
    throw new Error("no attribute " + name);
  }
  if (k === "call") {
    const fn = picoPyEval(e[1], env, state);
    const args = e[2].map(x => picoPyEval(x, env, state));
    if (typeof fn !== "function") throw new TypeError("not callable");
    return fn(...args);
  }
  if (k === "cmp") {
    const a = picoPyEval(e[2], env, state);
    const b = picoPyEval(e[3], env, state);
    switch (e[1]) {
      case "==": return picoPyEqual(a, b);
      case "!=": return !picoPyEqual(a, b);
      case "<": return a < b;
      case ">": return a > b;
      case "<=": return a <= b;
      case ">=": return a >= b;
      case "in":
        if (Array.isArray(b)) return b.some(x => picoPyEqual(x, a));
        if (typeof b === "string") return b.includes(a);
        throw new TypeError("bad in operand");
    }
  }
  if (k === "bin") {
    const a = picoPyEval(e[2], env, state);
    const b = picoPyEval(e[3], env, state);
    switch (e[1]) {
      case "+":
        if (Array.isArray(a) && Array.isArray(b)) return a.concat(b);
        return a + b;
      case "-": return a - b;
      case "*":
        if (Array.isArray(a) && Number.isInteger(b))
          return Array.from({ length: Math.max(0, b) }, () => a).flat();
        if (typeof a === "string" && Number.isInteger(b))
          return a.repeat(Math.max(0, b));
        return a * b;
      case "/": return a / b;
      case "//": return Math.floor(a / b);
      case "%": return ((a % b) + b) % b;
      case "**": return Math.pow(a, b);
    }
  }
  throw new Error("bad expression " + k);
}

const PICO_PY_BUILTINS = {
  len: x => x.length,
  min: (...a) => Math.min(...(a.length === 1 && Array.isArray(a[0]) ? a[0] : a)),
  max: (...a) => Math.max(...(a.length === 1 && Array.isArray(a[0]) ? a[0] : a)),
  list: x => Array.from(x),
  range: (a, b) => {
    const lo = b === undefined ? 0 : a, hi = b === undefined ? a : b;
    if (hi - lo > 10000) throw new RangeError("range too large");
    return Array.from({ length: Math.max(0, hi - lo) }, (_, i) => lo + i);
  },
  sum: x => x.reduce((s, v) => s + v, 0),
  sorted: x => [...x].sort((a, b) => a - b),
  abs: Math.abs,
  int: x => Math.trunc(Number(x)),
  str: x => String(x),
};

function picoPyParseProgram(src) {
  const lines = [];
  for (const raw of src.split("\n")) {
    if (!raw.trim() || raw.trim().startsWith("#")) continue;
    const indent = raw.match(/^ */)[0].length;
    lines.push({ indent, text: raw.trim() });
  }
  if (!lines.length) throw new SyntaxError("empty program");
  const def = lines[0].text.match(/^def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*:$/);
  if (!def) throw new SyntaxError("expected def");
  const params = def[2].split(",").map(s => s.trim()).filter(Boolean);
  let pos = 1;
  function parseBlock(minIndent) {
    const stmts = [];
    if (pos >= lines.length || lines[pos].indent < minIndent) return stmts;
    const blockIndent = lines[pos].indent;
    while (pos < lines.length && lines[pos].indent >= minIndent) {
      const line = lines[pos];
      if (line.indent !== blockIndent)
        throw new SyntaxError("unexpected indent: " + line.text);
      pos++;
      let m;
      if ((m = line.text.match(/^return(?:\s+(.*))?$/))) {
        stmts.push(["return", m[1] ? new PicoPyExprParser(m[1]).parseMaybeTuple() : null]);
      } else if ((m = line.text.match(/^for\s+([A-Za-z_]\w*)\s+in\s+(.+):$/))) {
        stmts.push(["for", m[1],
          new PicoPyExprParser(m[2]).parse(), parseBlock(blockIndent + 1)]);
      } else if ((m = line.text.match(/^if\s+(.+):$/))) {
        const then = parseBlock(blockIndent + 1);
        let els = [];
        if (pos < lines.length && lines[pos].indent === blockIndent &&
            lines[pos].text === "else:") {
          pos++;
          els = parseBlock(blockIndent + 1);
        }
        stmts.push(["if", new PicoPyExprParser(m[1]).parse(), then, els]);
      } else if ((m = line.text.match(/^while\s+(.+):$/))) {
        stmts.push(["while",
          new PicoPyExprParser(m[1]).parse(), parseBlock(blockIndent + 1)]);
      } else if ((m = line.text.match(/^([A-Za-z_]\w*)\s*(\+=|-=|\*=)\s*(.+)$/))) {
        stmts.push(["augassign", m[1], m[2][0],
          new PicoPyExprParser(m[3]).parse()]);
      } else {
        // assignment: top-level single = (not ==, <=, >=, !=)
        const assign = picoPyFindAssign(line.text);
        if (assign >= 0) {
          const lhs = line.text.slice(0, assign).trim();
          const rhs = line.text.slice(assign + 1).trim();
          stmts.push(["assign", lhs, new PicoPyExprParser(rhs).parseMaybeTuple()]);
        } else {
          stmts.push(["expr", new PicoPyExprParser(line.text).parse()]);
        }
      }
    }
    return stmts;
  }
  const bodyIndent = lines.length > 1 ? lines[1].indent : 4;
  const body = parseBlock(bodyIndent);
  if (pos !== lines.length) throw new SyntaxError("trailing lines");
  return { name: def[1], params, body };
}

function picoPyFindAssign(text) {
  let depth = 0, quote = null;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quote) { if (c === quote) quote = null; continue; }
    if (c === "'" || c === '"') quote = c;
    else if ("([{".includes(c)) depth++;
    else if (")]}".includes(c)) depth--;
    else if (c === "=" && depth === 0 &&
             text[i - 1] !== "=" && text[i - 1] !== "<" &&
             text[i - 1] !== ">" && text[i - 1] !== "!" &&
             text[i + 1] !== "=") return i;
  }
  return -1;
}

function picoPyAssign(lhs, value, env, state) {
  const targets = lhs.split(",").map(s => s.trim()).filter(Boolean);
  if (targets.length > 1) {
    if (!Array.isArray(value) || value.length !== targets.length)
      throw new TypeError("cannot unpack");
    targets.forEach((t, i) => picoPyAssign(t, value[i], env, state));
    return;
  }
  const m = lhs.match(/^([A-Za-z_]\w*)\s*\[(.+)\]$/);
  if (m) {
    const seq = env[m[1]];
    const idx = picoPyEval(new PicoPyExprParser(m[2]).parse(), env, state);
    const i = idx < 0 ? seq.length + idx : idx;
    if (!Array.isArray(seq) || i < 0 || i >= seq.length)
      throw new RangeError("assignment index out of range");
    seq[i] = value;
    return;
  }
  if (!/^[A-Za-z_]\w*$/.test(lhs)) throw new SyntaxError("bad target " + lhs);
  env[lhs] = value;
}

function picoPyExec(stmts, env, state) {
  for (const s of stmts) {
    if (++state.steps > state.limit) throw new Error("step limit");
    if (s[0] === "return")
      throw new PicoPyReturn(s[1] ? picoPyEval(s[1], env, state) : null);
    else if (s[0] === "assign")
      picoPyAssign(s[1], picoPyEval(s[2], env, state), env, state);
    else if (s[0] === "augassign") {
      const cur = env[s[1]];
      const v = picoPyEval(s[3], env, state);
      env[s[1]] = s[2] === "+" ? (Array.isArray(cur) ? cur.concat(v) : cur + v)
        : s[2] === "-" ? cur - v : cur * v;
    } else if (s[0] === "expr") picoPyEval(s[1], env, state);
    else if (s[0] === "for") {
      const seq = picoPyEval(s[2], env, state);
      if (!Array.isArray(seq) && typeof seq !== "string")
        throw new TypeError("not iterable");
      for (const item of Array.from(seq)) {
        if (++state.steps > state.limit) throw new Error("step limit");
        env[s[1]] = item;
        picoPyExec(s[3], env, state);
      }
    } else if (s[0] === "while") {
      while (picoPyTruthy(picoPyEval(s[1], env, state))) {
        if (++state.steps > state.limit) throw new Error("step limit");
        picoPyExec(s[2], env, state);
      }
    } else if (s[0] === "if") {
      picoPyExec(picoPyTruthy(picoPyEval(s[1], env, state)) ? s[2] : s[3],
                 env, state);
    }
  }
}

function picoPyRun(src, arg) {
  const prog = picoPyParseProgram(src);
  const env = {};
  prog.params.forEach((p, i) => { env[p] = i === 0 ? arg : null; });
  const state = { steps: 0, limit: 200000 };
  try {
    picoPyExec(prog.body, env, state);
  } catch (err) {
    if (err instanceof PicoPyReturn) return err.value;
    throw err;
  }
  return null;
}

// Recognize the trained instruction templates so demo tests can compare
// against the intended result. Unrecognized instructions get output-only runs.
function picoPyRecognize(instruction) {
  const s = instruction.trim().replace(/\s+/g, " ").replace(/\?$/, "");
  const num = "(-?\\d+)";
  const rules = [
    [/^(?:function list total return|list total function write)$/,
      a => a.reduce((x, y) => x + y, 0)],
    [/^(?:function list product return|list product function write)$/,
      a => a.reduce((x, y) => x * y, 1)],
    [/^(?:function list biggest number return|list big number function write)$/,
      a => Math.max(...a), "nonempty"],
    [/^(?:function list smallest number return|list small number function write)$/,
      a => Math.min(...a), "nonempty"],
    [/^(?:function list reverse return|list reverse function write)$/,
      a => [...a].reverse()],
    [/^(?:function list small order sort return|list sort function write)$/,
      a => [...a].sort((x, y) => x - y)],
    [/^function list big order sort return$/,
      a => [...a].sort((x, y) => y - x)],
    [/^function list length return$/, a => a.length],
    [/^function list first return$/, a => a[0], "nonempty"],
    [/^function list end return$/, a => a[a.length - 1], "nonempty"],
    [/^function list all positive return$/, a => a.every(x => x > 0)],
    [/^function list order sort be return$/,
      a => a.every((x, i) => i === 0 || a[i - 1] <= x)],
    [/^function string reverse return$/,
      a => [...a].reverse().join(""), "string"],
    [/^function string upper return$/, a => a.toUpperCase(), "string"],
    [/^function string lower return$/, a => a.toLowerCase(), "string"],
    [/^function string length return$/, a => a.length, "string"],
  ];
  for (const [re, fn, kind] of rules)
    if (re.test(s)) return { expected: fn, kind: kind || "list" };
  let m;
  const withK = [
    [new RegExp("^function list " + num + " big choose return$"),
      k => a => a.filter(x => x > k)],
    [new RegExp("^function list " + num + " small choose return$"),
      k => a => a.filter(x => x < k)],
    [new RegExp("^function list " + num + " same choose return$"),
      k => a => a.filter(x => x === k)],
    [new RegExp("^function list number " + num + " add return$"),
      k => a => a.map(x => x + k)],
    [new RegExp("^function list number " + num + " multiply return$"),
      k => a => a.map(x => x * k)],
    [new RegExp("^function list " + num + " big count return$"),
      k => a => a.filter(x => x > k).length],
    [new RegExp("^function list " + num + " small count return$"),
      k => a => a.filter(x => x < k).length],
    [new RegExp("^function list " + num + " same count return$"),
      k => a => a.filter(x => x === k).length],
    [new RegExp("^function list " + num + " contain return$"),
      k => a => a.includes(k)],
    [new RegExp("^function list " + num + " index return$"),
      k => a => a.indexOf(k)],
    [new RegExp("^function list " + num + " append return$"),
      k => a => [...a, k]],
    [new RegExp("^function list total " + num + " big return$"),
      k => a => a.reduce((x, y) => x + y, 0) > k],
    [new RegExp("^function list first " + num + " return$"),
      k => a => a.slice(0, k)],
    [new RegExp("^function list first " + num + " rest return$"),
      k => a => a.slice(k)],
  ];
  for (const [re, make] of withK)
    if ((m = s.match(re)))
      return { expected: make(parseInt(m[1], 10)), kind: "list" };
  if ((m = s.match(new RegExp(
      "^function list number " + num + " multiply " + num + " add return$")))) {
    const a0 = parseInt(m[1], 10), b0 = parseInt(m[2], 10);
    return { expected: a => a.map(x => x * a0 + b0), kind: "list" };
  }
  if ((m = s.match(new RegExp("^function list number " + num +
      " small " + num + " " + num + " big " + num + " clamp return$")))) {
    const lo = parseInt(m[1], 10), hi = parseInt(m[3], 10);
    return {
      expected: a => a.map(x => Math.min(Math.max(x, lo), hi)),
      kind: "list",
    };
  }
  return null;
}

function picoPyTestGenerated(instruction, code, nTests) {
  nTests = nTests || 12;
  const rec = picoPyRecognize(instruction);
  const kind = rec ? rec.kind
    : (/\bstring\b/.test(instruction) ? "string" : "list");
  let seed = 4242;
  const rand = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x80000000;
  };
  const results = [];
  for (let t = 0; t < nTests; t++) {
    let input;
    if (kind === "string") {
      const chars = "abcXYZ ";
      input = Array.from({ length: Math.floor(rand() * 9) },
        () => chars[Math.floor(rand() * chars.length)]).join("");
    } else {
      const minLen = kind === "nonempty" ? 1 : 0;
      const len = minLen + Math.floor(rand() * (13 - minLen));
      input = Array.from({ length: len },
        () => Math.floor(rand() * 121) - 60);
    }
    let output, error = null, ok = null, expected;
    try {
      output = picoPyRun(code, Array.isArray(input) ? [...input] : input);
      if (rec) {
        expected = rec.expected(Array.isArray(input) ? [...input] : input);
        ok = picoPyEqual(output, expected);
      }
    } catch (err) {
      error = err.name + ": " + err.message;
      if (rec) ok = false;
    }
    results.push({ input, output, expected, ok, error });
  }
  return {
    recognized: !!rec,
    results,
    passed: results.filter(r => r.ok).length,
    total: results.length,
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    PICO100, PICO_PY_ADD, PICO_PY_KEYWORDS, picoPyTokenize,
    picoPyGenerate, picoPyRun, picoPyRecognize, picoPyTestGenerated,
  };
}
