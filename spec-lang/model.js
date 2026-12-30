// spec-lang: fixed-vocabulary spec -> implementation tiny Transformer.
// Model: d48, 3 layers, 4 heads, ffn128, 81,504 params, greedy decoding.
// Also contains a JS port of spec_lang.py's implementation interpreter and
// a small evaluator for require/ensure specs used by the demo tests.
const SPEC_VOCAB = ["int","bool","char","string","list","record","none","def","let","set","return","type","if","else","for","while","break","+","-","*","/","%","==","<",">","and","or","not","get","put","len","append","remove","input","output","require","ensure","all","exists","ask","answer","run","error","fix","explain","true","false","in","<=",">=","=","->","same_items","sum_of","product_of","sum_gt","count_of","count_gt","count_lt","subseq","first_index_of","v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","f0","0","1","2","3","4","5","6","7","8","9","(",")","{","}","[","]",";",",",".",":","<eos>"];
const SPEC_T2I = {};
SPEC_VOCAB.forEach((t, i) => { SPEC_T2I[t] = i; });
const SPEC_EOS = SPEC_T2I["<eos>"];

// Tokenize canonical spaced text, and also tolerate compact text such as
// ask def f0(v0:list[int])->int,ensure output==sum_of(v0) answer.
// Numbers are deliberately split into digit tokens, as in training.
function specTokenize(text) {
  const toks = [];
  const unknown = [];
  let i = 0;
  const words = SPEC_VOCAB.filter(t => /^[A-Za-z_]/.test(t))
    .sort((a, b) => b.length - a.length);
  while (i < text.length) {
    const c = text[i];
    if (/\s/.test(c)) { i++; continue; }
    const rest = text.slice(i);
    let hit = null;
    for (const op of ["->", "==", "<=", ">="]) {
      if (rest.startsWith(op)) { hit = op; break; }
    }
    if (!hit && /[A-Za-z_]/.test(c)) {
      hit = words.find(w => rest.startsWith(w) &&
        !/[A-Za-z0-9_]/.test(rest[w.length] || ""));
    }
    if (!hit && SPEC_T2I[c] !== undefined && !/[A-Za-z_]/.test(c)) hit = c;
    if (hit) { toks.push(hit); i += hit.length; continue; }
    const m = rest.match(/^[^\s]+/);
    unknown.push(m ? m[0] : c);
    i += m ? m[0].length : 1;
  }
  return { toks, unknown };
}

// --- weights ---
let _specWeights = null;
function specWeights() {
  if (_specWeights) return _specWeights;
  const bin = atob(SPEC_WEIGHTS_B64);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const all = new Float32Array(buf);
  _specWeights = {};
  for (const name in SPEC_TENSORS) {
    const t = SPEC_TENSORS[name];
    _specWeights[name] = {
      shape: t.shape,
      data: all.subarray(t.offset, t.offset + t.length),
    };
  }
  return _specWeights;
}

// --- tiny Transformer forward (last-position logits only) ---
const SPEC_D = 48, SPEC_HEADS = 4, SPEC_HD = 12, SPEC_LAYERS = 3;
const SPEC_MAXLEN = 224;

function specErf(x) { // Abramowitz-Stegun 7.1.26, as in pico-lang page
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const specGelu = x => 0.5 * x * (1 + specErf(x / Math.SQRT2));

function specLinear(x, W, b, outDim) {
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

function specLayerNorm(x, W, b) {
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

// Incremental forward with a KV cache: one token at a time, so generation
// does not recompute the whole prefix for every new token.
function specNewCache() {
  return Array.from({ length: SPEC_LAYERS }, () => ({ k: [], v: [] }));
}

function specForwardStep(tokenId, pos, cache) {
  const W = specWeights();
  const D = SPEC_D;
  const te = W["tok_emb.weight"].data, pe = W["pos_emb.weight"].data;
  let h = new Float32Array(D);
  for (let i = 0; i < D; i++) h[i] = te[tokenId * D + i] + pe[pos * D + i];
  for (let L = 0; L < SPEC_LAYERS; L++) {
    const p = "blocks." + L + ".";
    const qkv = specLinear(
      specLayerNorm(h, W[p + "ln1.weight"], W[p + "ln1.bias"]),
      W[p + "qkv.weight"], W[p + "qkv.bias"], 3 * D);
    cache[L].k.push(qkv.subarray(D, 2 * D));
    cache[L].v.push(qkv.subarray(2 * D, 3 * D));
    const T = cache[L].k.length;
    const concat = new Float32Array(D);
    for (let head = 0; head < SPEC_HEADS; head++) {
      const off = head * SPEC_HD;
      const scores = new Float32Array(T);
      let mx = -Infinity;
      for (let s = 0; s < T; s++) {
        let dot = 0;
        for (let i = 0; i < SPEC_HD; i++)
          dot += qkv[off + i] * cache[L].k[s][off + i];
        scores[s] = dot / Math.sqrt(SPEC_HD);
        if (scores[s] > mx) mx = scores[s];
      }
      let sum = 0;
      for (let s = 0; s < T; s++) {
        scores[s] = Math.exp(scores[s] - mx); sum += scores[s];
      }
      for (let i = 0; i < SPEC_HD; i++) {
        let acc = 0;
        for (let s = 0; s < T; s++)
          acc += (scores[s] / sum) * cache[L].v[s][off + i];
        concat[off + i] = acc;
      }
    }
    const attOut = specLinear(concat, W[p + "attn_out.weight"],
                              W[p + "attn_out.bias"], D);
    for (let i = 0; i < D; i++) h[i] += attOut[i];
    const n = specLayerNorm(h, W[p + "ln2.weight"], W[p + "ln2.bias"]);
    const mid = specLinear(n, W[p + "mlp.0.weight"], W[p + "mlp.0.bias"], 128);
    for (let i = 0; i < mid.length; i++) mid[i] = specGelu(mid[i]);
    const mlpOut = specLinear(mid, W[p + "mlp.2.weight"], W[p + "mlp.2.bias"], D);
    for (let i = 0; i < D; i++) h[i] += mlpOut[i];
  }
  const last = specLayerNorm(h, W["ln_f.weight"], W["ln_f.bias"]);
  const logits = new Float32Array(SPEC_VOCAB.length);
  for (let v = 0; v < SPEC_VOCAB.length; v++) {
    let s = 0;
    for (let i = 0; i < D; i++) s += te[v * D + i] * last[i];
    logits[v] = s;
  }
  return logits;
}

// Greedy generation from spec tokens. Returns generated implementation text.
function specGenerate(specText, maxNew) {
  maxNew = maxNew || 160;
  const parsed = specTokenize(specText);
  if (parsed.unknown.length)
    throw new Error("unknown token: " + parsed.unknown.join(" "));
  const ids = parsed.toks.map(t => SPEC_T2I[t]);
  if (!ids.length) throw new Error("empty spec");
  if (ids.length >= SPEC_MAXLEN) throw new Error("spec too long");
  const cache = specNewCache();
  let logits = null;
  ids.forEach((id, pos) => { logits = specForwardStep(id, pos, cache); });
  const out = [];
  for (let n = 0; n < maxNew && ids.length < SPEC_MAXLEN; n++) {
    let best = 0;
    for (let v = 1; v < logits.length; v++)
      if (logits[v] > logits[best]) best = v;
    if (best === SPEC_EOS) break;
    out.push(SPEC_VOCAB[best]);
    logits = specForwardStep(best, ids.length, cache);
    ids.push(best);
  }
  return out.join(" ");
}

// --- expression/statement parser (port of spec_lang.py Parser) ---
class SpecParser {
  constructor(toks) { this.toks = toks; this.i = 0; }
  peek() { return this.i < this.toks.length ? this.toks[this.i] : null; }
  next(expect) {
    const t = this.peek();
    if (expect !== undefined && t !== expect)
      throw new SyntaxError("expected " + expect + " got " + t);
    this.i++;
    return t;
  }
  parseProgram() {
    this.next("def"); this.next("f0"); this.next("(");
    const param = this.next(); this.next(")"); this.next("{");
    const body = this.parseStmts();
    this.next("}");
    if (this.i !== this.toks.length) throw new SyntaxError("trailing tokens");
    return { param, body };
  }
  parseStmts() {
    const out = [];
    while (this.peek() !== "}" && this.peek() !== null)
      out.push(this.parseStmt());
    return out;
  }
  parseStmt() {
    const t = this.peek();
    if (t === "let" || t === "set") {
      this.next(); const v = this.next(); this.next("=");
      const e = this.parseExpr(); this.next(";");
      return ["assign", v, e];
    }
    if (t === "return") {
      this.next(); const e = this.parseExpr(); this.next(";");
      return ["return", e];
    }
    if (t === "append") {
      this.next(); this.next("("); const a = this.parseExpr();
      this.next(","); const b = this.parseExpr(); this.next(")");
      this.next(";");
      return ["append", a, b];
    }
    if (t === "put") {
      this.next(); this.next("("); const a = this.parseExpr();
      this.next(","); const b = this.parseExpr(); this.next(",");
      const c = this.parseExpr(); this.next(")"); this.next(";");
      return ["put", a, b, c];
    }
    if (t === "if") {
      this.next(); const cond = this.parseExpr(); this.next("{");
      const then = this.parseStmts(); this.next("}");
      let els = [];
      if (this.peek() === "else") {
        this.next(); this.next("{");
        els = this.parseStmts(); this.next("}");
      }
      return ["if", cond, then, els];
    }
    if (t === "while") {
      this.next(); const cond = this.parseExpr(); this.next("{");
      const body = this.parseStmts(); this.next("}");
      return ["while", cond, body];
    }
    if (t === "for") {
      this.next(); const v = this.next(); this.next("in");
      const e = this.parseExpr(); this.next("{");
      const body = this.parseStmts(); this.next("}");
      return ["for", v, e, body];
    }
    if (t === "break") { this.next(); this.next(";"); return ["break"]; }
    throw new SyntaxError("bad stmt " + t);
  }
  parseExpr() { return this.parseOr(); }
  parseOr() {
    let e = this.parseAnd();
    while (this.peek() === "or") {
      this.next(); e = ["or", e, this.parseAnd()];
    }
    return e;
  }
  parseAnd() {
    let e = this.parseCmp();
    while (this.peek() === "and") {
      this.next(); e = ["and", e, this.parseCmp()];
    }
    return e;
  }
  parseCmp() {
    let e = this.parseAdd();
    while (["==", "<", ">", "<=", ">="].includes(this.peek())) {
      const op = this.next(); e = [op, e, this.parseAdd()];
    }
    return e;
  }
  parseAdd() {
    let e = this.parseMul();
    while (this.peek() === "+" || this.peek() === "-") {
      const op = this.next(); e = [op, e, this.parseMul()];
    }
    return e;
  }
  parseMul() {
    let e = this.parseUnary();
    while (["*", "/", "%"].includes(this.peek())) {
      const op = this.next(); e = [op, e, this.parseUnary()];
    }
    return e;
  }
  parseUnary() {
    if (this.peek() === "-") { this.next(); return ["neg", this.parseUnary()]; }
    if (this.peek() === "not") { this.next(); return ["not", this.parseUnary()]; }
    return this.parseAtom();
  }
  parseAtom() {
    const t = this.peek();
    if (/^[0-9]$/.test(t || "")) {
      let s = "";
      while (/^[0-9]$/.test(this.peek() || "")) s += this.next();
      return ["num", parseInt(s, 10)];
    }
    if (t === "true") { this.next(); return ["num", true]; }
    if (t === "false") { this.next(); return ["num", false]; }
    if (t === "none") { this.next(); return ["num", null]; }
    if (/^v[0-9]$/.test(t || "") || t === "input" || t === "output") {
      this.next(); return ["var", t];
    }
    if (t === "len" || t === "get" || SPEC_PREDICATES[t]) {
      const name = this.next(); this.next("(");
      const args = [];
      if (this.peek() !== ")") {
        args.push(this.parseExpr());
        while (this.peek() === ",") {
          this.next(); args.push(this.parseExpr());
        }
      }
      this.next(")");
      return ["call", name, args];
    }
    if (t === "all" || t === "exists") {
      const name = this.next(); this.next("(");
      const v = this.next(); this.next(",");
      const e = this.parseExpr(); this.next(")");
      return ["quant", name, v, e];
    }
    if (t === "[") {
      this.next(); const items = [];
      if (this.peek() !== "]") {
        items.push(this.parseExpr());
        while (this.peek() === ",") {
          this.next(); items.push(this.parseExpr());
        }
      }
      this.next("]");
      return ["list", items];
    }
    if (t === "(") {
      this.next(); const e = this.parseExpr(); this.next(")");
      return e;
    }
    throw new SyntaxError("bad atom " + t);
  }
}

const SPEC_PREDICATES = {
  same_items: 1, sum_of: 1, product_of: 1, sum_gt: 1, count_of: 1,
  count_gt: 1, count_lt: 1, subseq: 1, first_index_of: 1,
};

class SpecReturn { constructor(value) { this.value = value; } }
class SpecBreak {}

function specDeepEqual(a, b) {
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length &&
      a.every((x, i) => specDeepEqual(x, b[i]));
  }
  // Python semantics in the experiment: True == 1 and False == 0.
  if (typeof a === "boolean") a = a ? 1 : 0;
  if (typeof b === "boolean") b = b ? 1 : 0;
  return a === b;
}

function specTruthy(x) {
  if (Array.isArray(x)) return x.length > 0;
  return !!x;
}

function specIndex(list, idx) {
  if (!Array.isArray(list)) throw new TypeError("get on non-list");
  const i = idx < 0 ? list.length + idx : idx;
  if (!Number.isInteger(i) || i < 0 || i >= list.length)
    throw new RangeError("index out of range: " + idx);
  return list[i];
}

function specEvalExpr(e, env, state) {
  if (++state.steps > state.limit) throw new Error("step limit");
  const k = e[0];
  if (k === "num") return e[1];
  if (k === "var") {
    if (!(e[1] in env)) throw new ReferenceError("unknown variable " + e[1]);
    return env[e[1]];
  }
  if (k === "list") return e[1].map(x => specEvalExpr(x, env, state));
  if (k === "neg") return -specEvalExpr(e[1], env, state);
  if (k === "not") return !specTruthy(specEvalExpr(e[1], env, state));
  if (k === "and")
    return specTruthy(specEvalExpr(e[1], env, state)) &&
           specTruthy(specEvalExpr(e[2], env, state));
  if (k === "or")
    return specTruthy(specEvalExpr(e[1], env, state)) ||
           specTruthy(specEvalExpr(e[2], env, state));
  if (k === "quant") {
    // Convention from the experiment: all/exists range over indices.
    // Indices for which the body indexes out of range are not in domain
    // (e.g. sort's all(i, output[i] <= output[i+1]) excludes the last i).
    const input = env.v0 || env.input || [];
    const output = env.output;
    const maxLen = Math.max(
      Array.isArray(input) ? input.length : 0,
      Array.isArray(output) ? output.length : 0);
    for (let i = 0; i < maxLen; i++) {
      let val;
      try {
        val = specEvalExpr(e[3], Object.assign({}, env, { [e[2]]: i }), state);
      } catch (err) {
        if (err instanceof RangeError) continue;
        throw err;
      }
      if (e[1] === "all" && !specTruthy(val)) return false;
      if (e[1] === "exists" && specTruthy(val)) return true;
    }
    return e[1] === "all";
  }
  if (k === "call") {
    const name = e[1];
    const args = e[2].map(x => specEvalExpr(x, env, state));
    if (name === "len") {
      if (!Array.isArray(args[0])) throw new TypeError("len on non-list");
      return args[0].length;
    }
    if (name === "get") return specIndex(args[0], args[1]);
    if (name === "sum_of") return args[0].reduce((a, b) => a + b, 0);
    if (name === "product_of") return args[0].reduce((a, b) => a * b, 1);
    if (name === "sum_gt")
      return args[0].filter(x => x > args[1]).reduce((a, b) => a + b, 0);
    if (name === "count_of")
      return args[0].filter(x => specDeepEqual(x, args[1])).length;
    if (name === "count_gt") return args[0].filter(x => x > args[1]).length;
    if (name === "count_lt") return args[0].filter(x => x < args[1]).length;
    if (name === "same_items") {
      if (!Array.isArray(args[0]) || !Array.isArray(args[1])) return false;
      const a = [...args[0]].sort((x, y) => x - y);
      const b = [...args[1]].sort((x, y) => x - y);
      return specDeepEqual(a, b);
    }
    if (name === "subseq") {
      let j = 0;
      for (const x of args[1])
        if (j < args[0].length && specDeepEqual(args[0][j], x)) j++;
      return j === args[0].length;
    }
    if (name === "first_index_of") {
      for (let i = 0; i < args[0].length; i++)
        if (specDeepEqual(args[0][i], args[1])) return i;
      return -1;
    }
    throw new Error("unknown call " + name);
  }
  const a = specEvalExpr(e[1], env, state);
  const b = specEvalExpr(e[2], env, state);
  if (k === "+") {
    if (Array.isArray(a) && Array.isArray(b)) return a.concat(b);
    return a + b;
  }
  if (k === "-") return a - b;
  if (k === "*") {
    if (Array.isArray(a) && Number.isInteger(b))
      return Array.from({ length: Math.max(0, b) }, () => a).flat();
    if (Number.isInteger(a) && Array.isArray(b))
      return Array.from({ length: Math.max(0, a) }, () => b).flat();
    return a * b;
  }
  if (k === "/") return Math.trunc(a / b); // Python int(a / b)
  if (k === "%") return ((a % b) + b) % b; // Python modulo sign
  if (k === "==") return specDeepEqual(a, b);
  if (k === "<") return a < b;
  if (k === ">") return a > b;
  if (k === "<=") return a <= b;
  if (k === ">=") return a >= b;
  throw new Error("bad expression " + k);
}

// Port of spec_lang.run_impl.
function specRunImpl(text, arg, stepLimit) {
  const parsed = specTokenize(text);
  if (parsed.unknown.length)
    throw new SyntaxError("unknown token: " + parsed.unknown.join(" "));
  const prog = new SpecParser(parsed.toks).parseProgram();
  const env = { [prog.param]: Array.from(arg) };
  const state = { steps: 0, limit: stepLimit || 100000 };
  function ex(stmts) {
    for (const s of stmts) {
      if (++state.steps > state.limit) throw new Error("step limit");
      const k = s[0];
      if (k === "assign") env[s[1]] = specEvalExpr(s[2], env, state);
      else if (k === "return")
        throw new SpecReturn(specEvalExpr(s[1], env, state));
      else if (k === "append") {
        const list = specEvalExpr(s[1], env, state);
        if (!Array.isArray(list)) throw new TypeError("append on non-list");
        list.push(specEvalExpr(s[2], env, state));
      } else if (k === "put") {
        const list = specEvalExpr(s[1], env, state);
        const idx = specEvalExpr(s[2], env, state);
        if (!Array.isArray(list)) throw new TypeError("put on non-list");
        const i = idx < 0 ? list.length + idx : idx;
        if (!Number.isInteger(i) || i < 0 || i >= list.length)
          throw new RangeError("index out of range: " + idx);
        list[i] = specEvalExpr(s[3], env, state);
      } else if (k === "if") {
        ex(specTruthy(specEvalExpr(s[1], env, state)) ? s[2] : s[3]);
      } else if (k === "while") {
        try {
          while (specTruthy(specEvalExpr(s[1], env, state))) {
            if (++state.steps > state.limit) throw new Error("step limit");
            ex(s[2]);
          }
        } catch (err) {
          if (!(err instanceof SpecBreak)) throw err;
        }
      } else if (k === "for") {
        try {
          const seq = specEvalExpr(s[2], env, state);
          if (!Array.isArray(seq)) throw new TypeError("for on non-list");
          for (const item of Array.from(seq)) {
            env[s[1]] = item;
            ex(s[3]);
          }
        } catch (err) {
          if (!(err instanceof SpecBreak)) throw err;
        }
      } else if (k === "break") throw new SpecBreak();
    }
  }
  try {
    ex(prog.body);
  } catch (err) {
    if (err instanceof SpecReturn) return err.value;
    throw err;
  }
  return null;
}

// Parse require/ensure out of a spec for demo testing.
function specParseSpec(specText) {
  const parsed = specTokenize(specText);
  if (parsed.unknown.length)
    throw new SyntaxError("unknown token: " + parsed.unknown.join(" "));
  const toks = parsed.toks;
  const reqAt = toks.indexOf("require");
  const ensAt = toks.indexOf("ensure");
  const ansAt = toks.lastIndexOf("answer");
  if (ensAt < 0) throw new SyntaxError("ensure not found");
  let require = null;
  if (reqAt >= 0 && reqAt < ensAt) {
    const p = new SpecParser(toks.slice(reqAt + 1, ensAt));
    require = p.parseExpr();
    // A comma separates require from ensure in canonical specs.
    if (p.peek() === ",") p.next();
    if (p.i !== p.toks.length)
      throw new SyntaxError("bad require clause");
  }
  const p = new SpecParser(toks.slice(ensAt + 1, ansAt > ensAt ? ansAt : toks.length));
  const ensure = p.parseExpr();
  if (p.i !== p.toks.length) throw new SyntaxError("bad ensure clause");
  return { require, ensure };
}

// Deterministic demo tests: run generated code on fixed pseudo-random inputs
// satisfying require, then check ensure for each output.
function specTestGenerated(specText, implText, nTests) {
  nTests = nTests || 12;
  const spec = specParseSpec(specText);
  let seed = 999;
  const rand = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x80000000;
  };
  const results = [];
  let attempts = 0;
  while (results.length < nTests && attempts < 500) {
    attempts++;
    // Include longer lists occasionally so require len >= 7/9 can be met.
    const len = Math.floor(rand() * 13);
    const input = Array.from({ length: len },
      () => Math.floor(rand() * 81) - 40);
    const state = { steps: 0, limit: 100000 };
    try {
      if (spec.require &&
          !specTruthy(specEvalExpr(spec.require,
            { v0: input, input }, state)))
        continue;
    } catch (err) {
      continue;
    }
    let output, ok = false, error = null;
    try {
      output = specRunImpl(implText, input);
      ok = specTruthy(specEvalExpr(spec.ensure,
        { v0: input, input, output }, { steps: 0, limit: 100000 }));
    } catch (err) {
      error = err.name + ": " + err.message;
    }
    results.push({ input, output, ok, error });
  }
  return {
    results,
    passed: results.filter(r => r.ok).length,
    total: results.length,
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    SPEC_VOCAB, specTokenize, specGenerate, specRunImpl,
    specParseSpec, specTestGenerated,
  };
}
