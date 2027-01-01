// HinglishGuard in plain JavaScript: the same maths as detector/*.py, checked against it by tests/test_web_parity.py.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.HinglishGuard = api;
})(typeof self !== "undefined" ? self : this, () => {
  "use strict";

  /* ---------- text (detector/text.py) ---------- */
  const W = "[\\p{L}\\p{N}_]", NB = `(?<!${W})`, NA = `(?!${W})`; // Python's \w and \b are Unicode-aware; JavaScript's are not
  const URL = new RegExp(`https?\\s*:?\\s*/\\s*/\\s*\\S+|www\\.\\S+|${NB}(?:t|pic\\.twitter)\\s*\\.\\s*com?\\s*/\\s*\\S+|${NB}co\\s*/\\s*[A-Za-z0-9]{6,}${NA}`, "gu");
  const MENTION = new RegExp(`@\\s*_?\\s*${W}+`, "gu");
  const EMOJI_NAME = /:[A-Za-z0-9_-]+:/g;
  const EMOJI = /[\u{1F000}-\u{1FAFF}\u2600-\u27BF\uFE0F\u200d]/gu;
  const RT = new RegExp(`${NB}RT${NA}`, "gu");
  const L = "A-Za-z\\u0900-\\u0963\\u0971-\\u097F"; // Latin letters plus Devanagari letters, vowel signs and virama
  const TOKEN = new RegExp(`[${L}]+(?:'[A-Za-z]+)?|\\p{Nd}+|[^\\s${L}\\p{Nd}]`, "gu");
  const WORD = new RegExp(`${W}+`, "gu");
  const chars = (s) => Array.from(s);

  function clean(text) {
    return text.normalize("NFKC")
      .replace(URL, " ").replace(MENTION, " ").replace(EMOJI_NAME, " ").replace(EMOJI, " ")
      .replace(/…|#/g, " ").replace(/[’‘]/g, "'").replace(/[“”]/g, '"')
      .replace(RT, " ")
      .replace(/\s+([.,!?;:)])/g, "$1").replace(/[ \t]+/g, " ").replace(/\n\s*\n+/g, "\n").trim();
  }
  const tokens = (t) => t.match(TOKEN) || [];
  const words = (t) => tokens(t).filter((w) => /^\p{L}/u.test(w));

  function splitSentences(text, max = 40) {
    const out = [];
    for (const part of text.split(/(?<=[.!?।])\s+|\n+/)) {
      const ws = part.split(/\s+/).filter(Boolean);
      for (let i = 0; i < ws.length; i += max) out.push(ws.slice(i, i + max).join(" "));
    }
    return out;
  }
  const isDevanagari = (c) => c >= "\u0900" && c <= "\u097F";
  function devanagariShare(text) {
    const letters = text.match(/\p{L}/gu) || [];
    return letters.length ? letters.filter(isDevanagari).length / letters.length : 0;
  }

  // Same list as SCRIPTS in detector/langgate.py
  const SCRIPTS = [["Latin", "Latin"], ["Devanagari", "Devanagari"], ["Bengali", "Bengali"], ["Tamil", "Tamil"], ["Telugu", "Telugu"],
    ["Kannada", "Kannada"], ["Malayalam", "Malayalam"], ["Gujarati", "Gujarati"], ["Gurmukhi", "Gurmukhi"], ["Oriya", "Odia"],
    ["Arabic", "Arabic"], ["Cyrillic", "Cyrillic"], ["Greek", "Greek"], ["Han", "Chinese"], ["Hiragana", "Japanese"],
    ["Katakana", "Japanese"], ["Hangul", "Korean"], ["Thai", "Thai"], ["Hebrew", "Hebrew"], ["Sinhala", "Sinhala"],
    ["Tibetan", "Tibetan"], ["Georgian", "Georgian"], ["Armenian", "Armenian"], ["Ethiopic", "Ethiopic"]].map(([k, v]) => [new RegExp(`\\p{Script=${k}}`, "u"), v]);
  const scriptOf = (c) => { for (const [re, v] of SCRIPTS) if (re.test(c)) return v; return "Other"; };

  /* ---------- hashed n-grams (scikit-learn's HashingVectorizer + TfidfTransformer) ---------- */
  const enc = new TextEncoder();
  function murmur3(str) { // MurmurHash3 x86 32-bit, seed 0, signed result
    const b = enc.encode(str), n = b.length & ~3;
    let h = 0, k;
    for (let i = 0; i < n; i += 4) {
      k = b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24);
      k = Math.imul(k, 0xcc9e2d51); k = (k << 15) | (k >>> 17); h ^= Math.imul(k, 0x1b873593);
      h = (h << 13) | (h >>> 19); h = (Math.imul(h, 5) + 0xe6546b64) | 0;
    }
    k = 0;
    switch (b.length & 3) {
      case 3: k ^= b[n + 2] << 16; // falls through
      case 2: k ^= b[n + 1] << 8; // falls through
      case 1: k ^= b[n]; k = Math.imul(k, 0xcc9e2d51); k = (k << 15) | (k >>> 17); h ^= Math.imul(k, 0x1b873593);
    }
    h ^= b.length; h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
    return h | 0;
  }
  function charGrams(text, lo, hi) { // analyzer="char_wb"
    const out = [];
    for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
      const w = [" ", ...chars(word), " "];
      for (let n = lo; n <= hi; n++) {
        out.push(w.slice(0, n).join(""));
        if (w.length <= n) break; // a word shorter than n is counted once
        for (let i = 1; i + n <= w.length; i++) out.push(w.slice(i, i + n).join(""));
      }
    }
    return out;
  }
  function wordGrams(text) { // unigrams and bigrams
    const w = text.toLowerCase().match(WORD) || [];
    return w.concat(w.slice(1).map((x, i) => `${w[i]} ${x}`));
  }
  const count = (xs) => { const m = new Map(); for (const x of xs) m.set(x, (m.get(x) || 0) + 1); return m; };

  /** Dot product of one L2-normalised sublinear TF-IDF block with its weights. */
  function score(counts, lookup, idfUnseen) {
    let dot = 0, sq = 0;
    for (const [key, c] of counts) {
      const f = lookup(key), v = (1 + Math.log(c)) * (f ? f[0] : idfUnseen);
      sq += v * v;
      if (f) dot += v * f[1];
    }
    return sq ? dot / Math.sqrt(sq) : 0;
  }

  /* ---------- the detector ---------- */
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const round = (x, d) => Number(x.toFixed(d));
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;

  const reader = (buffer) => (T, r) => new T(buffer, r.at, r.n);

  /** The parts every language needs: the Hindi/English word tagger and the language router. */
  function createShared(data, buffer) {
    const arr = reader(buffer), idf = arr(Float32Array, data.idf), gramAt = new Map(data.grams.map((g, i) => [g, i]));
    const lex = new Map();
    for (const w of data.en.split(" ")) lex.set(w, "en");
    for (const w of data.hi.split(" ")) lex.set(w, "hi");
    const tagger = (coef, bias) => { // each model has its own weights for words outside the word list
      const seen = new Map();
      return (word) => {
        const w = word.toLowerCase();
        if (isDevanagari(w[0])) return "hi";
        if (lex.has(w)) return lex.get(w);
        if (!seen.has(w)) {
          const known = charGrams(w, 1, 4).filter((g) => gramAt.has(g)); // TfidfVectorizer drops unknown n-grams
          seen.set(w, sigmoid(score(count(known), (g) => [idf[gramAt.get(g)], coef[gramAt.get(g)]], 0) + bias) >= 0.5 ? "hi" : "en");
        }
        return seen.get(w);
      };
    };
    const tag = tagger(arr(Float32Array, data.router.coef), data.router.bias);
    const gate = data.gate && Object.fromEntries(Object.entries(data.gate).map(([k, g]) => {
      const idf = arr(Float32Array, g.idf), coef = arr(Float32Array, g.coef);
      return [k, { ...g, p: (t) => sigmoid(score(count(charGrams(t, 2, 5).map((x) => Math.abs(murmur3(x)) % g.size)), (i) => [idf[i], coef[i]], 0) + g.bias) }];
    }));
    function checkGate(t) { // detector/langgate.py
      const letters = t.match(/\p{L}/gu) || [];
      if (!letters.length) return { supported: true };
      const cnt = new Map();
      for (const c of letters) { const sc = scriptOf(c); cnt.set(sc, (cnt.get(sc) || 0) + 1); }
      let top = null; for (const [k, v] of cnt) if (top === null || v > cnt.get(top)) top = k;
      const share = (k) => (cnt.get(k) || 0) / letters.length;
      if (!gate[top] || share("Latin") + share("Devanagari") < 0.5)
        return { supported: false, script: top, p_supported: 0, reason: `This text is written in ${top} script. HinglishGuard supports Hinglish, English and Hindi only.` };
      const p = gate[top].p(t);
      if (p >= gate[top].tau) return { supported: true };
      const other = top === "Devanagari" ? "another language written in Devanagari (for example Marathi, Nepali or Sanskrit)"
        : "a language other than English or Hinglish (for example French, Spanish or Indonesian)";
      return { supported: false, script: top, p_supported: round(p, 3), reason: `This looks like ${other}. HinglishGuard supports Hinglish, English and Hindi only.` };
    }
    function detectLanguage(text) { // detector/router.py
      if (gate) {
        const g = checkGate(clean(text));
        if (!g.supported) return ["other", { script: g.script, p_supported: g.p_supported, reason: g.reason }];
      }
      const t = clean(text), deva = devanagariShare(t), ws = words(t).filter((w) => /^[\x00-\x7F]+$/.test(w));
      const hindi = ws.length ? ws.filter((w) => tag(w) === "hi").length / ws.length : 0;
      return [deva >= 0.5 ? "hi" : hindi >= 0.3 ? "hinglish" : "en", { devanagari_share: round(deva, 3), roman_hindi_share: round(hindi, 3) }];
    }
    return { ...data, tagger, detectLanguage };
  }

  function create(model, buffer, shared) {
    const arr = reader(buffer);
    const block = (b) => {
      const idx = arr(Uint32Array, b.idx), idf = arr(Float32Array, b.idf), coef = arr(Float32Array, b.coef);
      const map = new Map(); for (let i = 0; i < idx.length; i++) map.set(idx[i], [idf[i], coef[i]]);
      return (grams) => score(count(grams.map((g) => Math.abs(murmur3(g)) % b.size)), (k) => map.get(k), b.idfUnseen);
    };
    const ngram = (m) => {
      const c = m.char && block(m.char), w = m.word && block(m.word);
      const raw = (t) => (c ? c(charGrams(t, 2, 5)) : 0) + (w ? w(wordGrams(t)) : 0);
      return { raw, logit: (t) => raw(t) + m.bias };
    };
    const main = ngram(model.ngram), baseline = ngram(model.baseline);

    const lang = shared.tagger(arr(Float32Array, model.tagger.coef), model.tagger.bias);
    const SMS = new Set(shared.smsOnly);
    function style(text) { // detector/codemix.py style_features
      const toks = tokens(text), ws = words(text), n = Math.max(ws.length, 1), tags = ws.map(lang);
      const low = ws.map((w) => w.toLowerCase()), lens = ws.length ? ws.map((w) => chars(w).length) : [0];
      const hi = tags.filter((t) => t === "hi").length, m = mean(lens);
      const share = (f, list = low) => list.filter(f).length / n;
      const switches = tags.filter((t, i) => i && t !== tags[i - 1]).length;
      const f = [
        ws.length ? 1 - Math.max(hi, tags.length - hi) / tags.length : 0,
        switches / n, hi / n, Math.log1p(ws.length), m, new Set(low).size / n,
        share((t) => !/^[\p{L}\p{N}]/u.test(t), toks),
        toks.length && ".!?।".includes(toks[toks.length - 1]) ? 1 : 0,
        ws.length && /^\p{Lu}/u.test(ws[0]) ? 1 : 0,
        share((w) => /^\p{Lu}/u.test(w), ws), share((t) => /^\p{Nd}+$/u.test(t), toks),
        share((w) => SMS.has(w)), share((w) => /^[\x00-\x7F]{2,}$/.test(w) && !/[aeiouy]/.test(w)), share((w) => /(.)\1\1/u.test(w)),
        (text.match(/,/g) || []).length / n, Math.sqrt(mean(lens.map((l) => (l - m) ** 2))),
      ];
      return { f, tags, switches };
    }
    const scaled = (f) => f.map((x, i) => (x - model.scaler.mean[i]) / model.scaler.scale[i]);
    function proba(text, f = style(text).f) {
      const z = scaled(f);
      return sigmoid(dot([main.logit(text), dot(z, model.style.coef) + model.style.bias, ...z], model.fusion.coef) + model.fusion.bias);
    }

    function analyze(raw, alpha = 0.1) {
      const text = clean(raw);
      if (!text) throw new Error("Please enter some text.");
      const tau = model.tau[String(alpha)];
      if (tau === undefined) throw new Error("Unknown strictness level.");
      const label = (p) => (Math.max(p, 1 - p) < tau ? "Uncertain" : p >= 0.5 ? "AI" : "Human");

      const sentences = splitSentences(text).map((s) => {
        const p = proba(s);
        return { text: s, p_ai: round(p, 4), label: label(p), words: words(s).map((w) => ({ w, c: round(main.raw(w), 3), lang: lang(w) })) };
      });
      const total = { AI: 0, Human: 0, Uncertain: 0 };
      sentences.forEach((s) => { total[s.label] += Math.max(s.words.length, 1); });
      const all = total.AI + total.Human + total.Uncertain;

      const { f, tags, switches } = style(text), p = proba(text, f), z = scaled(f), push = model.fusion.coef.slice(2);
      const signals = shared.features.map(([key, name], i) => ({
        name, key, value: round(f[i], 3), z_vs_human: round((f[i] - model.human.mean[i]) / Math.max(model.human.std[i], 1e-6), 2), push: round(push[i] * z[i], 3),
      })).sort((a, b) => Math.abs(b.push) - Math.abs(a.push)).slice(0, 8);

      const warnings = [], deva = devanagariShare(text), n = tags.length;
      if (n < 6) warnings.push("Very short text: fewer than 6 words gives the model little to go on.");
      if (model.lang === "hinglish" && deva > 0.3) warnings.push("This text is mostly in Devanagari script; the Hindi model fits it better.");
      if (model.lang === "hinglish" && n >= 6 && f[2] < 0.2) warnings.push("Very little Hindi detected: this looks like plain English; the English model fits it better.");
      if (model.lang === "en" && (deva > 0.3 || (n >= 6 && f[2] >= 0.3))) warnings.push("This text has a lot of Hindi in it; the Hinglish or Hindi model fits it better.");
      if (model.lang === "hi" && deva < 0.5) warnings.push("This text is mostly in English letters; the Hinglish or English model fits it better.");
      return {
        verdict: label(p), p_ai: round(p, 4), tau: round(tau, 4), alpha,
        share: { ai: round(total.AI / all, 3), human: round(total.Human / all, 3), uncertain: round(total.Uncertain / all, 3) },
        sentences,
        codemix: { cmi: round(f[0] * 100, 1), hindi_share: round(f[2], 3), english_share: round(1 - f[2], 3), switches, n_words: tags.length },
        signals, warnings,
      };
    }

    /* ---------- edits (detector/attacks.py) ---------- */
    const rng = (seed) => () => { // mulberry32: repeatable, but not the same sequence as Python's random
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const isAlpha = (s) => /^\p{L}+$/u.test(s);
    const edits = {
      normalise: (t) => t.toLowerCase().replace(/[^\p{L}\p{N}_\s'\u0900-\u0963\u0971-\u097F]|\p{Nd}/gu, " ").replace(/\s+/g, " ").trim(),
      humanise(t, r) {
        const out = t.split(/\s+/).filter(Boolean).map((w) => {
          const core = w.replace(/[^\p{L}\p{N}_']/gu, "").toLowerCase(), tail = w.match(/[.,!?]*$/)[0];
          const short = Object.hasOwn(shared.short, core) && shared.short[core];
          if (short && r() < 0.8) return short[Math.floor(r() * short.length)] + (r() < 0.3 ? tail : "");
          if (isAlpha(core) && r() < 0.15) return core.length <= 3 ? core : chars(core).filter((c, i, a) => i === 0 || i === a.length - 1 || !"aeiou".includes(c) || r() > 0.5).join("");
          return r() < 0.7 ? w.toLowerCase() : w;
        }).join(" ");
        return r() < 0.6 ? out.replace(/[.!]+$/, "") : out;
      },
      typos(t, r, rate = 0.04) {
        const cs = chars(t), out = [];
        for (let i = 0; i < cs.length; i++) {
          const c = cs[i], x = r();
          if (isAlpha(c) && x < rate / 3) continue;
          if (isAlpha(c) && x < (2 * rate) / 3 && i + 1 < cs.length && isAlpha(cs[i + 1])) out.push(cs[++i], c);
          else if (isAlpha(c) && x < rate) out.push(c, c);
          else out.push(c);
        }
        return out.join("");
      },
    };
    const attack = (text, kind, seed = 0, alpha = 0.1) => {
      if (!Object.hasOwn(edits, kind)) throw new Error(`Unknown edit '${kind}'.`);
      const edited = edits[kind](text, rng(seed + 1));
      const base = (t) => round(sigmoid(baseline.logit(t)), 4);
      return { original: text, edited, before: analyze(text, alpha), after: analyze(edited, alpha), baseline_before: base(text), baseline_after: base(edited) };
    };
    return { analyze, attack, proba: (t) => proba(t), baseline: (t) => sigmoid(baseline.logit(t)) };
  }
  return { create, createShared, clean, splitSentences, murmur3 };
});
