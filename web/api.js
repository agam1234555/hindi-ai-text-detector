// Answers the UI's /api/* calls inside the browser, so app/static/app.js runs unchanged without a server.
(() => {
  "use strict";
  const MAX_CHARS = 5000, realFetch = window.fetch.bind(window);
  const get = async (f) => { const r = await realFetch(f); if (!r.ok) throw new Error(`Could not load ${f}`); return r; };
  const json = async (f) => (await get(f)).json();

  // Each file set is downloaded once, when first needed. A failed download is retried on the next click.
  const cache = {};
  const once = (key, load) => (cache[key] ??= load().catch((e) => { delete cache[key]; throw e; }));
  const pair = (name) => Promise.all([json(`${name}.json`), get(`${name}.bin`).then((r) => r.arrayBuffer())]);
  const shared = () => once("shared", async () => HinglishGuard.createShared(...await pair("shared")));
  const detector = (lang) => once(lang, async () => { const [s, [m, b]] = await Promise.all([shared(), pair(lang)]); return HinglishGuard.create(m, b, s); });

  const LANGS = ["hinglish", "hi", "en"];
  const input = (text) => { const t = text.trim(); if (!t) throw new Error("Please enter some text."); return t; };
  const known = (lang) => { if (!LANGS.includes(lang)) throw new Error("No results for that language."); return lang; };

  /** The language to use: the one the visitor picked, or the router's choice. */
  async function route(text, picked) {
    const s = await shared();
    if (LANGS.includes(picked)) return { lang: picked, lang_name: s.langs[picked], lang_auto: false, lang_evidence: null };
    const [lang, evidence] = s.detectLanguage(text);
    return { lang, lang_name: lang === "other" ? "Not supported" : s.langs[lang], lang_auto: true, lang_evidence: evidence };
  }
  async function analyze(text, alpha, picked) {
    const info0 = await route(text, picked);
    if (info0.lang === "other") return { unsupported: true, ...info0, reason: info0.lang_evidence.reason };
    const info = info0, t = text.slice(0, MAX_CHARS), d = await detector(info.lang), t0 = performance.now();
    const out = d.analyze(t, alpha);
    return { ...out, ...info, truncated: text.length > MAX_CHARS, ms: Math.round(10 * (performance.now() - t0)) / 10 };
  }

  function parseCSV(s) {
    const rows = [[""]]; let quoted = false;
    for (let i = 0; i < s.length; i++) {
      const row = rows[rows.length - 1], c = s[i];
      if (quoted) { if (c !== '"') row[row.length - 1] += c; else if (s[i + 1] === '"') { row[row.length - 1] += c; i++; } else quoted = false; }
      else if (c === '"') quoted = true;
      else if (c === ",") row.push("");
      else if (c === "\n") rows.push([""]);
      else if (c !== "\r") row[row.length - 1] += c;
    }
    return rows;
  }
  function readItems(name, content) {
    if (!name.toLowerCase().endsWith(".csv")) return content.split(/\r?\n/);
    const [head, ...rows] = parseCSV(content);
    const i = head.findIndex((h) => ["text", "sentence", "content", "message"].includes(h.trim().toLowerCase()));
    return rows.map((r) => r[Math.max(i, 0)] || "");
  }

  const lang = (url) => url.searchParams.get("lang") || "hinglish";
  const routes = {
    "/api/languages": async () => { const s = await shared(); return LANGS.map((key) => ({ key, name: s.langs[key] })); },
    "/api/examples": () => json("examples.json"),
    "/api/metrics": (url) => json(`metrics-${known(lang(url))}.json`),
    "/api/router": () => json("router.json"),
    "/api/attacks": async (url) => (await json("attacks.json"))[known(lang(url))],
    "/api/analyze": async (_, body) => {
      const { text, alpha = 0.1, lang: picked } = JSON.parse(body);
      return analyze(input(text), alpha, picked);
    },
    "/api/attack": async (_, body) => {
      const { text, attack = "humanise", seed = 0, alpha = 0.1, lang: picked } = JSON.parse(body);
      const t = input(text).slice(0, MAX_CHARS), info = await route(t, picked);
      if (info.lang === "other") throw new Error(info.lang_evidence.reason + " Pick a language above to try anyway.");
      return { ...(await detector(info.lang)).attack(t, attack, seed, alpha), lang: info.lang, lang_name: info.lang_name, lang_auto: info.lang_auto };
    },
    "/api/batch": async (url, form) => {
      const file = form.get("file"), alpha = Number(url.searchParams.get("alpha") || 0.1), picked = url.searchParams.get("lang");
      if (file.size > 2e6) throw new Error("File too large (limit 2 MB).");
      const items = readItems(file.name, (await file.text()).replace(/^\uFEFF/, "")).map((t) => t.trim()).filter(Boolean).slice(0, 500);
      if (!items.length) throw new Error("No text found in the file.");
      const s = await shared(), rows = [], summary = { AI: 0, Human: 0, Uncertain: 0 }, languages = {};
      for (const l of LANGS) languages[s.langs[l]] = 0;
      languages["Not supported"] = 0;
      for (const [i, text] of items.entries()) {
        if (i % 25 === 0) await new Promise((r) => setTimeout(r)); // keep the page responsive
        const t = text.slice(0, MAX_CHARS);
        if (!HinglishGuard.clean(t)) continue; // nothing left after cleaning
        const r = await analyze(t, alpha, picked);
        if (r.unsupported) {
          languages["Not supported"]++;
          rows.push({ id: i + 1, text, language: "Not supported", verdict: "Skipped", p_ai: null, cmi: null, hindi_share: null, warning: "Not Hinglish, English or Hindi, so it was not scored." });
          continue;
        }
        summary[r.verdict]++; languages[r.lang_name]++;
        rows.push({ id: i + 1, text, language: r.lang_name, verdict: r.verdict, p_ai: r.p_ai, cmi: r.codemix.cmi, hindi_share: r.codemix.hindi_share, warning: r.warnings.join(" ") });
      }
      return { n: rows.length, rows, summary, languages };
    },
  };
  window.fetch = async (path, opts = {}) => {
    const url = new URL(path, location.href), route = typeof path === "string" && path.startsWith("/api/") && routes[url.pathname];
    if (!route) return realFetch(path, opts);
    const reply = (data, status) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
    try { return reply(await route(url, opts.body), 200); } catch (e) { return reply({ detail: e.message }, 400); }
  };
  detector("hinglish").catch(() => {}); // start loading early; a failure is reported when the visitor presses the button
})();
