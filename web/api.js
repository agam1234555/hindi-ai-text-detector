// Answers the UI's /api/* calls inside the browser, so app/static/app.js runs unchanged without a server.
(() => {
  "use strict";
  const MAX_CHARS = 5000, realFetch = window.fetch.bind(window);
  const get = async (f) => { const r = await realFetch(f); if (!r.ok) throw new Error(`Could not load ${f}`); return r; };
  let loading;
  const detector = () => (loading ??= Promise.all([get("model.json").then((r) => r.json()), get("model.bin").then((r) => r.arrayBuffer())])
    .then(([m, b]) => HinglishGuard.create(m, b)).catch((e) => { loading = undefined; throw e; }));
  const input = (text) => { const t = text.trim(); if (!t) throw new Error("Please enter some text."); return t; };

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

  const routes = {
    "/api/examples": async () => (await get("examples.json")).json(),
    "/api/metrics": async () => (await get("metrics.json")).json(),
    "/api/attacks": async () => [["normalise", "Lower-case, no punctuation"], ["humanise", "Chat short forms (humaniser)"], ["typos", "Random typos"]].map(([key, label]) => ({ key, label })),
    "/api/analyze": async (_, body) => {
      const { text, alpha } = JSON.parse(body), t = input(text), d = await detector(), t0 = performance.now();
      const out = d.analyze(t.slice(0, MAX_CHARS), alpha);
      return { ...out, truncated: t.length > MAX_CHARS, ms: Math.round(10 * (performance.now() - t0)) / 10 };
    },
    "/api/attack": async (_, body) => {
      const { text, attack, seed, alpha } = JSON.parse(body);
      return (await detector()).attack(input(text).slice(0, MAX_CHARS), attack, seed, alpha);
    },
    "/api/batch": async (url, form) => {
      const file = form.get("file"), alpha = Number(url.searchParams.get("alpha"));
      if (file.size > 2e6) throw new Error("File too large (limit 2 MB).");
      const items = readItems(file.name, (await file.text()).replace(/^\uFEFF/, "")).map((t) => t.trim()).filter(Boolean).slice(0, 500);
      if (!items.length) throw new Error("No text found in the file.");
      const d = await detector(), rows = [], summary = { AI: 0, Human: 0, Uncertain: 0 };
      for (const [i, text] of items.entries()) {
        if (i % 25 === 0) await new Promise((r) => setTimeout(r)); // keep the page responsive
        let r; try { r = d.analyze(text.slice(0, MAX_CHARS), alpha); } catch { continue; } // nothing left after cleaning
        summary[r.verdict]++;
        rows.push({ id: i + 1, text, verdict: r.verdict, p_ai: r.p_ai, cmi: r.codemix.cmi, hindi_share: r.codemix.hindi_share, warning: r.warnings.join(" ") });
      }
      return { n: rows.length, rows, summary };
    },
  };
  window.fetch = async (path, opts = {}) => {
    const url = new URL(path, location.href), route = typeof path === "string" && path.startsWith("/api/") && routes[url.pathname];
    if (!route) return realFetch(path, opts);
    const reply = (data, status) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
    try { return reply(await route(url, opts.body), 200); } catch (e) { return reply({ detail: e.message }, 400); }
  };
  detector().catch(() => {}); // start loading early; a failure is reported when the visitor presses the button
})();
