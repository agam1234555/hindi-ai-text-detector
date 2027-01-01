"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const pct = (x, d = 0) => x == null ? "–" : (100 * x).toFixed(d) + "%";
const ALPHAS = [[0.05, "Strict (≤5% errors)"], [0.075, "Careful (≤7.5% errors)"], [0.1, "Balanced (≤10% errors)"], [0.15, "Relaxed (≤15% errors)"]];
const curAlpha = () => ALPHAS[$("#alpha").value][0];
let last = null, view = "label", examples = null, metrics = {}, batchRows = null;
let pickLang = "auto", atkLang = "hinglish", resLang = "hinglish";
const LNAME = {hinglish: "Hinglish", en: "English", hi: "Hindi"};
function segPick(sel, cb) {
  $$(sel + " button").forEach(b => b.onclick = () => { $$(sel + " button").forEach(x => x.classList.toggle("on", x === b)); cb(b.dataset.l); });
}

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => t.hidden = true, 3500);
}
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) throw new Error((data && (data.detail?.[0]?.msg || data.detail)) || `Server error ${r.status}`);
  return data;
}
function busy(btn, on, label) {
  if (on) { btn.dataset.label = btn.innerHTML; btn.innerHTML = `<span class="spinner"></span>${label || "Working…"}`; btn.disabled = true; }
  else { btn.innerHTML = btn.dataset.label; btn.disabled = false; }
}

/* ---------------- tabs & theme ---------------- */
function showTab(name) {
  $$(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + name));
  $$("#tabs a").forEach(a => a.classList.toggle("active", a.dataset.tab === name));
  if (name === "results") loadResults();
  window.scrollTo({top: 0});
}
$$("[data-tab]").forEach(a => a.addEventListener("click", e => { e.preventDefault(); history.replaceState(null, "", "#" + a.dataset.tab); showTab(a.dataset.tab); }));
const theme = localStorage.getItem("hg-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
document.documentElement.dataset.theme = theme;
$("#theme").onclick = () => { const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = t; localStorage.setItem("hg-theme", t); };

/* ---------------- detect ---------------- */
const input = $("#input");
input.addEventListener("input", () => { const n = input.value.trim().split(/\s+/).filter(Boolean).length; $("#count").textContent = n + (n === 1 ? " word" : " words"); });
$("#alpha").addEventListener("input", e => { $("#alpha-label").textContent = ALPHAS[e.target.value][1]; if (last) analyze(); });
$("#clear").onclick = () => { input.value = ""; input.dispatchEvent(new Event("input")); $("#result").hidden = true; $("#empty").innerHTML = EMPTY_HTML; $("#empty").hidden = false; $("#detail").hidden = true; last = null; };
$("#go").onclick = () => analyze();
input.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyze(); });

async function loadExamples() {
  try { examples = await api("/api/examples"); } catch (e) { return; }
  renderChips();
}
function renderChips() {
  const box = $("#examples");
  box.innerHTML = `<span class="muted">Try an example:</span>`;
  const langs = pickLang === "auto" ? Object.keys(examples.detect) : [pickLang];
  langs.forEach(l => (examples.detect[l] || []).forEach((ex, i) => {
    if (pickLang === "auto" && i > 1 && !(l === "hinglish" && i === 4)) return;  // auto: a few from each language
    const b = document.createElement("button"); b.className = "chip";
    b.textContent = (pickLang === "auto" ? LNAME[l] + ": " : "") + ex.title;
    b.onclick = () => { input.value = ex.text; input.dispatchEvent(new Event("input")); analyze(); };
    box.appendChild(b);
  }));
}
segPick("#lang-pick", l => { pickLang = l; if (examples) renderChips(); if (last) analyze(); });

async function analyze() {
  const text = input.value.trim();
  if (!text) { toast("Please paste some text first."); input.focus(); return; }
  const btn = $("#go"); busy(btn, true, "Analyzing…");
  try {
    last = await api("/api/analyze", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text, alpha: ALPHAS[$("#alpha").value][0], lang: pickLang})});
    render(last);
  } catch (e) { toast(e.message); }
  finally { busy(btn, false); }
}

const EMPTY_HTML = $("#empty").innerHTML;
function render(r) {
  if (r.unsupported) { // another language: no detector fits it, so say so instead of guessing
    $("#result").hidden = true; $("#detail").hidden = true; $("#empty").hidden = false;
    $("#empty").innerHTML = `<div class="warn">⚠ ${esc(r.reason)}</div><p class="muted small">Detected script: ${esc(r.lang_evidence.script || "unknown")}. If this is wrong, pick Hinglish, Hindi or English above instead of Auto.</p>`;
    return;
  }
  $("#empty").innerHTML = EMPTY_HTML; $("#empty").hidden = true; $("#result").hidden = false; $("#detail").hidden = false;
  const p = r.p_ai;
  $("#g-num").textContent = pct(p);
  const arc = $("#g-arc"); arc.style.strokeDashoffset = 157 * (1 - p);
  arc.style.stroke = r.verdict === "AI" ? "var(--ai)" : r.verdict === "Human" ? "var(--hu)" : "var(--un)";
  const v = $("#verdict"); v.className = "pill " + r.verdict;
  v.textContent = r.verdict === "AI" ? "Likely AI-written" : r.verdict === "Human" ? "Likely human-written" : "Uncertain";
  const lb = $("#lang-badge");
  lb.textContent = (r.lang === "hi" ? "हिंदी Hindi" : r.lang_name) + (r.lang_auto ? " · detected" : " · chosen");
  lb.title = r.lang_auto && r.lang_evidence ? `Devanagari letters ${pct(r.lang_evidence.devanagari_share)}, Hindi words in English letters ${pct(r.lang_evidence.roman_hindi_share)}` : "Language chosen by you";
  const nS = r.sentences.length;
  const nAI = r.sentences.filter(s => s.label === "AI").length, nH = r.sentences.filter(s => s.label === "Human").length;
  $("#verdict-line").innerHTML = r.verdict === "Uncertain"
    ? `The model is not confident enough at this strictness level (needs ${pct(r.tau)} confidence). ${nAI} of ${nS} sentences look AI-written, ${nH} human.`
    : `${nAI} of ${nS} sentence${nS > 1 ? "s" : ""} ${nAI === 1 ? "looks" : "look"} AI-written, ${nH} human${nS - nAI - nH ? `, ${nS - nAI - nH} uncertain` : ""}.`;
  $("#timing").textContent = `Analysed in ${r.ms} ms${r.truncated ? " · only the first 5,000 characters were checked" : ""}`;
  $("#share-bar").innerHTML = `<div class="ai" style="width:${pct(r.share.ai, 1)}" title="AI ${pct(r.share.ai)}"></div><div class="un" style="width:${pct(r.share.uncertain, 1)}" title="Uncertain ${pct(r.share.uncertain)}"></div><div class="hu" style="width:${pct(r.share.human, 1)}" title="Human ${pct(r.share.human)}"></div>`;
  $("#warnings").innerHTML = r.warnings.map(w => `<div class="warn">⚠ ${esc(w)}</div>`).join("");
  const c = r.codemix;
  $("#stats").innerHTML = [
    [c.cmi, "Code-Mixing Index", "0 = one language, 50 = evenly mixed"],
    [pct(c.hindi_share), "Hindi words", ""],
    [pct(c.english_share), "English words", ""],
    [c.switches, "Language switches", "times the text changes language"],
  ].map(([b, s, t]) => `<div class="stat" title="${esc(t)}"><b>${b}</b><span>${s}</span></div>`).join("");
  renderHighlight(); renderSignals(r); renderSentTable(r);
}

function renderHighlight() {
  if (!last) return;
  const box = $("#highlight");
  const help = {label: "Each sentence is coloured by its label. Hover a sentence to see its score.",
    lang: "Each word is tagged by the language identifier: orange = Hindi, blue = English.",
    words: "Darker red = the word pushed the score towards AI; darker green = towards human."}[view];
  $("#view-help").textContent = help;
  let maxC = 0.001;
  last.sentences.forEach(s => s.words.forEach(w => maxC = Math.max(maxC, Math.abs(w.c))));
  box.innerHTML = last.sentences.map(s => {
    const tip = `${s.label} · AI probability ${pct(s.p_ai)}`;
    if (view === "label") return `<span class="s ${s.label}" title="${esc(tip)}">${esc(s.text)}</span>`;
    if (view === "lang") return `<span class="s" title="${esc(tip)}">${s.words.map(w => `<span class="w ${w.lang}">${esc(w.w)}</span>`).join(" ")}</span>`;
    return `<span class="s" title="${esc(tip)}">${s.words.map(w => {
      const a = Math.min(1, Math.abs(w.c) / maxC) * 0.75;
      const col = w.c > 0 ? `rgba(229,72,77,${a})` : `rgba(47,158,107,${a})`;
      return `<span class="w" style="background:${col}" title="${w.c > 0 ? "+" : ""}${w.c.toFixed(2)}">${esc(w.w)}</span>`;
    }).join(" ")}</span>`;
  }).join(" ");
  if (view === "lang") box.insertAdjacentHTML("beforeend", `<div class="lang-legend"><span><i class="sw" style="background:var(--hi-bg)"></i>Hindi</span><span><i class="sw" style="background:var(--en-bg)"></i>English</span></div>`);
}
$$("#view button").forEach(b => b.onclick = () => { view = b.dataset.v; $$("#view button").forEach(x => x.classList.toggle("on", x === b)); renderHighlight(); });

function renderSignals(r) {
  const m = Math.max(0.01, ...r.signals.map(s => Math.abs(s.push)));
  $("#signals").innerHTML = r.signals.map(s => {
    const w = 50 * Math.abs(s.push) / m;
    const style = s.push > 0 ? `left:50%;width:${w}%;background:var(--ai)` : `right:50%;width:${w}%;background:var(--hu)`;
    const zt = s.z_vs_human > 0.3 ? "higher than typical human" : s.z_vs_human < -0.3 ? "lower than typical human" : "similar to human";
    return `<div class="sig"><span>${esc(s.name)}<br><span class="muted small">${esc(zt)}</span></span><div class="bar"><i style="${style}"></i></div><span class="z">${s.value}</span></div>`;
  }).join("");
}
function renderSentTable(r) {
  $("#sent-table").innerHTML = `<tr><th>#</th><th>Sentence</th><th>AI prob.</th><th>Label</th></tr>` +
    r.sentences.map((s, i) => `<tr><td>${i + 1}</td><td>${esc(s.text.length > 90 ? s.text.slice(0, 90) + "…" : s.text)}</td><td class="num-cell">${pct(s.p_ai)}</td><td><span class="tag ${s.label}">${s.label}</span></td></tr>`).join("");
}
function download(name, text, type) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const csvCell = v => `"${String(v).replace(/"/g, '""')}"`;
$("#dl-json").onclick = () => last && download("hinglishguard_result.json", JSON.stringify(last, null, 2), "application/json");
$("#dl-csv").onclick = () => last && download("hinglishguard_sentences.csv", "sentence,ai_probability,label\n" + last.sentences.map(s => [csvCell(s.text), s.p_ai, s.label].join(",")).join("\n"), "text/csv");
$("#print").onclick = () => window.print();

/* ---------------- attack lab ---------------- */
let atkType = "humanise", atkSeed = 0;
segPick("#atk-lang", l => { atkLang = l; $("#atk-input").value = ""; $("#atk-out").hidden = true; initAttacks(); });
async function initAttacks() {
  try {
    const list = await api("/api/attacks?lang=" + atkLang);
    if (!list.some(a => a.key === atkType)) atkType = list[list.length - 1].key;
    $("#atk-type").innerHTML = list.map(a => `<button data-k="${a.key}" class="${a.key === atkType ? "on" : ""}">${esc(a.label)}</button>`).join("");
    $$("#atk-type button").forEach(b => b.onclick = () => { atkType = b.dataset.k; $$("#atk-type button").forEach(x => x.classList.toggle("on", x === b)); });
  } catch (e) { /* ignore */ }
}
$("#atk-sample").onclick = () => {
  if (!examples) return;
  const pool = examples.ai_samples[atkLang] || []; if (!pool.length) return; $("#atk-input").value = pool[Math.floor(Math.random() * pool.length)];
};
$("#atk-go").onclick = () => runAttack();
$("#atk-reroll").onclick = () => { atkSeed++; runAttack(); };
function diffHTML(a, b) {
  const A = a.split(/\s+/), B = b.split(/\s+/);
  return B.map((w, i) => (A[i] === w ? esc(w) : `<span class="chg">${esc(w)}</span>`)).join(" ");
}
async function runAttack() {
  const text = $("#atk-input").value.trim();
  if (!text) { toast("Paste some AI-written text, or click 'Use an AI example'."); return; }
  const btn = $("#atk-go"); busy(btn, true, "Comparing…");
  try {
    const r = await api("/api/attack", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text, attack: atkType, seed: atkSeed, alpha: curAlpha(), lang: atkLang})});
    $("#atk-out").hidden = false;
    $("#atk-orig").textContent = r.original;
    $("#atk-edit").innerHTML = diffHTML(r.original, r.edited);
    const cell = (p, lab) => `<span class="num-cell">${pct(p)}</span> <span class="tag ${lab}">${lab}</span>`;
    const lab = p => p >= 0.5 ? "AI" : "Human";
    let rows = `<tr><th>Detector</th><th>Original text</th><th>After edit</th></tr>`;
    if (r.baseline_before !== undefined) rows += `<tr><td>Word n-gram baseline</td><td>${cell(r.baseline_before, lab(r.baseline_before))}</td><td>${cell(r.baseline_after, lab(r.baseline_after))}</td></tr>`;
    rows += `<tr><td><b>HinglishGuard</b></td><td>${cell(r.before.p_ai, r.before.verdict)}</td><td>${cell(r.after.p_ai, r.after.verdict)}</td></tr>`;
    $("#atk-table").innerHTML = rows;
    const drop = r.before.p_ai - r.after.p_ai;
    $("#atk-note").textContent = drop > 0.2 ? `The edit lowered HinglishGuard's AI score by ${pct(drop)}. Try other examples: some edits do work, which is shown honestly on the Results page.`
      : `HinglishGuard's AI score changed by only ${pct(Math.abs(drop))}: the edit did not fool it.`;
  } catch (e) { toast(e.message); }
  finally { busy(btn, false); }
}

/* ---------------- batch ---------------- */
let batchFile = null;
const fileIn = $("#file"), drop = $("#drop");
fileIn.onchange = () => setFile(fileIn.files[0]);
["dragover", "dragenter"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => setFile(e.dataTransfer.files[0]));
function setFile(f) {
  if (!f) return;
  if (!/\.(txt|csv)$/i.test(f.name)) { toast("Please choose a .txt or .csv file."); return; }
  batchFile = f; $("#drop-label").textContent = `${f.name} (${(f.size / 1024).toFixed(1)} KB)`; $("#batch-go").disabled = false;
}
$("#batch-sample").onclick = () => {
  const rows = (examples?.batch_sample || []).map(t => csvCell(t)).join("\n");
  download("sample_hinglish_hindi_english.csv", "text\n" + rows, "text/csv");
};
$("#batch-go").onclick = async () => {
  if (!batchFile) return;
  const btn = $("#batch-go"); busy(btn, true, "Checking…");
  $("#batch-status").textContent = "This can take a few seconds per 100 texts.";
  try {
    const fd = new FormData(); fd.append("file", batchFile);
    const r = await api("/api/batch?alpha=" + curAlpha() + "&lang=" + pickLang, {method: "POST", body: fd});
    batchRows = r.rows;
    $("#batch-out").hidden = false;
    $("#batch-kpis").innerHTML = [[r.n, "Texts checked"], [r.summary.AI, "Likely AI"], [r.summary.Human, "Likely human"], [r.summary.Uncertain, "Uncertain"]]
      .map(([b, s]) => `<div class="kpi"><b>${b}</b><span>${s}</span></div>`).join("");
    $("#batch-table").innerHTML = `<tr><th>#</th><th>Text</th><th>Language</th><th>AI prob.</th><th>Verdict</th></tr>` +
      r.rows.map(x => `<tr><td>${x.id}</td><td>${esc(x.text.length > 120 ? x.text.slice(0, 120) + "…" : x.text)}${x.warning ? `<br><span class="muted small">⚠ ${esc(x.warning)}</span>` : ""}</td><td>${esc(x.language)}</td><td class="num-cell">${pct(x.p_ai)}</td><td><span class="tag ${x.verdict}">${x.verdict}</span></td></tr>`).join("");
    $("#batch-status").textContent = "";
  } catch (e) { toast(e.message); $("#batch-status").textContent = ""; }
  finally { busy(btn, false); }
};
$("#batch-dl").onclick = () => batchRows && download("hinglishguard_batch.csv", "id,text,language,verdict,ai_probability,cmi,hindi_share\n" +
  batchRows.map(x => [x.id, csvCell(x.text), x.language, x.verdict, x.p_ai, x.cmi, x.hindi_share].join(",")).join("\n"), "text/csv");

/* ---------------- results ---------------- */
function bars(el, items, {max = 100, ci = false, digits = 1} = {}) {
  const best = Math.max(...items.map(i => i.v));
  el.innerHTML = `<div class="bars">${items.map(i => {
    if (i.group) return `<div class="group-h">${esc(i.group)}</div>`;
    const ciHtml = ci && i.ci ? `<span class="bci" style="left:${100 * i.ci[0] / max}%;width:${100 * (i.ci[1] - i.ci[0]) / max}%"></span>` : "";
    return `<div class="brow"><span>${esc(i.k)}</span><div class="btrack"><div class="bfill ${i.v === best ? "best" : ""}" style="width:${100 * i.v / max}%"></div>${ciHtml}</div><span class="bval">${i.v.toFixed(digits)}</span></div>`;
  }).join("")}</div>`;
}
const ATK_NAMES = {normalise: "Lower-case, no punctuation", humanise: "Chat short forms (humaniser)", typos: "Random typos",
  misspell: "IndicDetect: misspellings", altspell: "IndicDetect: alternative spellings", synonym: "IndicDetect: synonym swaps", paraphrase: "IndicDetect: paraphrase (back-translation)"};
const STYLE_NAMES = {tweet: "Tweets", chat: "Chat messages", command: "Assistant requests"};
const INTRO = {
  hinglish: "Held-out Hinglish test set. Human text: real tweets, chats and voice-assistant requests. AI text: Llama-3.2-3B, Qwen2.5-3B and Gemma-3-4B with matched prompts.",
  en: "Held-out English test set. Human text: TweetEval tweets, DailyDialog chat and English assistant requests. AI text: the same three LLMs with the same matched prompts.",
  hi: "Held-out Hindi test set (IndicDetect official test documents, cut into 25–60-word passages). AI text: GPT-4.1, DeepSeek-V3 and Qwen-Plus.",
  router: "How well the automatic language detection picks the right detector."};
segPick("#res-lang", l => { resLang = l; loadResults(); });
async function loadResults() {
  $("#res-intro").textContent = INTRO[resLang];
  if (resLang === "router") {
    $("#res").hidden = true; $("#res-loading").hidden = true; $("#res-router").hidden = false;
    try {
      const R = metrics.router || (metrics.router = await api("/api/router"));
      $("#tbl-router").innerHTML = `<tr><th>Test set</th><th>Texts</th><th>Sent to Hinglish</th><th>Sent to Hindi</th><th>Sent to English</th><th>Correct</th></tr>` +
        R.sets.map(v => `<tr><td>${esc(v.name)}</td><td class="num-cell">${v.n}</td><td class="num-cell">${v.to.hinglish}</td><td class="num-cell">${v.to.hi}</td><td class="num-cell">${v.to.en}</td><td class="num-cell"><b>${v.acc}%</b></td></tr>`).join("") +
        `<tr><td><b>All clean sets</b></td><td class="num-cell">${R.n}</td><td></td><td></td><td></td><td class="num-cell"><b>${R.acc}%</b></td></tr>`;
    } catch (e) { $("#tbl-router").innerHTML = `<tr><td>Could not load: ${esc(e.message)}</td></tr>`; }
    return;
  }
  $("#res-router").hidden = true;
  let M = metrics[resLang];
  if (!M) {
    $("#res").hidden = true; $("#res-loading").hidden = false; $("#res-loading").textContent = "Loading results…";
    try { M = metrics[resLang] = await api("/api/metrics?lang=" + resLang); } catch (e) { $("#res-loading").textContent = "Could not load results: " + e.message; return; }
  }
  $("#res-loading").hidden = true; $("#res").hidden = false;
  const P = "HinglishGuard (proposed)", B = "Word n-gram LR (baseline)";
  const mp = M.main[P], mb = M.main[B];
  const hardest = Object.keys(M.attacks).reduce((w, a) => (M.attacks[a][B].ai_only.macro_f1 < (M.attacks[w]?.[B].ai_only.macro_f1 ?? 999) ? a : w), null);
  const hum = M.attacks[hardest]?.[P]?.ai_only?.macro_f1, humB = M.attacks[hardest]?.[B]?.ai_only?.macro_f1;
  $("#res-kpis").innerHTML = [
    [mp.macro_f1.toFixed(1), "Macro-F1 on clean test (baseline " + mb.macro_f1.toFixed(1) + ")"],
    [mp.auroc.toFixed(1), "AUROC (0–100)"],
    [mp.fpr_human.toFixed(1) + "%", "Humans wrongly flagged as AI"],
    [hum !== undefined ? hum.toFixed(1) : "–", `Macro-F1 under the hardest edit: ${ATK_NAMES[hardest] || hardest} (baseline ${(humB ?? 0).toFixed(1)})`],
  ].map(([b, s]) => `<div class="kpi"><b>${b}</b><span>${esc(s)}</span></div>`).join("");
  bars($("#chart-main"), Object.entries(M.main).map(([k, v]) => ({k, v: v.macro_f1, ci: v.macro_f1_ci95})), {ci: true});
  const atkItems = [];
  for (const [a, byModel] of Object.entries(M.attacks)) {
    atkItems.push({group: ATK_NAMES[a] || a});
    for (const m of [B, "Char n-gram LR", "Char+word n-grams (no augmentation)", "Binoculars (zero-shot)", "MuRIL (fine-tuned)", "HingBERT (fine-tuned)", P]) if (byModel[m]) atkItems.push({k: m, v: byModel[m].ai_only.macro_f1});
  }
  bars($("#chart-attacks"), atkItems);
  const un = Object.entries(M.unseen_gpt4 || {});
  $("#card-unseen").hidden = !un.length;
  if (un.length) {
    $("#unseen-title").textContent = "Unseen generator: " + (M.unseen_name || "GPT-4");
    $("#unseen-help").textContent = `AI text from ${M.unseen_name || "GPT-4"} (never used in training) vs. human text. AUROC.` + (M.lang === "en" ? " These are long question-answering texts, unlike the short casual training data, so every trained model falls close to chance here: an honest limit on domain transfer." : "");
    bars($("#chart-gpt"), un.map(([k, v]) => ({k, v: v.auroc})));
  }
  bars($("#chart-logo"), Object.entries(M.leave_one_generator_out).map(([k, v]) => ({k: "Without " + k, v: v.macro_f1})));
  bars($("#chart-style"), Object.entries(M.per_style).map(([k, v]) => ({k: STYLE_NAMES[k] || k, v: v.macro_f1})));
  $("#tbl-selective").innerHTML = `<tr><th>Allowed error α</th><th>Confidence needed</th><th>Labelled (coverage)</th><th>Error on labelled</th></tr>` +
    Object.entries(M.selective).map(([a, s]) => `<tr><td>${pct(+a, +a < 0.1 && +a * 100 % 1 ? 1 : 0)}</td><td class="num-cell">${s.tau > 1 ? "–" : pct(s.tau, 1)}</td><td class="num-cell">${s.coverage}%</td><td class="num-cell">${s.error_on_labelled}%</td></tr>`).join("");
  $("#tbl-features").innerHTML = `<tr><th>Feature</th><th>Human</th><th>AI</th></tr>` +
    Object.entries(M.feature_means).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num-cell">${v.human}</td><td class="num-cell">${v.ai}</td></tr>`).join("");
  const d = M.dataset;
  $("#dataset").innerHTML = `<table class="tbl"><tr><th>Part</th><th>Count</th></tr>` +
    Object.entries(d.human_sources).map(([k, v]) => `<tr><td>Human · ${esc(k)}</td><td class="num-cell">${v}</td></tr>`).join("") +
    Object.entries(d.ai_sources).map(([k, v]) => `<tr><td>AI · ${esc(k)}</td><td class="num-cell">${v}</td></tr>`).join("") +
    (d.unseen_gpt4 ? `<tr><td>Unseen ${esc(M.unseen_name || "GPT-4")} test (AI + human)</td><td class="num-cell">${d.unseen_gpt4}</td></tr>` : "") +
    `<tr><td>Train / val A / val B / test</td><td class="num-cell">${d.splits.train} / ${d.splits.valA} / ${d.splits.valB} / ${d.splits.test}</td></tr>` +
    `<tr><td>Average words (human / AI)</td><td class="num-cell">${d.avg_words.human} / ${d.avg_words.ai}</td></tr></table>`;
}

/* ---------------- boot ---------------- */
$("#alpha-label").textContent = ALPHAS[$("#alpha").value][1];
loadExamples(); initAttacks();
const h = location.hash.replace("#", "");
if (["detect", "attack", "batch", "results", "about"].includes(h)) showTab(h);
