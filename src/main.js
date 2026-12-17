import { chunkCorpus } from "./chunker.js";
import { buildBM25Index } from "./bm25.js";
import { embedTexts, cosineSim } from "./embedder.js";

const SAMPLE_CORPUS = [
  {
    id: "mlflow-versioning",
    title: "MLflow Prompt & Model Versioning",
    text: "MLflow Model Registry tracks model lineage, stage transitions, and signature schemas. Teams pair prompt templates with git commit hashes and evaluation datasets to reproduce production GenAI runs deterministically.",
  },
  {
    id: "hybrid-rrf",
    title: "Hybrid Retrieval with Reciprocal Rank Fusion",
    text: "BM25 excels at exact identifiers, error codes, and rare domain terms, while dense embeddings capture semantic paraphrases. Reciprocal Rank Fusion combines both rankings using 1 / (k + rank) without requiring score calibration.",
  },
  {
    id: "cuped-ab",
    title: "Variance Reduction in Online Experiments",
    text: "CUPED uses pre-experiment user covariates to subtract predictable variance from post-exposure metrics. Lower variance shrinks confidence intervals and detects smaller treatment effects in fewer days.",
  },
  {
    id: "kv-cache",
    title: "KV-Cache & Grouped-Query Attention",
    text: "During autoregressive decoding, storing past key and value tensors avoids recomputing attention over earlier tokens. Grouped-Query Attention shares KV heads across query groups to dramatically reduce GPU memory.",
  },
  {
    id: "ece-calibration",
    title: "Confidence Calibration & ECE",
    text: "Expected Calibration Error measures the gap between a classifier's predicted confidence and empirical accuracy across bins. Temperature scaling rescales logits on a validation split to reduce overconfidence without changing rank order.",
  },
  {
    id: "prompt-injection",
    title: "Prompt Injection & Indirect Context Risks",
    text: "Untrusted text retrieved inside RAG chunks can contain hidden directives that override system rules. Defenses include delimiter separation, privilege-scoped tools, and deterministic input/output guardrails.",
  },
  {
    id: "trace-waterfall",
    title: "Agent Tracing & Latency Bottlenecks",
    text: "Multi-step agents spend most wall-clock time waiting on LLM generation and sequential tool calls. Span waterfalls isolate slow retrieval hops, retry loops, and runaway token growth across runs.",
  },
  {
    id: "quantization",
    title: "Weight Quantization Tradeoffs",
    text: "Compressing model weights from FP16 to INT8 or INT4 lowers VRAM footprint and boosts memory-bandwidth-bound decode speed, though aggressive quantization can degrade reasoning on subtle edge cases.",
  },
];

const EVAL_SET = [
  { label: "Exact: MLflow versioning", query: "How does MLflow handle prompt and model versioning?", relevant: "mlflow-versioning" },
  { label: "Paraphrase: prevent silent drift", query: "How do teams avoid silent drift and reproduce old LLM prompts?", relevant: "mlflow-versioning" },
  { label: "Exact: BM25 + RRF", query: "Why combine BM25 and dense vectors with RRF?", relevant: "hybrid-rrf" },
  { label: "Paraphrase: shrink GPU memory", query: "How can I fit longer context windows into limited GPU RAM?", relevant: "kv-cache" },
  { label: "Paraphrase: overconfident scores", query: "My model outputs 95% probability when it is often wrong", relevant: "ece-calibration" },
  { label: "Paraphrase: untrusted docs", query: "Malicious instructions embedded inside retrieved PDFs", relevant: "prompt-injection" },
];

const els = {
  corpusInput: document.getElementById("corpus-input"),
  corpusEditor: document.getElementById("corpus-editor"),
  applyCorpusBtn: document.getElementById("apply-corpus-btn"),
  resetCorpusBtn: document.getElementById("reset-corpus-btn"),
  strategy: document.getElementById("strategy"),
  chunkSize: document.getElementById("chunk-size"),
  overlap: document.getElementById("overlap"),
  useDense: document.getElementById("use-dense"),
  query: document.getElementById("query-input"),
  chips: document.getElementById("query-chips"),
  alpha: document.getElementById("alpha"),
  alphaVal: document.getElementById("alpha-val"),
  runBtn: document.getElementById("run-btn"),
  scorecard: document.getElementById("scorecard"),
  chunkCount: document.getElementById("chunk-count"),
  chunksView: document.getElementById("chunks-view"),
  sweepView: document.getElementById("sweep-view"),
  bm25View: document.getElementById("bm25-view"),
  hybridView: document.getElementById("hybrid-view"),
  denseStatus: document.getElementById("dense-status"),
};

let activeCorpus = SAMPLE_CORPUS;
let isCustomCorpus = false;
let chunks = [];
let bm25Search = null;
let chunkEmbeddings = null;

const DOC_COLORS = ["#6495ED", "#00BCD4", "#7FFFD4", "#FF00FF", "#FF6633", "#FFCD33", "#D8FF00", "#4E6AAA"];
let selectedChunkId = null;
let lastRanks = new Map(); // chunk.id -> { rank, label }

const escapeHtml = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function highlightTerms(text, query) {
  const terms = query.toLowerCase().split(/\s+/).filter((t) => t.length > 2);
  let html = escapeHtml(text);
  for (const term of new Set(terms)) {
    const safe = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    html = html.replace(new RegExp(`(${safe})`, "gi"), '<mark class="match">$1</mark>');
  }
  return html;
}

function parseCorpusText(text, filename = "custom.md") {
  const trimmed = text.trim();
  if (!trimmed) return SAMPLE_CORPUS;
  if (filename.endsWith(".json")) {
    const parsed = JSON.parse(trimmed);
    const arr = Array.isArray(parsed) ? parsed : [parsed];
    return arr.map((d, i) => ({
      id: String(d.id ?? `doc-${i + 1}`),
      title: String(d.title ?? `Document ${i + 1}`),
      text: String(d.text ?? JSON.stringify(d)),
    }));
  }
  const sections = trimmed.split(/\n(?=#{1,2}\s+)/).filter(Boolean);
  return sections.map((sec, i) => {
    const first = sec.split("\n")[0].replace(/^#+\s*/, "").trim();
    return { id: `doc-${i + 1}`, title: first.slice(0, 50) || `Document ${i + 1}`, text: sec.trim() };
  });
}

function rrfFuse(bm25Ranked, denseRanked, alpha, k = 60) {
  const scores = new Map();
  bm25Ranked.forEach((r, idx) => scores.set(r.chunk.id, (1 - alpha) * (1 / (k + idx + 1))));
  denseRanked.forEach((r, idx) => {
    scores.set(r.chunk.id, (scores.get(r.chunk.id) ?? 0) + alpha * (1 / (k + idx + 1)));
  });
  return chunks
    .map((c) => ({ chunk: c, score: scores.get(c.id) ?? 0 }))
    .sort((a, b) => b.score - a.score);
}

function renderChips() {
  els.chips.innerHTML = EVAL_SET.map(
    (item, idx) => `<button type="button" class="chip${els.query.value === item.query ? " active" : ""}" data-idx="${idx}">${escapeHtml(item.label)}</button>`
  ).join("");
  els.chips.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.query.value = EVAL_SET[Number(btn.dataset.idx)].query;
      renderChips();
      runSearch();
    });
  });
}

function renderSweepSvg() {
  if (isCustomCorpus) {
    els.sweepView.innerHTML = `<p class="muted">Chunk-size sweep runs against the built-in 8-doc eval set.</p>`;
    return;
  }
  const sizes = [90, 150, 220, 360];
  const currentSize = Number(els.chunkSize.value);
  const results = sizes.map((sz) => {
    const ov = Math.min(Number(els.overlap.value), Math.max(0, sz - 20));
    const c = chunkCorpus(activeCorpus, { strategy: els.strategy.value, size: sz, overlap: ov });
    const search = buildBM25Index(c);
    let mrrSum = 0;
    for (const item of EVAL_SET) {
      const rank = search(item.query).findIndex((r) => r.chunk.doc_id === item.relevant);
      if (rank !== -1) mrrSum += 1 / (rank + 1);
    }
    return { size: sz, mrr: mrrSum / EVAL_SET.length, count: c.length };
  });

  const w = 380, h = 155, pad = 28;
  const barW = (w - 2 * pad) / results.length;
  const bars = results.map((r, i) => {
    const bh = r.mrr * (h - 2 * pad);
    const x = pad + i * barW + 12;
    const y = h - pad - bh;
    const fill = Math.abs(r.size - currentSize) < 35 ? "#7FFFD4" : "#6495ED";
    const cx = (x + (barW - 24) / 2).toFixed(1);
    return `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 24).toFixed(1)}" height="${Math.max(bh, 2).toFixed(1)}" rx="3" fill="${fill}" />
      <text x="${cx}" y="${Math.max(y - 5, 12).toFixed(1)}" text-anchor="middle" fill="#FFFFFF" font-size="10">${r.mrr.toFixed(2)}</text>
      <text x="${cx}" y="${h - 10}" text-anchor="middle" fill="#C4C7C5" font-size="10">${r.size}ch (${r.count})</text>
    `;
  }).join("");

  els.sweepView.innerHTML = `<svg viewBox="0 0 ${w} ${h}" aria-label="Chunk size MRR sweep">${bars}</svg>`;
}

function renderCorpusMap(queryText = "") {
  const byDoc = new Map();
  for (const c of chunks) {
    if (!byDoc.has(c.doc_id)) byDoc.set(c.doc_id, { title: c.title, items: [] });
    byDoc.get(c.doc_id).items.push(c);
  }

  let docIdx = 0;
  els.chunksView.innerHTML = Array.from(byDoc.entries()).map(([docId, group]) => {
    const color = DOC_COLORS[docIdx++ % DOC_COLORS.length];
    const totalChars = group.items.reduce((s, c) => s + c.text.length, 0) || 1;
    const selected = group.items.find((c) => c.id === selectedChunkId);
    const selPos = selected ? group.items.indexOf(selected) + 1 : 0;

    const segsHtml = group.items.map((c, i) => {
      const flex = Math.max(c.text.length, 30);
      const ovPct = c.text.length ? Math.min(100, (c.overlapLen / c.text.length) * 100) : 0;
      const hit = lastRanks.get(c.id);
      const label = hit ? `#${hit.rank}` : `C${i + 1}`;
      const cls = `seg${hit ? " hit" : ""}${c.id === selectedChunkId ? " active" : ""}`;
      return `
        <button type="button" class="${cls}" style="flex:${flex}" data-chunk="${escapeHtml(c.id)}"
                title="${escapeHtml(group.title)} — Chunk ${i + 1} of ${group.items.length} (${c.text.length} chars, ${c.overlapLen} overlap)">
          ${ovPct > 0 ? `<span class="seg-overlap" style="width:${ovPct.toFixed(1)}%"></span>` : ""}
          <span class="seg-label">${label}</span>
        </button>
      `;
    }).join("");

    const detailHtml = selected
      ? `
        <div class="doc-detail">
          <div>${selected.overlapLen > 0 ? `<span class="overlap">${highlightTerms(selected.text.slice(0, selected.overlapLen), queryText)}</span>` : ""}${highlightTerms(selected.text.slice(selected.overlapLen), queryText)}</div>
          <div class="doc-detail-foot">Chunk ${selPos} of ${group.items.length} · ${selected.text.length} chars · ${selected.overlapLen}-char overlap</div>
        </div>
      `
      : "";

    return `
      <div class="doc-row" style="--doc-color:${color}" data-doc="${escapeHtml(docId)}">
        <div class="doc-head">
          <span class="doc-title" title="${escapeHtml(group.title)}">${escapeHtml(group.title)}</span>
          <span class="doc-meta">${group.items.length} chunk${group.items.length === 1 ? "" : "s"} · ${totalChars} ch</span>
        </div>
        <div class="doc-strip">${segsHtml}</div>
        ${detailHtml}
      </div>
    `;
  }).join("");

  els.chunksView.querySelectorAll(".seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.chunk;
      selectedChunkId = selectedChunkId === id ? null : id;
      renderCorpusMap(els.query.value.trim());
    });
  });
}

function formatChunkTitle(chunk) {
  const siblings = chunks.filter((c) => c.doc_id === chunk.doc_id);
  const pos = siblings.findIndex((c) => c.id === chunk.id) + 1;
  return `${chunk.title} · Chunk ${pos}/${siblings.length}`;
}

function setDenseStatus(label, cls = "") {
  els.denseStatus.textContent = label;
  els.denseStatus.className = `status-pill ${cls}`.trim();
}

async function rebuildIndex() {
  chunks = chunkCorpus(activeCorpus, {
    strategy: els.strategy.value,
    size: els.chunkSize.value,
    overlap: els.overlap.value,
  });
  bm25Search = buildBM25Index(chunks);
  chunkEmbeddings = null;

  els.chunkCount.textContent = String(chunks.length);
  selectedChunkId = null;
  renderCorpusMap(els.query.value.trim());

  renderSweepSvg();
  await runSearch();
}

async function runSearch() {
  const t0 = performance.now();
  const queryText = els.query.value.trim();
  const alpha = Number(els.alpha.value);
  els.alphaVal.textContent = alpha.toFixed(1);
  els.runBtn.disabled = true;

  try {
    const bm25All = bm25Search ? bm25Search(queryText) : [];
    const bm25Rank = new Map(bm25All.map((r, i) => [r.chunk.id, i + 1]));
    const bm25Hits = bm25All.filter((r) => r.score > 0);

    els.bm25View.innerHTML = bm25Hits.length === 0
      ? `<p class="muted">No exact BM25 keyword matches. Toggle <strong>WebGPU Dense</strong> to test semantic retrieval.</p>`
      : bm25Hits.slice(0, 4).map((r, i) => `
          <div class="result-card bm25">
            <div class="meta"><span>#${i + 1} · ${escapeHtml(formatChunkTitle(r.chunk))}</span><span>bm25: ${r.score.toFixed(2)}</span></div>
            <div>${highlightTerms(r.chunk.text, queryText)}</div>
          </div>
        `).join("");

    let evalHtml = `<span>Corpus: <strong>Custom (${activeCorpus.length} docs)</strong></span>`;
    let fused = null;

    if (els.useDense.checked) {
      if (!chunkEmbeddings) {
        setDenseStatus("loading model…", "loading");
        chunkEmbeddings = await embedTexts(chunks.map((c) => c.text));
      }
      setDenseStatus("ready", "ready");
      const [qVec] = await embedTexts([queryText]);
      const dense = chunks
        .map((chunk, i) => ({ chunk, score: cosineSim(qVec, chunkEmbeddings[i]) }))
        .sort((a, b) => b.score - a.score);
      const denseRank = new Map(dense.map((r, i) => [r.chunk.id, i + 1]));
      fused = rrfFuse(bm25All, dense, alpha);

      els.hybridView.innerHTML = fused.slice(0, 4).map((r, i) => {
        const bRank = bm25Rank.get(r.chunk.id);
        const dRank = denseRank.get(r.chunk.id);
        const diff = bRank - (i + 1);
        const badge = diff > 0
          ? `<span class="shift-up">+${diff}</span>`
          : diff < 0 ? `<span class="shift-down">${diff}</span>` : `<span>=</span>`;
        return `
          <div class="result-card hybrid">
            <div class="meta"><span>#${i + 1} ${badge} · ${escapeHtml(formatChunkTitle(r.chunk))}</span><span>B#${bRank} → D#${dRank}</span></div>
            <div>${highlightTerms(r.chunk.text, queryText)}</div>
          </div>
        `;
      }).join("");
    } else {
      setDenseStatus("off");
      els.hybridView.innerHTML = `<p class="muted">Enable <strong>WebGPU Dense</strong> to download the 23MB MiniLM embedder and compare BM25 vs. Hybrid RRF side by side.</p>`;
    }

    lastRanks = new Map();
    const activeList = els.useDense.checked && fused ? fused : bm25Hits;
    activeList.slice(0, 4).forEach((r, i) => lastRanks.set(r.chunk.id, { rank: i + 1 }));
    renderCorpusMap(queryText);

    if (!isCustomCorpus) {
      let hits3 = 0;
      let mrrSum = 0;
      for (const item of EVAL_SET) {
        const rank = bm25Search(item.query).findIndex((r) => r.chunk.doc_id === item.relevant);
        if (rank !== -1 && rank < 3) hits3 += 1;
        if (rank !== -1) mrrSum += 1 / (rank + 1);
      }
      evalHtml = `<span>BM25 Recall@3: <strong>${((hits3 / EVAL_SET.length) * 100).toFixed(0)}%</strong></span><span>BM25 MRR: <strong>${(mrrSum / EVAL_SET.length).toFixed(3)}</strong></span>`;
    }

    const elapsed = (performance.now() - t0).toFixed(1);
    els.scorecard.innerHTML = `
      <span>Mode: <strong>${els.useDense.checked ? "BM25 vs. Hybrid RRF" : "BM25 Sparse"}</strong></span>
      ${evalHtml}
      <span>Chunks: <strong>${chunks.length}</strong></span>
      <span>Latency: <strong>${elapsed} ms</strong></span>
    `;
  } catch (err) {
    setDenseStatus("error");
    els.hybridView.innerHTML = `<p class="muted">Search error: ${escapeHtml(err.message || err)}</p>`;
  } finally {
    els.runBtn.disabled = false;
  }
}

els.applyCorpusBtn.addEventListener("click", async () => {
  if (!els.corpusEditor.value.trim()) return;
  activeCorpus = parseCorpusText(els.corpusEditor.value, "paste.md");
  isCustomCorpus = true;
  await rebuildIndex();
});
els.resetCorpusBtn.addEventListener("click", async () => {
  activeCorpus = SAMPLE_CORPUS;
  isCustomCorpus = false;
  els.corpusEditor.value = "";
  await rebuildIndex();
});
els.corpusInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  activeCorpus = parseCorpusText(await file.text(), file.name);
  isCustomCorpus = true;
  await rebuildIndex();
});

[els.strategy, els.chunkSize, els.overlap].forEach((el) => el.addEventListener("change", rebuildIndex));
els.useDense.addEventListener("change", runSearch);
els.alpha.addEventListener("input", runSearch);
els.runBtn.addEventListener("click", runSearch);
els.query.addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });

window.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dragover"); });
window.addEventListener("dragleave", () => document.body.classList.remove("dragover"));
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  document.body.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  activeCorpus = parseCorpusText(await file.text(), file.name);
  isCustomCorpus = true;
  await rebuildIndex();
});

els.query.value = EVAL_SET[1].query; // starts on paraphrase query to showcase BM25 vs. Dense immediately
renderChips();
rebuildIndex();
