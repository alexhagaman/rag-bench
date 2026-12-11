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
];

const EVAL_SET = [
  { query: "How does MLflow handle prompt and model versioning?", relevant: "mlflow-versioning" },
  { query: "Why combine BM25 and dense vectors with RRF?", relevant: "hybrid-rrf" },
  { query: "How do you shrink A/B test confidence intervals?", relevant: "cuped-ab" },
];

const els = {
  strategy: document.getElementById("strategy"),
  chunkSize: document.getElementById("chunk-size"),
  overlap: document.getElementById("overlap"),
  useDense: document.getElementById("use-dense"),
  query: document.getElementById("query-input"),
  alpha: document.getElementById("alpha"),
  alphaVal: document.getElementById("alpha-val"),
  runBtn: document.getElementById("run-btn"),
  scorecard: document.getElementById("scorecard"),
  chunkCount: document.getElementById("chunk-count"),
  chunksView: document.getElementById("chunks-view"),
  resultsView: document.getElementById("results-view"),
};

let chunks = [];
let bm25Search = null;
let chunkEmbeddings = null;

const escapeHtml = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function rrfFuse(bm25Ranked, denseRanked, alpha, k = 60) {
  const scores = new Map();
  bm25Ranked.forEach((r, idx) => scores.set(r.chunk.id, (1 - alpha) * (1 / (k + idx + 1))));
  denseRanked?.forEach((r, idx) => {
    const prev = scores.get(r.chunk.id) ?? 0;
    scores.set(r.chunk.id, prev + alpha * (1 / (k + idx + 1)));
  });
  return chunks
    .map((c) => ({ chunk: c, score: scores.get(c.id) ?? 0 }))
    .sort((a, b) => b.score - a.score);
}

async function rebuildIndex() {
  chunks = chunkCorpus(SAMPLE_CORPUS, {
    strategy: els.strategy.value,
    size: els.chunkSize.value,
    overlap: els.overlap.value,
  });
  bm25Search = buildBM25Index(chunks);
  chunkEmbeddings = null;

  els.chunkCount.textContent = String(chunks.length);
  els.chunksView.innerHTML = chunks.map((c) => {
    const head = escapeHtml(c.text.slice(0, c.overlapLen));
    const body = escapeHtml(c.text.slice(c.overlapLen));
    return `
      <div class="chunk-card">
        <div class="meta"><span>${escapeHtml(c.id)}</span><span>${c.text.length} chars · overlap ${c.overlapLen}</span></div>
        <div>${head ? `<span class="overlap">${head}</span>` : ""}${body}</div>
      </div>
    `;
  }).join("");

  await runSearch();
}

async function rankQuery(queryText) {
  if (!bm25Search) return [];
  const bm25 = bm25Search(queryText);
  if (!els.useDense.checked) return bm25;

  if (!chunkEmbeddings) chunkEmbeddings = await embedTexts(chunks.map((c) => c.text));
  const [qVec] = await embedTexts([queryText]);
  const dense = chunks
    .map((chunk, i) => ({ chunk, score: cosineSim(qVec, chunkEmbeddings[i]) }))
    .sort((a, b) => b.score - a.score);

  return rrfFuse(bm25, dense, Number(els.alpha.value));
}

async function runSearch() {
  els.alphaVal.textContent = els.alpha.value;
  els.runBtn.disabled = true;
  els.runBtn.textContent = "Searching…";

  try {
    const ranked = await rankQuery(els.query.value);

    els.resultsView.innerHTML = ranked.slice(0, 5).map((r, i) => `
      <div class="result-card">
        <div class="meta"><span>#${i + 1} · ${escapeHtml(r.chunk.id)}</span><span>score: ${r.score.toFixed(4)}</span></div>
        <div>${escapeHtml(r.chunk.text)}</div>
      </div>
    `).join("");

    let hitsAt3 = 0;
    let mrrSum = 0;
    for (const item of EVAL_SET) {
      const res = await rankQuery(item.query);
      const rank = res.findIndex((r) => r.chunk.doc_id === item.relevant);
      if (rank !== -1 && rank < 3) hitsAt3 += 1;
      if (rank !== -1) mrrSum += 1 / (rank + 1);
    }

    const recall3 = (hitsAt3 / EVAL_SET.length) * 100;
    const mrr = mrrSum / EVAL_SET.length;
    els.scorecard.innerHTML = `
      <span>Mode: <strong>${els.useDense.checked ? "Hybrid RRF (BM25 + Dense)" : "BM25 Sparse"}</strong></span>
      <span>Recall@3: <strong>${recall3.toFixed(0)}%</strong></span>
      <span>MRR: <strong>${mrr.toFixed(3)}</strong></span>
      <span>Chunks: <strong>${chunks.length}</strong></span>
    `;
  } catch (err) {
    els.resultsView.innerHTML = `<div class="result-card">Search error: ${escapeHtml(err.message || err)}</div>`;
  } finally {
    els.runBtn.disabled = false;
    els.runBtn.textContent = "Search";
  }
}

[els.strategy, els.chunkSize, els.overlap].forEach((el) => el.addEventListener("change", rebuildIndex));
els.useDense.addEventListener("change", runSearch);
els.alpha.addEventListener("input", runSearch);
els.query.addEventListener("keydown", (e) => {
  if (e.key === "Enter") runSearch();
});
els.runBtn.addEventListener("click", runSearch);

rebuildIndex();
