let extractorPromise = null;

async function getExtractor() {
  if (!extractorPromise) {
    const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2");
    const device = "gpu" in navigator ? "webgpu" : "wasm";
    extractorPromise = pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { device });
  }
  return extractorPromise;
}

export async function embedTexts(texts) {
  const extractor = await getExtractor();
  const out = await extractor(texts, { pooling: "mean", normalize: true });
  return out.tolist();
}

export function cosineSim(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}
