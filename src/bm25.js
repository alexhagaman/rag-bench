const STOP = new Set(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "with"]);

export function tokenize(text) {
  return text.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter((t) => t && !STOP.has(t));
}

export function buildBM25Index(chunks, { k1 = 1.5, b = 0.75 } = {}) {
  const docs = chunks.map((c) => tokenize(c.text));
  const N = Math.max(docs.length, 1);
  const avgdl = docs.reduce((s, d) => s + d.length, 0) / N || 1;
  const df = new Map();

  for (const tokens of docs) {
    for (const term of new Set(tokens)) {
      df.set(term, (df.get(term) ?? 0) + 1);
    }
  }

  return function search(query) {
    const qTerms = tokenize(query);
    return chunks.map((chunk, i) => {
      const tokens = docs[i];
      const dl = tokens.length || 1;
      const tf = new Map();
      for (const t of tokens) tf.set(t, (tf.get(t) ?? 0) + 1);

      let score = 0;
      for (const term of qTerms) {
        const n = df.get(term) ?? 0;
        if (!n) continue;
        const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
        const freq = tf.get(term) ?? 0;
        score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (dl / avgdl))));
      }
      return { chunk, score };
    }).sort((a, b) => b.score - a.score);
  };
}
