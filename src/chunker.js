export function chunkCorpus(docs, opts) {
  const chunks = [];
  for (const doc of docs) {
    const pieces = chunkText(doc.text, opts);
    pieces.forEach((p, idx) => {
      chunks.push({
        id: `${doc.id}#c${idx}`,
        doc_id: doc.id,
        title: doc.title,
        text: p.text,
        overlapLen: p.overlapLen,
      });
    });
  }
  return chunks;
}

export function chunkText(text, { strategy = "recursive", size = 220, overlap = 40 } = {}) {
  const safeSize = Math.max(40, Number(size));
  const safeOverlap = Math.min(Math.max(0, Number(overlap)), safeSize - 10);

  if (strategy === "fixed") {
    const out = [];
    const step = safeSize - safeOverlap;
    for (let i = 0; i < text.length; i += step) {
      const slice = text.slice(i, i + safeSize);
      out.push({ text: slice, overlapLen: i === 0 ? 0 : Math.min(safeOverlap, slice.length) });
      if (i + safeSize >= text.length) break;
    }
    return out;
  }

  const units = strategy === "sentence"
    ? text.match(/[^.!?]+[.!?]+|\S+/g) ?? [text]
    : text.split(/\n\n+|(?<=[.!?])\s+/);

  const out = [];
  let buf = "";
  let prevTail = "";

  for (const unit of units) {
    const candidate = buf ? `${buf} ${unit}` : unit;
    if (candidate.length > safeSize && buf) {
      out.push({ text: buf, overlapLen: prevTail.length });
      prevTail = safeOverlap > 0 ? buf.slice(-safeOverlap).trimStart() : "";
      buf = prevTail ? `${prevTail} ${unit}` : unit;
    } else {
      buf = candidate;
    }
  }
  if (buf) out.push({ text: buf, overlapLen: prevTail.length });
  return out;
}
