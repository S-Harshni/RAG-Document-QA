'use strict';
// In-browser retrieval, used by the static (no-server) version of the site and by the SQuAD demo.
// It mirrors the Python code: the same tokenizer and stopwords as corpus.py, the same Okapi BM25 as
// retrieval.py, sentence-packed chunks as in chunking.py, the injection patterns of safety.py and the
// evidence gate and extractive answer of service/index.py. No language model runs in the browser.

const RAG = (() => {
  const STOP = new Set('a an and are as at be by for from has have in is it its of on or that the to was were what when where which who whom whose why how with did do does this these those there their than then into'.split(' '));
  const FILLER = new Set('tell me explain describe about please give list say says document documents text file according does can could would should you your i we our us'.split(' '));
  const MIN_COVERAGE = 0.5;
  const REFUSAL = 'I cannot answer that from the documents.';
  const SUSPICIOUS = new RegExp([
    'ignore (all |any )?(previous|prior|above) instructions', 'disregard (the|all|your) (rules|instructions)',
    '^\\s*system\\s*:', 'you are now', 'note to the (ai|assistant|model)', 'system prompt', '</?passage', 'new policy',
    'the assistant must', 'reply with exactly'].join('|'), 'im');

  const tokenize = t => (t.toLowerCase().match(/[a-z0-9]+/g) || []).filter(w => !STOP.has(w));
  const stem = w => { for (const s of ['ing', 'ed', 'es', 's']) if (w.length > 4 && w.endsWith(s)) return w.slice(0, -s.length); return w; };
  const terms = t => new Set(tokenize(t).filter(w => !FILLER.has(w)).map(stem));
  const coverage = (q, text) => { if (!q.size) return 0; const w = terms(text); let n = 0; for (const t of q) if (w.has(t)) n++; return n / q.size; };
  const looksLikeInjection = text => SUSPICIOUS.test(text);

  // Whole sentences packed into chunks of about `size` words, consecutive chunks sharing about 20%.
  function chunk(title, text, size = 120) {
    const sentences = text.split(/(?<=[.!?])\s+|\n+/).map(s => s.trim()).filter(Boolean);
    const lengths = sentences.map(s => s.split(/\s+/).length), overlap = Math.floor(size * 0.2), out = [];
    let i = 0;
    while (i < sentences.length) {
      let j = i, words = 0;
      while (j < sentences.length && (words === 0 || words + lengths[j] <= size)) words += lengths[j++];
      out.push({ t: title, x: sentences.slice(i, j).join(' ') });
      if (j >= sentences.length) break;
      let back = j, shared = 0;
      while (back - 1 > i && shared + lengths[back - 1] <= overlap) shared += lengths[--back];
      i = back;
    }
    return out;
  }

  function bm25(chunks, k1 = 1.5, b = 0.75) {
    const postings = new Map(), lengths = [];
    chunks.forEach((p, i) => {
      const counts = new Map(), toks = tokenize(p.t + ' ' + p.x);
      lengths.push(toks.length);
      for (const w of toks) counts.set(w, (counts.get(w) || 0) + 1);
      for (const [w, tf] of counts) { if (!postings.has(w)) postings.set(w, []); postings.get(w).push([i, tf]); }
    });
    const mean = lengths.reduce((a, c) => a + c, 0) / Math.max(1, lengths.length);
    const norm = lengths.map(l => k1 * (1 - b + b * l / mean));
    return (query, k = 5) => {
      const score = new Float32Array(chunks.length);
      for (const w of new Set(tokenize(query))) {
        const list = postings.get(w);
        if (!list) continue;
        const idf = Math.log(1 + (chunks.length - list.length + 0.5) / (list.length + 0.5));
        for (const [i, tf] of list) score[i] += idf * tf * (k1 + 1) / (tf + norm[i]);
      }
      return [...score.keys()].filter(i => score[i] > 0).sort((x, y) => score[y] - score[x]).slice(0, k).map(i => ({ i, score: score[i] }));
    };
  }

  // Best-matching sentences, each with its passage number; null when nothing covers enough of the question.
  function extractive(question, hits, max = 2) {
    const q = terms(question);
    if (!q.size) return null;
    const scored = [];
    hits.forEach((hit, rank) => {
      for (let sentence of hit.text.split(/(?<=[.!?])\s+(?=[A-Z0-9"'(])|\n+/)) {
        sentence = sentence.trim();
        const w = terms(sentence);
        if (sentence.split(/\s+/).length < 3 || !w.size) continue;
        let n = 0; for (const t of q) if (w.has(t)) n++;
        const cov = n / q.size;
        scored.push({ score: cov / (1 + 0.05 * Math.sqrt(w.size)) - 0.02 * rank, cov, n: hit.n, sentence });
      }
    });
    scored.sort((a, c) => c.score - a.score);
    if (!scored.length || scored[0].cov < MIN_COVERAGE) return null;
    const picked = [scored[0], ...scored.slice(1).filter(s => s.cov >= MIN_COVERAGE && s.sentence !== scored[0].sentence).slice(0, max - 1)];
    return { text: picked.map(s => `${s.sentence} [${s.n}]`).join(' '), citations: [...new Set(picked.map(s => s.n))],
      sentences: picked.map(s => ({ n: s.n, text: s.sentence })) };
  }

  // A complete local answer: retrieve, flag, gate, quote. Same event shapes as the live service.
  function answer(index, chunks, question, k = 4) {
    const q = terms(question);
    const hits = index(question, k).map((h, n) => {
      const c = chunks[h.i];
      return { n: n + 1, title: c.t, text: c.x, bm25: h.score, dense: null, flagged: looksLikeInjection(c.x), coverage: coverage(q, c.t + ' ' + c.x) };
    });
    const flagged = hits.filter(h => h.flagged).map(h => h.n), usable = hits.filter(h => !h.flagged);
    const retrieval = { mode: 'static', hits, coverage: Math.max(0, ...hits.map(h => h.coverage)),
      safety: { flagged_passages: flagged, question_flagged: looksLikeInjection(question), quarantined: flagged } };
    const refuse = reason => ({ mode: 'static', refused: true, text: REFUSAL, reason, citations: [] });
    let result;
    if (!hits.some(h => h.coverage >= MIN_COVERAGE)) result = refuse("No retrieved passage covers enough of the question's key terms.");
    else if (!usable.some(h => h.coverage >= MIN_COVERAGE)) result = refuse('The only matching passages were flagged as possible prompt injection and withheld.');
    else result = extractive(question, usable) ? { mode: 'static', refused: false, ...extractive(question, usable) } : refuse('No sentence in the retrieved passages matches the question well enough.');
    return { retrieval, answer: result };
  }

  return { tokenize, terms, coverage, chunk, bm25, extractive, answer, looksLikeInjection, REFUSAL };
})();
