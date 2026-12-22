import type * as ORT from "onnxruntime-web";
type Config = {
  byte_length: number;
  ngram_length: number;
  buckets: number;
  dilations: number[];
  context_radius: number;
  max_tokens: number;
};
type Model = {
  config: Config;
  labels: string[];
  start: number[];
  end: number[];
  transitions: number[][];
};
type Unicode = {
  fold: Record<string, string>;
  word: number[][];
  space: number[][];
};
type Token = { start: number; end: number };
const encoder = new TextEncoder();

function charset(ranges: number[][]) {
  const escape = (n: number) => "\\u{" + n.toString(16) + "}";
  return ranges.map(([a, b]) => escape(a) + "-" + escape(b)).join("");
}

function tokenize(chars: string[], unicode: Unicode) {
  const word = charset(unicode.word);
  const re = new RegExp(
    "[" + word + "]+|[^" + word + charset(unicode.space) + "]",
    "gu",
  );
  const tokens: Token[] = [];
  let pos = 0,
    offset = 0;
  for (const m of chars.join("").matchAll(re)) {
    while (offset < m.index!) offset += chars[pos++].length;
    const start = pos;
    pos += [...m[0]].length;
    offset += m[0].length;
    tokens.push({ start, end: pos });
  }
  return tokens;
}

function features(
  chars: string[],
  tokens: Token[],
  cfg: Config,
  table: Unicode,
) {
  const { byte_length: b, ngram_length: g, buckets } = cfg;
  const bytes = new BigInt64Array(tokens.length * b),
    grams = new BigInt64Array(tokens.length * g);
  tokens.forEach(({ start, end }, i) => {
    const word = chars.slice(start, end);
    encoder
      .encode(word.join(""))
      .subarray(0, b)
      .forEach((v, j) => (bytes[i * b + j] = BigInt(v + 1)));
    const surface = [
      "^",
      ...word.flatMap((c) => [...(table.fold[c] ?? c)]),
      "$",
    ];
    let parts = [surface.join("")];
    for (const n of [2, 3, 4])
      for (let j = 0; j <= surface.length - n; j++)
        parts.push(surface.slice(j, j + n).join(""));
    const half = Math.floor(g / 2);
    if (parts.length > g)
      parts = parts.slice(0, half).concat(parts.slice(half - g));
    parts.forEach((p, j) => {
      let h = 2166136261;
      for (const v of encoder.encode(p)) h = Math.imul(h ^ v, 16777619) >>> 0;
      grams[i * g + j] = BigInt(1 + (h % (buckets - 1)));
    });
  });
  return { bytes, grams };
}

// Apply the same BIO constraints and first-maximum tie breaking as Python.
function decode(rows: Float32Array[], m: Model) {
  const { labels, start, end, transitions } = m;
  let scores = labels.map((l, i) =>
    l.startsWith("I-") ? -Infinity : Math.fround(start[i] + rows[0][i]),
  );
  const back: Uint8Array[] = [];
  for (const row of rows.slice(1)) {
    const prev = new Uint8Array(labels.length);
    scores = labels.map((label, j) => {
      let best = -Infinity;
      for (let k = 0; k < labels.length; k++) {
        if (label.startsWith("I-") && k !== j && k !== j - 1) continue;
        const value = Math.fround(scores[k] + transitions[k][j]);
        if (value > best) {
          best = value;
          prev[j] = k;
        }
      }
      return Math.fround(best + row[j]);
    });
    back.push(prev);
  }
  scores = scores.map((s, i) => Math.fround(s + end[i]));
  let id = scores.indexOf(Math.max(...scores));
  const path = [labels[id]];
  for (const prev of back.reverse()) {
    id = prev[id];
    path.push(labels[id]);
  }
  return path.reverse();
}

async function json<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw Error("Asset unavailable");
  return response.json();
}
async function load(root: string, name: string) {
  const ort: typeof ORT = await import(
    /* @vite-ignore */ root + "ort.wasm.min.mjs"
  );
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = root;
  const [session, meta, unicode] = await Promise.all([
    ort.InferenceSession.create(root + name + ".onnx", {
      executionProviders: ["wasm"],
    }),
    json<Model>(root + name + ".json"),
    json<Unicode>(root + "unicode.json"),
  ]);
  return { session, meta, unicode, ort };
}
const sessions = new Map<string, ReturnType<typeof load>>();
async function analyze(root: string, name: string, text: string) {
  if (!sessions.has(name)) sessions.set(name, load(root, name));
  const { session, meta, unicode, ort } = await sessions.get(name)!;
  const now = performance.now();
  const chars = [...text],
    tokens = tokenize(chars, unicode);
  const cfg = meta.config,
    width = meta.labels.length;
  const radius = cfg.dilations.reduce((a, b) => a + b, cfg.context_radius);
  const step = cfg.max_tokens - 2 * radius;
  if (step <= 0) throw Error("Invalid window");
  const rows: Float32Array[] = [];
  for (let a = 0; a < tokens.length; a += step) {
    const left = Math.max(0, a - radius),
      stop = Math.min(a + step, tokens.length);
    const chunk = tokens.slice(left, stop + radius),
      n = chunk.length;
    const { bytes, grams } = features(chars, chunk, cfg, unicode);
    const output = await session.run({
      byte_ids: new ort.Tensor("int64", bytes, [1, n, cfg.byte_length]),
      ngram_ids: new ort.Tensor("int64", grams, [1, n, cfg.ngram_length]),
      mask: new ort.Tensor("bool", new Uint8Array(n).fill(1), [1, n]),
    });
    const data = output.logits.data as Float32Array;
    for (let j = a - left; j < stop - left; j++)
      rows.push(data.subarray(j * width, (j + 1) * width));
  }
  const entities: (Token & { type: string })[] = [];
  if (rows.length)
    decode(rows, meta).forEach((tag, i) => {
      if (tag.startsWith("B-"))
        entities.push({ ...tokens[i], type: tag.slice(2) });
      if (tag.startsWith("I-")) entities.at(-1)!.end = tokens[i].end;
    });
  return { entities, ms: performance.now() - now };
}

self.onmessage = async ({ data: { root, name, text, id } }) => {
  try {
    self.postMessage({ id, ...(await analyze(root, name, text)) });
  } catch (error) {
    console.error(error);
    sessions.delete(name);
    self.postMessage({ id, error: true });
  }
};
