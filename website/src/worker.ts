// Runs the classifier in a Web Worker so the page never freezes while the
// model downloads or thinks. The model is fetched once, then cached by the
// browser (Cache Storage), so later visits load in about a second.
import { env, pipeline, type TextClassificationPipeline } from "@huggingface/transformers";
// onnxruntime's WebAssembly runtime, served with the site instead of from a CDN
import ortWasm from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm?url";
import ortMjs from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs?url";

const MODEL_ID = import.meta.env.VITE_MODEL_ID || "felixstuart/megablunders";

// VITE_LOCAL_MODEL=1 serves the model from public/models/<MODEL_ID>/ instead
// of the Hugging Face Hub (for testing a model before uploading it). The site
// stands in for the Hub, because transformers.js only checks which files a
// model has (e.g. tokenizer.json) on a Hub-like server.
if (import.meta.env.VITE_LOCAL_MODEL) {
  env.allowLocalModels = false;
  // relative to this worker's file (src/ in development, assets/ in a build), so the
  // site also works when it is served from a sub-folder
  env.remoteHost = new URL("../models/", import.meta.url).href;
  env.remotePathTemplate = "{model}/";
}

// VITE_MODEL_AS_TEXT=1 reads each .onnx file as base64 text instead, for hosts that refuse
// to serve .onnx files or large files, such as a Claude artifact: from <name>.onnx.b64.0.txt,
// <name>.onnx.b64.1.txt, ... (each part decodes on its own), or from one <name>.onnx.b64.txt
if (import.meta.env.VITE_MODEL_AS_TEXT) {
  const plainFetch = env.fetch;
  const decode = (text: string) => Uint8Array.from(atob(text.trim()), (c) => c.charCodeAt(0));
  env.fetch = async (input: string | URL, init?: RequestInit) => {
    const url = String(input);
    if (!url.split("?")[0].endsWith(".onnx")) return plainFetch(input, init);
    // a size check before the download (used only for the progress bar): skip it rather than fetch every part twice
    if (init?.method && init.method !== "GET") return new Response(null, { status: 404 });
    const part = (n: string) => url.replace(/\.onnx(\?|$)/, `.onnx.b64${n}.txt$1`);
    const parts: Uint8Array[] = [];
    for (let i = 0; ; i++) {
      const res = await plainFetch(part(`.${i}`), init);
      if (!res.ok) break;
      parts.push(decode(await res.text()));
    }
    if (!parts.length) {
      const res = await plainFetch(part(""), init);
      if (!res.ok) return res;
      parts.push(decode(await res.text()));
    }
    const bytes = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    parts.reduce((at, p) => (bytes.set(p, at), at + p.length), 0);
    return new Response(bytes, { headers: { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.length) } });
  };
}

if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = {
    wasm: new URL(ortWasm, import.meta.url).href,
    mjs: new URL(ortMjs, import.meta.url).href,
  };
}

export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready" }
  | { type: "error"; message: string }
  | { type: "result"; id: number; scores: { label: string; score: number }[] };

export type ToWorker = { type: "classify"; id: number; text: string };

const post = (msg: FromWorker) => self.postMessage(msg);

// bytes loaded / total for each file, summed for one progress bar
const files = new Map<string, { loaded: number; total: number }>();

const ready: Promise<TextClassificationPipeline> = pipeline("text-classification", MODEL_ID, {
  dtype: "q8",
  progress_callback: (p: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (p.status !== "progress" || !p.file || !p.total) return;
    files.set(p.file, { loaded: p.loaded ?? 0, total: p.total });
    let loaded = 0;
    let total = 0;
    for (const f of files.values()) {
      loaded += f.loaded;
      total += f.total;
    }
    post({ type: "progress", loaded, total });
  },
}) as Promise<TextClassificationPipeline>;

ready.then(
  () => post({ type: "ready" }),
  (e) => post({ type: "error", message: String(e?.message ?? e) }),
);

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const { id, text } = e.data;
  const classify = await ready;
  const out = (await classify(text, { top_k: null })) as { label: string; score: number }[];
  post({ type: "result", id, scores: out });
};
