# Megablunder Classifier website

Type a sentence and the page names its Megablunder. The model runs in the visitor's browser with [Transformers.js](https://huggingface.co/docs/transformers.js), so the site is plain static files and costs nothing to host. The first visit downloads the model (about 14 MB, with a progress screen); the browser caches it after that.

- `src/worker.ts` loads the model in a Web Worker and classifies sentences.
- `src/App.tsx` is the page: the background turns a different colour for each error type.

## Running it

```bash
npm install
npm run dev
```

By default it loads the model from the Hugging Face repo `felixstuart/megablunders`. To use another one, set `VITE_MODEL_ID=your-name/your-model`.

To test a model before uploading it, put the output of `model/export_onnx.py` in `public/models/felixstuart/megablunders/` and run with `VITE_LOCAL_MODEL=1 npm run dev`.

## Deploying

The live demo is a static Hugging Face Space:

```bash
npm run build
python deploy_space.py felixstuart/megablunders
```

`dist/` also works on any static host, such as GitHub Pages.

To bundle the model into the site itself (no Hugging Face download), put it in `public/models/felixstuart/megablunders/` and build with `VITE_LOCAL_MODEL=1 npm run build`. For a host that won't serve `.onnx` files (such as a Claude artifact), also store `onnx/model_quantized.onnx` as base64 text, in `onnx/model_quantized.onnx.b64.txt` or split into parts `onnx/model_quantized.onnx.b64.0.txt`, `.1.txt`, ... (each a multiple of 4 characters, under the host's file-size limit), and add `VITE_MODEL_AS_TEXT=1`.
