import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// https://vite.dev/config/
export default defineConfig({
  // relative paths, so the build works from any folder (a Hugging Face Space, GitHub Pages, ...)
  base: "./",
  plugins: [react(), tailwindcss()],
  worker: { format: "es" },
  // transformers.js ships prebuilt; pre-bundling it breaks its worker and wasm imports
  optimizeDeps: { exclude: ["@huggingface/transformers"] },
});
