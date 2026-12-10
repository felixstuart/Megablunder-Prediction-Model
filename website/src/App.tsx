import { useState, useRef, useEffect } from "react";
import { useDebounce } from "@uidotdev/usehooks";
import { motion, useAnimation, AnimatePresence } from "motion/react";
import type { FromWorker, ToWorker } from "./worker";

const colorErrorMappings = {
  DM: "bg-amber-600",
  MM: "bg-yellow-400",
  CASE: "bg-fuchsia-400",
  PAR: "bg-purple-700",
  PR: "bg-rose-500",
  FRAG: "bg-indigo-800",
  AGREE: "bg-teal-300",
  ROS: "bg-cyan-400",
  NONE: "bg-emerald-500",
};
type Label = keyof typeof colorErrorMappings;

const labelNames: Record<Label, string> = {
  DM: "Dangling modifier",
  MM: "Misplaced modifier",
  CASE: "Pronoun case",
  PAR: "Faulty parallelism",
  PR: "Pronoun reference",
  FRAG: "Sentence fragment",
  AGREE: "Agreement",
  ROS: "Run-on sentence",
  NONE: "No Megablunder",
};

const TITLE = "Megablunder Classifier";
const mb = (bytes: number) => (bytes / 1024 / 1024).toFixed(1);

function App() {
  const [value, setValue] = useState("");
  const debouncedValue = useDebounce(value, 400);
  const [errorText, setErrorText] = useState(TITLE);
  const [detail, setDetail] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const mirrorRef = useRef<HTMLSpanElement>(null);

  const controls = useAnimation();
  const [bgColor, setBgColor] = useState("bg-sky-600");
  const [targetColor, setTargetColor] = useState("bg-sky-600");

  // model loading state
  const worker = useRef<Worker | null>(null);
  const [ready, setReady] = useState(false);
  const [progress, setProgress] = useState<{ loaded: number; total: number } | null>(null);
  const [loadError, setLoadError] = useState("");
  const latest = useRef(0);

  useEffect(() => {
    const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const msg = e.data;
      if (msg.type === "progress") setProgress({ loaded: msg.loaded, total: msg.total });
      else if (msg.type === "ready") setReady(true);
      else if (msg.type === "error") setLoadError(msg.message);
      else if (msg.type === "result" && msg.id === latest.current) {
        const top = msg.scores[0];
        const label = top.label as Label;
        setErrorText(labelNames[label] ?? label);
        setDetail(`${label} · ${Math.round(top.score * 100)}% sure`);
        animateCircle(colorErrorMappings[label] ?? "bg-sky-600");
      }
    };
    return () => w.terminate();
  }, []);

  useEffect(() => {
    if (mirrorRef.current && inputRef.current) {
      mirrorRef.current.textContent = value || inputRef.current.placeholder || "";
      inputRef.current.style.width = mirrorRef.current.offsetWidth + "px";
    }
  }, [value, ready]);

  useEffect(() => {
    if (ready) inputRef.current?.focus();
  }, [ready]);

  // One colour change at a time: the circle spreads in the new colour, which then becomes the
  // background. A result that arrives mid-spread waits for it to finish, rather than
  // restarting it (which made the page jitter while typing), and a result in the colour
  // already showing changes nothing.
  const wanted = useRef("bg-sky-600");
  const showing = useRef("bg-sky-600");
  const spreading = useRef(false);
  const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r(null)));

  const animateCircle = async (newColorClass: string) => {
    wanted.current = newColorClass;
    if (spreading.current) return;
    spreading.current = true;
    while (wanted.current !== showing.current) {
      const color = wanted.current;
      setTargetColor(color); // the circle is at scale 0, so its colour can change unseen
      await nextFrame();
      await controls.start({ scale: 1, transition: { type: "spring", bounce: 0.15, duration: 0.8 } });
      setBgColor(color);
      showing.current = color;
      await nextFrame(); // let the new background paint before the circle goes, so nothing flashes
      await nextFrame();
      controls.set({ scale: 0 });
    }
    spreading.current = false;
  };

  useEffect(() => {
    if (!ready) return;
    const text = debouncedValue.trim();
    latest.current += 1;
    if (text === "") {
      setErrorText(TITLE);
      setDetail("");
      animateCircle("bg-sky-600");
      return;
    }
    setDetail("Thinking…");
    worker.current?.postMessage({ type: "classify", id: latest.current, text } satisfies ToWorker);
  }, [debouncedValue, ready]);

  return (
    <div className={`h-screen flex items-center justify-center overflow-hidden ${bgColor}`}>
      <div className="relative z-10 px-4">
        <span
          ref={mirrorRef}
          className="absolute top-0 left-0 invisible whitespace-pre text-2xl px-2 py-1 border-b-2 border-white"
          aria-hidden="true"
        />
        <div className={ready ? "" : "invisible"}>
          <input
            ref={inputRef}
            type="text"
            aria-label="Sentence to check"
            placeholder="Type your sentence here..."
            className="h-16 text-2xl px-2 py-1 border-b-2 border-white text-white placeholder-white/70 bg-transparent outline-none min-w-[4ch] max-w-[90vw] w-auto"
            value={value}
            onChange={(e) => setValue(e.target.value)}
          />
          <h1 className="pt-4 text-center text-white text-xl" data-testid="label">
            {errorText}
          </h1>
          <p className="h-6 text-center text-white/80 text-sm" data-testid="detail">
            {detail}
          </p>
        </div>
      </div>
      <motion.div
        initial={{ opacity: 1, scale: 0 }}
        animate={controls}
        className={`fixed top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 z-0 w-[200vmax] h-[200vmax] rounded-full will-change-transform ${targetColor}`}
      />
      <AnimatePresence>
        {!ready && <Loader progress={progress} error={loadError} />}
      </AnimatePresence>
    </div>
  );
}

// First-visit download screen: a tide of lighter blue rises with the download.
function Loader({ progress, error }: { progress: { loaded: number; total: number } | null; error: string }) {
  const fraction = progress && progress.total ? Math.min(progress.loaded / progress.total, 1) : 0;
  return (
    <motion.div
      className="fixed inset-0 z-20 bg-sky-600 overflow-hidden"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1, transition: { delay: 0.3, duration: 0.4 } }} // cached loads never show it
      exit={{ opacity: 0, transition: { duration: 0.6 } }}
      data-testid="loader"
    >
      <motion.div
        className="absolute inset-x-0 bottom-0 bg-sky-400"
        animate={{ height: `${fraction * 100}%` }}
        transition={{ type: "spring", stiffness: 40, damping: 15 }}
      >
        <svg
          className="absolute -top-[23px] left-0 h-6 w-[200%] text-sky-400 wave"
          viewBox="0 0 1200 24"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <path
            fill="currentColor"
            d="M0 12 Q 75 0 150 12 T 300 12 T 450 12 T 600 12 T 750 12 T 900 12 T 1050 12 T 1200 12 V 24 H 0 Z"
          />
        </svg>
      </motion.div>
      <div className="relative h-full flex flex-col items-center justify-center text-white text-center px-6">
        <h1 className="text-3xl font-semibold">{TITLE}</h1>
        {error ? (
          <p className="mt-4 max-w-md">Couldn't load the model: {error}</p>
        ) : (
          <>
            <p className="mt-4 text-5xl font-light tabular-nums" data-testid="percent">
              {Math.round(fraction * 100)}%
            </p>
            <p className="mt-2 text-white/90 tabular-nums">
              {progress ? `Downloading the model · ${mb(progress.loaded)} / ${mb(progress.total)} MB` : "Starting up…"}
            </p>
            <p className="mt-6 text-sm text-white/75">First visit only. It runs entirely in your browser.</p>
          </>
        )}
      </div>
    </motion.div>
  );
}

export default App;
