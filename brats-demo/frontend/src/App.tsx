import { useEffect, useRef, useState, useCallback } from "react";
import { CaseMeta, Health, SegResult, getCases, getHealth, segment } from "./api";
import CaseSelector from "./components/CaseSelector";
import UploadPanel from "./components/UploadPanel";
import SliceViewer from "./components/SliceViewer";
import ResultPanel from "./components/ResultPanel";
import Legend from "./components/Legend";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [cases, setCases] = useState<CaseMeta[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [nSlices, setNSlices] = useState(1);
  const [sliceIdx, setSliceIdx] = useState(0);
  const [modality, setModality] = useState("flair");
  const [result, setResult] = useState<SegResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  const refreshCases = useCallback(async () => {
    const cs = await getCases();
    setCases(cs);
    return cs;
  }, []);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
    refreshCases()
      .then((cs) => {
        if (cs.length) selectCase(cs[0]);
      })
      .catch((e) => setError(String(e?.message || e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function selectCase(c: CaseMeta) {
    setSelected(c.id);
    setNSlices(c.n_slices);
    setSliceIdx(Math.floor(c.n_slices / 2));
  }

  // debounced segmentation whenever the view changes
  useEffect(() => {
    if (!selected) return;
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(async () => {
      setLoading(true); setError(null);
      try {
        const r = await segment(selected, sliceIdx, modality);
        setResult(r);
        setNSlices(r.n_slices);
      } catch (e: any) {
        setError(String(e?.message || e).slice(0, 200));
      } finally {
        setLoading(false);
      }
    }, 110);
    return () => { if (timer.current) window.clearTimeout(timer.current); };
  }, [selected, sliceIdx, modality]);

  async function onUploaded(id: string) {
    const cs = await refreshCases();
    const c = cs.find((x) => x.id === id);
    if (c) selectCase(c);
  }

  const m = health?.model;
  const modelBadge = !m
    ? { text: "backend offline", cls: "bg-red-500/20 text-red-300" }
    : !m.loaded
    ? { text: "model not loaded", cls: "bg-amber-500/20 text-amber-300" }
    : m.trained
    ? { text: `trained · ${m.size_mb ?? "?"} MB · ${(m.params / 1e6).toFixed(1)}M`, cls: "bg-green-500/20 text-green-300" }
    : { text: `placeholder · ${(m.params / 1e6).toFixed(1)}M`, cls: "bg-purple-500/20 text-purple-300" };

  return (
    <div className="min-h-full">
      <header className="border-b border-white/10 px-6 py-4 flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">
            🧠 BraTS <span className="text-blue-400">ProtoSeg</span>
            <span className="text-slate-400 font-normal"> — brain-tumour segmentation demo</span>
          </h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Compact specialist (EfficientNet-B0 + U-Net) running locally · WT / TC / ET regions
          </p>
        </div>
        <span className={"text-xs px-2.5 py-1 rounded-full " + modelBadge.cls}>{modelBadge.text}</span>
      </header>

      <main className="grid grid-cols-1 lg:grid-cols-[300px_1fr] gap-5 p-6 max-w-[1400px] mx-auto">
        <aside className="panel p-4 space-y-5 h-fit">
          <CaseSelector cases={cases} selected={selected} onSelect={(id) => {
            const c = cases.find((x) => x.id === id); if (c) selectCase(c);
          }} />
          <div className="border-t border-white/10 pt-4">
            <UploadPanel onUploaded={onUploaded} />
          </div>
        </aside>

        <section className="space-y-4">
          <div className="panel p-4">
            <SliceViewer
              sliceIdx={sliceIdx}
              nSlices={nSlices}
              modality={modality}
              onSlice={setSliceIdx}
              onModality={setModality}
              disabled={!selected}
            />
          </div>

          {error && <div className="panel px-4 py-3 text-sm text-red-400">⚠ {error}</div>}

          <ResultPanel result={result} loading={loading} />

          <div className="panel px-4 py-3">
            <Legend />
          </div>
        </section>
      </main>

      <footer className="text-center text-xs text-slate-600 py-6">
        self_v3 · MedSAM2-DoRA project · specialist arm distilled for local, low-cost inference
      </footer>
    </div>
  );
}
