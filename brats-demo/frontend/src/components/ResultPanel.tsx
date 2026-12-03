import { SegResult } from "../api";

function ImageCard({ title, src, badge }: { title: string; src: string | null; badge?: string }) {
  return (
    <div className="flex-1 min-w-0">
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-sm text-slate-300">{title}</span>
        {badge && <span className="text-[10px] px-1.5 py-0.5 rounded bg-white/10 text-slate-400">{badge}</span>}
      </div>
      <div className="img-frame">
        {src ? <img src={src} alt={title} /> : <span className="text-xs text-slate-600 p-4 text-center">n/a</span>}
      </div>
    </div>
  );
}

const REGION_META = [
  { key: "WT", label: "Whole Tumour", color: "#26cc26" },
  { key: "TC", label: "Tumour Core", color: "#ffa600" },
  { key: "ET", label: "Enhancing", color: "#e61a1a" },
] as const;

function DiceBars({ dice }: { dice: Record<"WT" | "TC" | "ET", number> }) {
  return (
    <div className="grid grid-cols-3 gap-3">
      {REGION_META.map((r) => {
        const v = dice[r.key];
        return (
          <div key={r.key} className="panel px-3 py-2.5">
            <div className="flex items-center gap-1.5 mb-1">
              <span className="inline-block w-2.5 h-2.5 rounded-sm" style={{ background: r.color }} />
              <span className="text-xs text-slate-300">{r.label}</span>
            </div>
            <div className="text-2xl font-semibold tabular-nums" style={{ color: r.color }}>
              {v.toFixed(3)}
            </div>
            <div className="mt-1 h-1.5 rounded bg-white/10 overflow-hidden">
              <div className="h-full rounded" style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%`, background: r.color }} />
            </div>
            <div className="text-[10px] text-slate-500 mt-1">Dice vs ground truth</div>
          </div>
        );
      })}
    </div>
  );
}

export default function ResultPanel({ result, loading }: { result: SegResult | null; loading: boolean }) {
  if (!result) {
    return (
      <div className="panel p-10 text-center text-slate-500">
        {loading ? "Segmenting…" : "Select a sample case or upload a scan to begin."}
      </div>
    );
  }
  return (
    <div className="space-y-4">
      <div className={"flex flex-col md:flex-row gap-4 transition-opacity " + (loading ? "opacity-60" : "")}>
        <ImageCard title="Input MRI" src={result.input} />
        <ImageCard
          title="Prediction (specialist)"
          src={result.pred}
          badge={result.model_trained ? undefined : "placeholder model"}
        />
        <ImageCard title="Ground Truth" src={result.gt} badge={result.has_gt ? undefined : "none"} />
      </div>

      {result.dice ? (
        <DiceBars dice={result.dice} />
      ) : result.coverage ? (
        <div className="panel px-4 py-3 text-sm text-slate-400">
          Predicted tumour coverage — WT {result.coverage.WT}% · TC {result.coverage.TC}% · ET {result.coverage.ET}%
          <span className="text-slate-600"> (no ground truth → no Dice)</span>
        </div>
      ) : (
        <div className="panel px-4 py-3 text-sm text-amber-400/90">
          Model not loaded — showing input{result.has_gt ? " and ground truth" : ""} only. Add <code>bundle/specialist.pt</code>.
        </div>
      )}
    </div>
  );
}
