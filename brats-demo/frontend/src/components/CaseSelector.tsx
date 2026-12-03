import { CaseMeta } from "../api";

export default function CaseSelector({
  cases, selected, onSelect,
}: {
  cases: CaseMeta[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <div>
      <label className="block text-xs uppercase tracking-wide text-slate-400 mb-2">Sample case</label>
      <div className="space-y-1.5">
        {cases.length === 0 && <div className="text-sm text-slate-500">No cases loaded.</div>}
        {cases.map((c) => (
          <button
            key={c.id}
            onClick={() => onSelect(c.id)}
            className={
              "w-full text-left px-3 py-2 rounded-lg border transition " +
              (selected === c.id
                ? "border-blue-500 bg-blue-500/10 text-white"
                : "border-white/10 hover:border-white/25 text-slate-300")
            }
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium truncate">{c.name}</span>
              {c.source === "upload" && (
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300">uploaded</span>
              )}
            </div>
            <div className="text-xs text-slate-500">
              {c.n_slices} slices · {c.has_gt ? "has ground truth" : "no ground truth"}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
