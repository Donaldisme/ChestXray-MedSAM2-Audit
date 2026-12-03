const MODS = [
  { key: "flair", label: "FLAIR" },
  { key: "t1ce", label: "T1ce" },
  { key: "t2", label: "T2" },
];

export default function SliceViewer({
  sliceIdx, nSlices, modality, onSlice, onModality, disabled,
}: {
  sliceIdx: number;
  nSlices: number;
  modality: string;
  onSlice: (i: number) => void;
  onModality: (m: string) => void;
  disabled: boolean;
}) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
      <div className="inline-flex rounded-lg overflow-hidden border border-white/10">
        {MODS.map((m) => (
          <button
            key={m.key}
            disabled={disabled}
            onClick={() => onModality(m.key)}
            className={
              "px-3 py-1.5 text-sm transition " +
              (modality === m.key ? "bg-blue-600 text-white" : "text-slate-300 hover:bg-white/5")
            }
          >
            {m.label}
          </button>
        ))}
      </div>
      <div className="flex items-center gap-3 flex-1 sm:max-w-md">
        <span className="text-xs text-slate-400 whitespace-nowrap">Axial slice</span>
        <input
          type="range"
          min={0}
          max={Math.max(0, nSlices - 1)}
          value={sliceIdx}
          disabled={disabled || nSlices <= 1}
          onChange={(e) => onSlice(parseInt(e.target.value))}
          className="w-full"
        />
        <span className="text-xs tabular-nums text-slate-300 w-16 text-right">
          {sliceIdx + 1} / {nSlices}
        </span>
      </div>
    </div>
  );
}
