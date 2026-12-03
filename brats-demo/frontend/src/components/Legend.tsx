const ITEMS: { key: string; label: string; color: string; rule: string }[] = [
  { key: "WT", label: "Whole Tumour", color: "#26cc26", rule: "labels 1+2+4" },
  { key: "TC", label: "Tumour Core", color: "#ffa600", rule: "labels 1+4" },
  { key: "ET", label: "Enhancing Tumour", color: "#e61a1a", rule: "label 4" },
];

export default function Legend() {
  return (
    <div className="flex flex-wrap gap-x-5 gap-y-2">
      {ITEMS.map((it) => (
        <div key={it.key} className="flex items-center gap-2">
          <span className="inline-block w-3.5 h-3.5 rounded-sm" style={{ background: it.color }} />
          <span className="text-sm text-slate-200">{it.label}</span>
          <span className="text-xs text-slate-500">({it.rule})</span>
        </div>
      ))}
    </div>
  );
}
