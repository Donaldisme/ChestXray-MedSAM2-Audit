import { useState } from "react";
import { uploadNifti } from "../api";

export default function UploadPanel({ onUploaded }: { onUploaded: (id: string) => void }) {
  const [flair, setFlair] = useState<File | null>(null);
  const [t1ce, setT1ce] = useState<File | null>(null);
  const [t2, setT2] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const ready = flair && t1ce && t2;

  async function go() {
    if (!ready) return;
    setBusy(true); setErr(null);
    try {
      const { case_id } = await uploadNifti(flair!, t1ce!, t2!);
      onUploaded(case_id);
    } catch (e: any) {
      setErr(String(e?.message || e).slice(0, 160));
    } finally {
      setBusy(false);
    }
  }

  const field = (label: string, file: File | null, set: (f: File | null) => void) => (
    <label className="flex items-center justify-between gap-2 text-xs text-slate-400 cursor-pointer">
      <span className="w-12 uppercase">{label}</span>
      <input
        type="file"
        accept=".nii,.nii.gz,.gz"
        onChange={(e) => set(e.target.files?.[0] ?? null)}
        className="block w-full text-xs text-slate-400 file:mr-2 file:py-1 file:px-2 file:rounded file:border-0 file:bg-white/10 file:text-slate-200"
      />
      {file && <span className="text-green-400">✓</span>}
    </label>
  );

  return (
    <div className="space-y-2">
      <div className="text-xs uppercase tracking-wide text-slate-400">Upload your own (NIfTI ×3)</div>
      {field("FLAIR", flair, setFlair)}
      {field("T1ce", t1ce, setT1ce)}
      {field("T2", t2, setT2)}
      <button
        disabled={!ready || busy}
        onClick={go}
        className="w-full mt-1 py-2 rounded-lg text-sm font-medium bg-blue-600 hover:bg-blue-500 disabled:bg-white/10 disabled:text-slate-500 transition"
      >
        {busy ? "Uploading & preprocessing…" : "Segment upload"}
      </button>
      {err && <div className="text-xs text-red-400">{err}</div>}
      <div className="text-[11px] text-slate-500">No ground truth for uploads — prediction only.</div>
    </div>
  );
}
