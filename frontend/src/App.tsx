import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Layers,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Upload,
} from "lucide-react";
import { ConfidenceGauge } from "./components/ConfidenceGauge";
import type { PipelineResponse, TrackedPlateResult } from "./types/alpr";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function App() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [ocrEngine, setOcrEngine] = useState<"paddleocr" | "tesseract">("paddleocr");
  const [result, setResult] = useState<PipelineResponse | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => setBackendOnline(r.ok))
      .catch(() => setBackendOnline(false));
  }, []);

  const activeTrack: TrackedPlateResult | null = React.useMemo(() => {
    if (!result || result.tracks.length === 0) return null;
    const tid = selectedTrackId ?? result.primary_track_id ?? result.tracks[0].track_id;
    return result.tracks.find((t) => t.track_id === tid) ?? result.tracks[0];
  }, [result, selectedTrackId]);

  const handleRunDemo = async () => {
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("config_json", JSON.stringify({ ocr_engine: ocrEngine }));
      const resp = await fetch(`${API_BASE}/api/demo`, { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `Server error ${resp.status}`);
      }
      const data: PipelineResponse = await resp.json();
      setResult(data);
      setSelectedTrackId(data.primary_track_id ?? data.tracks[0]?.track_id ?? null);
    } catch (e: any) {
      setError(e?.message || "Failed to run built-in demo.");
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("config_json", JSON.stringify({ ocr_engine: ocrEngine }));
      const resp = await fetch(`${API_BASE}/api/process`, { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `Server error ${resp.status}`);
      }
      const data: PipelineResponse = await resp.json();
      setResult(data);
      setSelectedTrackId(data.primary_track_id ?? data.tracks[0]?.track_id ?? null);
    } catch (err: any) {
      setError(err?.message || "Failed to process uploaded media.");
    } finally {
      setLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Header */}
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="rounded-lg bg-blue-600/20 p-2 text-blue-400">
                <Layers className="h-5 w-5" />
              </span>
              <h1 className="text-lg font-bold tracking-tight text-white sm:text-xl">
                Recognition-Guided Multi-Frame ALPR
              </h1>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              9-Stage Enhancement, Uncertainty Analysis &amp; Verification Dashboard
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ${
                backendOnline === true
                  ? "bg-emerald-500/15 text-emerald-400"
                  : backendOnline === false
                  ? "bg-rose-500/15 text-rose-400"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              {backendOnline === true
                ? "API Online"
                : backendOnline === false
                ? "API Offline"
                : "Checking API..."}
            </span>

            <select
              value={ocrEngine}
              onChange={(e) => setOcrEngine(e.target.value as "paddleocr" | "tesseract")}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 focus:border-blue-500 focus:outline-none"
            >
              <option value="paddleocr">OCR: PaddleOCR (Primary)</option>
              <option value="tesseract">OCR: Tesseract</option>
            </select>

            <input
              ref={fileInputRef}
              type="file"
              accept="video/*,image/*"
              onChange={handleFileUpload}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-100 transition hover:bg-slate-700 disabled:opacity-50"
            >
              <Upload className="h-4 w-4" />
              Upload Video / Image
            </button>

            <button
              onClick={handleRunDemo}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-500 disabled:opacity-50"
            >
              {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              Run Built-in Demo
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        {error && (
          <div className="flex items-center gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            <AlertTriangle className="h-5 w-5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {!result && !loading && (
          <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/40 p-12 text-center">
            <Sparkles className="mx-auto h-10 w-10 text-blue-400" />
            <h2 className="mt-4 text-lg font-semibold text-white">
              Ready to Analyze Vehicle Video or Still Image
            </h2>
            <p className="mx-auto mt-2 max-w-xl text-sm text-slate-400">
              Click <span className="font-semibold text-blue-400">Run Built-in Demo</span> to test
              the synthetic degraded <code className="text-slate-200">TN38AB1234</code> video with
              blur &amp; B/8 ambiguity, or upload your own video/image.
            </p>
          </div>
        )}

        {result && (
          <>
            {/* Multi-Track Selector & Pipeline Metadata */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 text-xs text-slate-300">
              <div className="flex flex-wrap items-center gap-4">
                <span>
                  Source: <strong className="text-white">{result.source_name}</strong> ({result.source_type})
                </span>
                <span>Resolution: <strong className="text-white">{result.resolution}</strong></span>
                <span>Frames Sampled: <strong className="text-white">{result.total_frames_sampled}</strong></span>
                <span>Detector: <strong className="text-white">{result.detector_used}</strong></span>
                <span>OCR: <strong className="text-white">{result.ocr_engine_used}</strong></span>
              </div>

              {result.tracks.length > 1 && (
                <div className="flex items-center gap-2">
                  <span className="text-slate-400">Tracked Plates:</span>
                  {result.tracks.map((t) => (
                    <button
                      key={t.track_id}
                      onClick={() => setSelectedTrackId(t.track_id)}
                      className={`rounded-md px-2.5 py-1 font-medium transition ${
                        activeTrack?.track_id === t.track_id
                          ? "bg-blue-600 text-white"
                          : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                      }`}
                    >
                      Track #{t.track_id} ({t.verification.final_plate || "?"})
                    </button>
                  ))}
                </div>
              )}
            </div>

            {activeTrack ? (
              <>
                {/* Stage 9: Output & Dashboard Row */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-5">
                  {/* Final Recognized Plate */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 lg:col-span-2">
                    <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                      Final Recognized Plate
                    </div>
                    <div className="mt-3 flex items-center justify-center rounded-lg border-2 border-slate-700 bg-white px-4 py-3 shadow-inner">
                      <span className="font-mono text-3xl font-extrabold tracking-widest text-slate-900">
                        {activeTrack.verification.final_plate || "UNREADABLE"}
                      </span>
                    </div>
                    <div className="mt-2 flex items-center justify-between text-xs text-slate-400">
                      <span>Baseline: {activeTrack.uncertainty.baseline_consensus_plate || "—"}</span>
                      <span>
                        Format:{" "}
                        <strong className={activeTrack.verification.format_valid ? "text-emerald-400" : "text-amber-400"}>
                          {activeTrack.verification.format_valid ? "Valid Indian" : "Invalid / Unknown"}
                        </strong>
                      </span>
                    </div>
                  </div>

                  {/* Overall Confidence Gauge */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                    <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                      Overall Confidence
                    </div>
                    <div className="mt-2">
                      <ConfidenceGauge value={activeTrack.verification.overall_confidence} />
                    </div>
                  </div>

                  {/* Verification Status */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                    <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                      Verification Status
                    </div>
                    <div className="mt-3 flex items-center gap-2">
                      {activeTrack.verification.status === "VERIFIED" ? (
                        <span className="inline-flex items-center gap-2 rounded-lg bg-emerald-500/20 px-3 py-2 text-sm font-bold text-emerald-400">
                          <CheckCircle2 className="h-5 w-5" />
                          VERIFIED
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-2 rounded-lg bg-amber-500/20 px-3 py-2 text-sm font-bold text-amber-400">
                          <ShieldAlert className="h-5 w-5" />
                          NEEDS REVIEW
                        </span>
                      )}
                    </div>
                    <p className="mt-2 text-xs text-slate-400">{activeTrack.verification.reason}</p>
                  </div>

                  {/* Processing Time */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                    <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                      Processing Time
                    </div>
                    <div className="mt-3 flex items-baseline gap-2">
                      <Clock className="h-5 w-5 text-blue-400" />
                      <span className="text-2xl font-bold text-white">
                        {result.processing_time_sec.toFixed(2)}s
                      </span>
                    </div>
                    <p className="mt-2 text-xs text-slate-400">
                      {activeTrack.selected_frames_count} / {activeTrack.total_frames_detected} frames selected
                    </p>
                  </div>
                </div>

                {/* Character-Level Confidence & Visual Evidence Row */}
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                  {/* Character-level Confidence */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Character-Level Confidence &amp; Positions
                    </h3>
                    <div className="mt-4 flex flex-wrap gap-2">
                      {activeTrack.verification.character_summary.map((ch) => {
                        const wasUncertain = activeTrack.uncertainty.uncertain_positions.some(
                          (u) => u.position === ch.position
                        );
                        const stillUncertain = activeTrack.verification.uncertain_positions_final.includes(
                          ch.position
                        );
                        const boxCls = stillUncertain
                          ? "border-rose-500 bg-rose-500/15 text-rose-300"
                          : wasUncertain
                          ? "border-amber-400 bg-amber-500/15 text-amber-300"
                          : "border-slate-700 bg-slate-800 text-white";

                        return (
                          <div
                            key={ch.position}
                            className={`flex w-11 flex-col items-center rounded-lg border px-1.5 py-2 ${boxCls}`}
                          >
                            <span className="font-mono text-lg font-bold">{ch.char}</span>
                            <span className="text-[10px] opacity-80">
                              {Math.round(ch.confidence * 100)}%
                            </span>
                            <span className="text-[9px] text-slate-400">#{ch.position + 1}</span>
                          </div>
                        );
                      })}
                    </div>

                    {activeTrack.uncertainty.uncertain_positions.length > 0 && (
                      <div className="mt-4 space-y-1.5 rounded-lg bg-slate-950/60 p-3 text-xs">
                        <div className="font-semibold text-amber-400">
                          Stage 6 Uncertainty Signals:
                        </div>
                        {activeTrack.uncertainty.uncertain_positions.map((u) => (
                          <div key={u.position} className="text-slate-300">
                            Pos #{u.position + 1}: {u.reason}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Best Supporting Frame */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Best Supporting Frame (Frame #{activeTrack.best_supporting_frame_index})
                    </h3>
                    <div className="mt-3 overflow-hidden rounded-lg border border-slate-800 bg-black">
                      <img
                        src={activeTrack.best_supporting_frame_b64}
                        alt="Best supporting frame"
                        className="h-48 w-full object-contain"
                      />
                    </div>
                  </div>

                  {/* Before vs After Plate Crop */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Before vs After Plate Preprocessing
                    </h3>
                    <div className="mt-3 space-y-3">
                      <div>
                        <div className="mb-1 text-[11px] text-slate-400">Before (Raw Crop)</div>
                        <img
                          src={activeTrack.before_plate_b64}
                          alt="Before preprocessing"
                          className="h-16 w-full rounded border border-slate-800 bg-black object-contain"
                        />
                      </div>
                      <div>
                        <div className="mb-1 text-[11px] text-emerald-400">
                          After (Aligned &amp; Enhanced)
                        </div>
                        <img
                          src={activeTrack.after_plate_b64}
                          alt="After preprocessing"
                          className="h-16 w-full rounded border border-emerald-500/30 bg-black object-contain"
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Stage 7: Recognition-Guided Feedback Loop Inspector */}
                <div className="rounded-xl border border-amber-500/30 bg-slate-900/80 p-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-300">
                        PROPOSED CONTRIBUTION — STAGE 7
                      </span>
                      <h3 className="mt-1 text-base font-bold text-white">
                        Recognition-Guided Feedback Loop
                      </h3>
                    </div>
                    <div className="flex items-center gap-3 text-sm">
                      <span className="font-mono text-slate-400">
                        Initial: <strong className="text-slate-200">{activeTrack.feedback_loop.initial_plate || "—"}</strong>
                      </span>
                      <ArrowRight className="h-4 w-4 text-amber-400" />
                      <span className="font-mono text-emerald-400">
                        Updated: <strong>{activeTrack.feedback_loop.updated_plate || "—"}</strong>
                      </span>
                    </div>
                  </div>

                  {!activeTrack.feedback_loop.triggered ? (
                    <p className="mt-3 text-xs text-slate-400">
                      Feedback loop was not needed — baseline multi-frame OCR already achieved high
                      confidence and full agreement.
                    </p>
                  ) : (
                    <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
                      {activeTrack.feedback_loop.logs.map((log) => (
                        <div
                          key={log.iteration}
                          className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5 text-xs"
                        >
                          <div className="flex items-center justify-between font-semibold text-amber-300">
                            <span>Iteration {log.iteration}</span>
                            <span>
                              {Math.round(log.avg_confidence_before * 100)}% →{" "}
                              {Math.round(log.avg_confidence_after * 100)}%
                            </span>
                          </div>
                          <div className="mt-1 text-[11px] text-slate-400">
                            {log.enhancement_profile}
                          </div>
                          <div className="mt-2 flex items-center gap-2 font-mono text-xs">
                            <span className="text-slate-400">{log.before_text}</span>
                            <ArrowRight className="h-3 w-3 text-slate-500" />
                            <span className="font-bold text-emerald-400">{log.after_text}</span>
                          </div>
                          {log.targeted_crop_before_b64 && log.targeted_crop_after_b64 && (
                            <div className="mt-3 flex items-center gap-2">
                              <img
                                src={log.targeted_crop_before_b64}
                                alt="Targeted before"
                                className="h-10 w-10 rounded border border-slate-700 object-contain"
                              />
                              <ArrowRight className="h-3 w-3 text-slate-500" />
                              <img
                                src={log.targeted_crop_after_b64}
                                alt="Targeted after"
                                className="h-10 w-10 rounded border border-emerald-500/40 object-contain"
                              />
                              <span className="text-[11px] text-slate-400">
                                Targeted char crop
                              </span>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Stage 3 & 5: Frame Quality & OCR Table */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-5">
                  <h3 className="text-sm font-bold text-white">
                    Stage 3 &amp; 5: Frame Quality Analysis &amp; Multi-Frame OCR Predictions
                  </h3>
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="py-2 pr-3">Frame</th>
                          <th className="py-2 pr-3">Sharpness</th>
                          <th className="py-2 pr-3">Brightness</th>
                          <th className="py-2 pr-3">Contrast</th>
                          <th className="py-2 pr-3">Quality</th>
                          <th className="py-2 pr-3">Selected</th>
                          <th className="py-2 pr-3">Baseline OCR</th>
                          <th className="py-2">Confidence</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {activeTrack.quality_metrics.map((qm) => {
                          const ocr = activeTrack.uncertainty.frame_ocr_results.find(
                            (o) => o.frame_index === qm.frame_index
                          );
                          return (
                            <tr key={qm.frame_index} className="text-slate-300">
                              <td className="py-2 pr-3 font-mono">#{qm.frame_index}</td>
                              <td className="py-2 pr-3">{qm.sharpness_laplacian}</td>
                              <td className="py-2 pr-3">{qm.brightness}</td>
                              <td className="py-2 pr-3">{qm.contrast}</td>
                              <td className="py-2 pr-3">
                                <span
                                  className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                                    qm.category === "High"
                                      ? "bg-emerald-500/20 text-emerald-400"
                                      : qm.category === "Medium"
                                      ? "bg-amber-500/20 text-amber-400"
                                      : "bg-rose-500/20 text-rose-400"
                                  }`}
                                >
                                  {qm.category} ({qm.quality_score})
                                </span>
                              </td>
                              <td className="py-2 pr-3">
                                {qm.selected ? (
                                  <span className="text-emerald-400">Yes</span>
                                ) : (
                                  <span className="text-slate-500">{qm.rejection_reason || "No"}</span>
                                )}
                              </td>
                              <td className="py-2 pr-3 font-mono font-semibold text-white">
                                {ocr?.normalized_text || "—"}
                              </td>
                              <td className="py-2">
                                {ocr ? `${Math.round(ocr.overall_confidence * 100)}%` : "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-6 text-sm text-amber-200">
                No license plates were detected in the uploaded media.
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
