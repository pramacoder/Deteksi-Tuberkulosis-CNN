"use client";

import React, { useEffect, useState } from "react";
import UploadZone from "@/components/UploadZone";
import ResultCard from "@/components/ResultCard";
import GradcamViewer from "@/components/GradcamViewer";
import {
  predictWithGradcam,
  fetchApiHealth,
  reloadBackendModel,
  GradcamResponse,
  ApiHealthResponse,
} from "@/lib/api";
import {
  Activity,
  Loader2,
  RefreshCw,
  ShieldCheck,
  AlertCircle,
  Sparkles,
} from "lucide-react";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<GradcamResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<ApiHealthResponse | null>(null);
  const [reloading, setReloading] = useState(false);

  const loadHealth = async () => {
    try {
      const h = await fetchApiHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    }
  };

  useEffect(() => {
    loadHealth();
  }, []);

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  const handleReloadModel = async () => {
    setReloading(true);
    try {
      const h = await reloadBackendModel();
      setHealth(h);
    } catch {
      await loadHealth();
    } finally {
      setReloading(false);
    }
  };

  const handleFileSelect = (selectedFile: File | null) => {
    if (preview) {
      URL.revokeObjectURL(preview);
    }
    setFile(selectedFile);
    setPreview(selectedFile ? URL.createObjectURL(selectedFile) : null);
    setResult(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setIsLoading(true);
    setError(null);

    try {
      const res = await predictWithGradcam(file);
      setResult(res);
    } catch (err: unknown) {
      const message =
        err instanceof Error
          ? err.message
          : "Terjadi kesalahan saat menghubungi server API.";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  };

  const isV22Active = health?.engine_mode === "v22_two_stage_mgap_onnx";

  return (
    <div className="min-h-[100dvh] flex flex-col bg-[#090A0C] text-[#F1F3F5]">
      {/* Sticky Precision Clinical Header */}
      <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#090A0C]/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-teal-400/35 bg-teal-500/15 text-teal-300">
              <Activity className="h-4 w-4" strokeWidth={2} />
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold tracking-[-0.01em] text-white sm:text-base">
                PulmoTriage AI
              </h1>
              <p className="hidden truncate text-[11px] text-zinc-400 sm:block">
                Workstation Skrining Toraks · Normal, TB, Pneumonia, COVID-19
              </p>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {health ? (
              <div
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
                  isV22Active
                    ? "border-teal-500/35 bg-teal-500/10 text-teal-200"
                    : "border-amber-500/35 bg-amber-500/10 text-amber-200"
                }`}
              >
                {isV22Active ? (
                  <ShieldCheck className="h-3.5 w-3.5 text-teal-400" strokeWidth={2} />
                ) : (
                  <AlertCircle className="h-3.5 w-3.5 text-amber-400" strokeWidth={2} />
                )}
                <span className="hidden md:inline">
                  {isV22Active ? "v2.2 M-GAP 4-Kelas ONNX" : "Fallback Biner TB"}
                </span>
                <span className="md:hidden">{isV22Active ? "v2.2 ONNX" : "Legacy"}</span>
              </div>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-[#111317] px-2.5 py-1 text-xs text-zinc-400">
                <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                API Offline
              </span>
            )}

            <button
              type="button"
              onClick={handleReloadModel}
              disabled={reloading}
              title="Muat ulang bundle model di backend"
              aria-label="Muat ulang model backend"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/10 bg-[#111317] px-2.5 text-xs font-medium text-zinc-300 transition-[background-color,color,transform] duration-150 hover:bg-white/10 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 enabled:active:scale-[0.96] disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${reloading ? "animate-spin" : ""}`}
                strokeWidth={1.75}
              />
              <span className="hidden sm:inline">Reload</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main 2-Column Asymmetric Clinical Workstation */}
      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-[400px_minmax(0,1fr)] items-start">
          {/* Left Rail: Study Intake & Clinical Findings */}
          <aside className="flex flex-col gap-5">
            <section
              aria-label="Unggah Studi Chest X-Ray"
              className="rounded-2xl border border-white/[0.08] bg-[#111317] p-4 space-y-4"
            >
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-zinc-400">
                  1. Input Radiografi Toraks
                </h2>
                <span className="font-mono text-[11px] text-zinc-500">
                  Stage 1 + Stage 2
                </span>
              </div>

              <UploadZone
                onFileSelect={handleFileSelect}
                selectedFile={file}
                previewUrl={preview}
                isLoading={isLoading}
              />

              <button
                type="button"
                onClick={handleAnalyze}
                disabled={!file || isLoading}
                className={`w-full inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition-[background-color,color,transform,opacity] duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111317] enabled:active:scale-[0.96] ${
                  !file || isLoading
                    ? "bg-[#1C2028] text-zinc-500 cursor-not-allowed"
                    : "bg-teal-500 text-[#051817] hover:bg-teal-400 cursor-pointer"
                }`}
              >
                {isLoading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2.25} />
                    <span>Menganalisis Radiografi…</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" strokeWidth={2} />
                    <span>Jalankan Analisis AI</span>
                  </>
                )}
              </button>

              {error && (
                <div
                  role="alert"
                  className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300"
                >
                  {error}
                </div>
              )}
            </section>

            {/* Findings Panel */}
            {result ? (
              <div className="rounded-2xl border border-white/[0.08] bg-[#111317] p-4">
                <h2 className="mb-3 text-xs font-semibold uppercase tracking-[0.06em] text-zinc-400">
                  2. Ringkasan Triage Klinis
                </h2>
                <ResultCard result={result} />
              </div>
            ) : (
              <div className="rounded-2xl border border-white/[0.08] bg-[#111317] p-4 space-y-3">
                <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-zinc-400">
                  Arsitektur Model Aktif
                </h2>
                <dl className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-xl border border-white/[0.06] bg-[#171A20] p-3">
                    <dt className="text-[11px] text-zinc-500">Macro-AUC</dt>
                    <dd className="mt-0.5 text-base font-semibold text-white tabular-nums">
                      0.9977
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/[0.06] bg-[#171A20] p-3">
                    <dt className="text-[11px] text-zinc-500">Mean LFR</dt>
                    <dd className="mt-0.5 text-base font-semibold text-teal-300 tabular-nums">
                      90.0%
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/[0.06] bg-[#171A20] p-3">
                    <dt className="text-[11px] text-zinc-500">TB Recall</dt>
                    <dd className="mt-0.5 text-base font-semibold text-white tabular-nums">
                      95.5%
                    </dd>
                  </div>
                  <div className="rounded-xl border border-white/[0.06] bg-[#171A20] p-3">
                    <dt className="text-[11px] text-zinc-500">Backbone</dt>
                    <dd className="mt-0.5 text-sm font-semibold text-zinc-200">
                      M-GAP D121
                    </dd>
                  </div>
                </dl>
                <p className="text-[11px] leading-relaxed text-zinc-400 text-pretty">
                  Pipeline 2-tahap mengekstrak mask paru-paru dengan Attention U-Net
                  terlebih dahulu, menetralkan latar belakang, lalu menjalankan
                  Masked Global Average Pooling untuk mencegah bias marker sudut.
                </p>
              </div>
            )}
          </aside>

          {/* Right Primary Viewport: PACS Radiology Viewer */}
          <div className="min-w-0">
            <GradcamViewer
              originalImageSrc={preview}
              gradcamImageSrc={result?.gradcam_image ?? null}
              lungMaskImageSrc={result?.lung_mask_image ?? null}
              lungFocusRatio={result?.lung_focus_ratio ?? null}
              predictedLabel={result?.label}
              fileName={file?.name}
              isLoading={isLoading}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
