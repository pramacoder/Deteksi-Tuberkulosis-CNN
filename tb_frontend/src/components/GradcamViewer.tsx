"use client";

import React, { useState } from "react";
import { Columns2, Download, Eye, Layers, Scan, Contrast } from "lucide-react";

interface GradcamViewerProps {
  originalImageSrc: string | null;
  gradcamImageSrc: string | null;
  lungMaskImageSrc?: string | null;
  lungFocusRatio?: number | null;
  predictedLabel?: string;
  fileName?: string;
  isLoading?: boolean;
}

type ViewMode = "side_by_side" | "gradcam" | "lung_mask" | "original";

export default function GradcamViewer({
  originalImageSrc,
  gradcamImageSrc,
  lungMaskImageSrc,
  lungFocusRatio,
  predictedLabel,
  fileName,
  isLoading = false,
}: GradcamViewerProps) {
  const [viewMode, setViewMode] = useState<ViewMode>("side_by_side");
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(100);
  const [invertGray, setInvertGray] = useState<boolean>(false);

  const hasResult = Boolean(gradcamImageSrc);
  const effectiveMode: ViewMode =
    !hasResult
      ? "original"
      : viewMode === "side_by_side" && !lungMaskImageSrc
      ? "gradcam"
      : viewMode === "lung_mask" && !lungMaskImageSrc
      ? "gradcam"
      : viewMode;

  const allTabs: { id: ViewMode; label: string; icon: React.ReactNode; show: boolean }[] = [
    {
      id: "side_by_side",
      label: "2-Up",
      icon: <Columns2 className="h-3.5 w-3.5" strokeWidth={1.75} />,
      show: Boolean(hasResult && lungMaskImageSrc),
    },
    {
      id: "gradcam",
      label: "Grad-CAM",
      icon: <Layers className="h-3.5 w-3.5" strokeWidth={1.75} />,
      show: hasResult,
    },
    {
      id: "lung_mask",
      label: "Mask Paru",
      icon: <Scan className="h-3.5 w-3.5" strokeWidth={1.75} />,
      show: Boolean(hasResult && lungMaskImageSrc),
    },
    {
      id: "original",
      label: "Asli",
      icon: <Eye className="h-3.5 w-3.5" strokeWidth={1.75} />,
      show: Boolean(originalImageSrc),
    },
  ];
  const tabs = allTabs.filter((t) => t.show);

  const handleDownload = () => {
    const src =
      effectiveMode === "lung_mask" && lungMaskImageSrc
        ? lungMaskImageSrc
        : gradcamImageSrc || originalImageSrc;
    if (!src) return;
    const a = document.createElement("a");
    a.href = src;
    a.download = `pulmotriage_${(predictedLabel || "xray").toLowerCase()}_${effectiveMode}.png`;
    a.click();
  };

  return (
    <section
      aria-label="Viewport Radiologi PACS"
      className="flex h-full min-h-[540px] flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111317]"
    >
      {/* Workstation Viewport Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] bg-[#13161C] px-4 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-[0.06em] text-zinc-300">
              Viewport Radiologi
            </span>
            {fileName && (
              <span className="hidden max-w-[200px] truncate rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[11px] text-zinc-400 sm:inline-block">
                {fileName}
              </span>
            )}
          </div>
          {typeof lungFocusRatio === "number" && (
            <p className="mt-0.5 text-[11px] text-zinc-400 tabular-nums">
              Fokus M-GAP:{" "}
              <span className="font-semibold text-teal-300">
                {(lungFocusRatio * 100).toFixed(1)}%
              </span>{" "}
              di dalam parenkim paru
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Segmented View Switcher (concentric radii: p-1 + rounded-lg inside rounded-xl) */}
          {tabs.length > 1 && (
            <div
              role="tablist"
              aria-label="Mode tampilan citra"
              className="inline-flex items-center rounded-xl border border-white/[0.08] bg-[#090A0C] p-1"
            >
              {tabs.map((tab) => {
                const active = effectiveMode === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setViewMode(tab.id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-[background-color,color] duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 cursor-pointer ${
                      active
                        ? "bg-teal-500/20 text-teal-200 border border-teal-400/35"
                        : "border border-transparent text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {tab.icon}
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>
          )}

          {/* Secondary Radiologist Controls */}
          {originalImageSrc && (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setInvertGray((v) => !v)}
                aria-pressed={invertGray}
                title="Inversi grayscale (negatif/positif)"
                className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-xs transition-[background-color,color,border-color,transform] duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 enabled:active:scale-[0.96] cursor-pointer ${
                  invertGray
                    ? "border-teal-400/40 bg-teal-500/15 text-teal-200"
                    : "border-white/10 bg-[#171A20] text-zinc-300 hover:bg-white/10 hover:text-white"
                }`}
              >
                <Contrast className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span className="hidden sm:inline">Inversi</span>
              </button>

              {hasResult && (
                <button
                  type="button"
                  onClick={handleDownload}
                  title="Unduh gambar hasil audit"
                  aria-label="Unduh gambar hasil audit PNG"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-[#171A20] text-zinc-300 transition-[background-color,color,transform] duration-150 hover:bg-white/10 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 enabled:active:scale-[0.96] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Main Black PACS Canvas */}
      <div className="relative flex flex-1 flex-col justify-center bg-[#060709] p-4 sm:p-5">
        {!originalImageSrc ? (
          <div className="mx-auto flex max-w-md flex-col items-center justify-center py-16 text-center">
            <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-white/[0.08] bg-[#111317] text-zinc-500">
              <Scan className="h-6 w-6" strokeWidth={1.5} />
            </div>
            <p className="text-sm font-medium text-zinc-300">
              Belum ada studi Chest X-Ray dimuat
            </p>
            <p className="mt-1.5 text-xs leading-relaxed text-zinc-500 text-pretty">
              Unggah citra rontgen toraks di panel kiri untuk menampilkan pratinjau
              penuh, kontur segmentasi paru U-Net, dan peta aktivasi Grad-CAM M-GAP.
            </p>
          </div>
        ) : effectiveMode === "side_by_side" && lungMaskImageSrc && gradcamImageSrc ? (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            {/* Stage 1 Panel */}
            <figure className="flex flex-col gap-2">
              <figcaption className="flex items-center justify-between text-[11px] font-medium uppercase tracking-[0.05em] text-zinc-400">
                <span className="text-teal-300">Stage 1 · Segmentasi Paru U-Net</span>
                <span className="font-mono text-zinc-500">ROI + Kontur</span>
              </figcaption>
              <div className="relative aspect-square w-full overflow-hidden rounded-xl bg-black outline-1 -outline-offset-1 outline-white/10">
                <img
                  src={lungMaskImageSrc}
                  alt="Segmentasi Paru Stage 1 Attention U-Net"
                  className={`h-full w-full object-contain ${invertGray ? "invert" : ""}`}
                />
              </div>
            </figure>

            {/* Stage 2 Panel */}
            <figure className="flex flex-col gap-2">
              <figcaption className="flex items-center justify-between text-[11px] font-medium uppercase tracking-[0.05em] text-zinc-400">
                <span className="text-rose-300">
                  Stage 2 · M-GAP Grad-CAM ({predictedLabel || "Lesi"})
                </span>
                {typeof lungFocusRatio === "number" && (
                  <span className="font-mono text-teal-300 tabular-nums">
                    LFR {(lungFocusRatio * 100).toFixed(1)}%
                  </span>
                )}
              </figcaption>
              <div className="relative aspect-square w-full overflow-hidden rounded-xl bg-black outline-1 -outline-offset-1 outline-white/10">
                <img
                  src={gradcamImageSrc}
                  alt={`Grad-CAM kelas ${predictedLabel || "Prediksi"}`}
                  className={`h-full w-full object-contain ${invertGray ? "invert" : ""}`}
                />
              </div>
            </figure>
          </div>
        ) : (
          <div className="mx-auto w-full max-w-[560px]">
            <div className="relative aspect-square w-full overflow-hidden rounded-xl bg-black outline-1 -outline-offset-1 outline-white/10">
              {/* Base Image */}
              <img
                src={
                  effectiveMode === "lung_mask" && lungMaskImageSrc
                    ? lungMaskImageSrc
                    : originalImageSrc
                }
                alt="Citra Chest X-Ray"
                className={`absolute inset-0 h-full w-full object-contain ${
                  invertGray ? "invert" : ""
                }`}
              />
              {/* Grad-CAM Layer with interactive opacity */}
              {effectiveMode === "gradcam" && gradcamImageSrc && (
                <img
                  src={gradcamImageSrc}
                  alt="Grad-CAM Overlay"
                  style={{ opacity: heatmapOpacity / 100 }}
                  className={`absolute inset-0 h-full w-full object-contain transition-opacity duration-150 ${
                    invertGray ? "invert" : ""
                  }`}
                />
              )}

              {/* Subtle PACS corner status overlay */}
              <div className="pointer-events-none absolute top-3 left-3 rounded-md bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-300 backdrop-blur-sm">
                {!hasResult
                  ? "PRATINJAU INPUT"
                  : effectiveMode === "gradcam"
                  ? `M-GAP GRAD-CAM · ${heatmapOpacity}%`
                  : effectiveMode === "lung_mask"
                  ? "STAGE-1 LUNG MASK"
                  : "CITRA ASLI"}
              </div>
            </div>

            {/* Opacity Control when inspecting single Grad-CAM */}
            {effectiveMode === "gradcam" && hasResult && (
              <div className="mt-3 flex items-center gap-3 rounded-xl border border-white/[0.08] bg-[#111317] px-3.5 py-2.5">
                <label
                  htmlFor="gradcam-opacity"
                  className="text-xs font-medium text-zinc-400 whitespace-nowrap"
                >
                  Intensitas Heatmap
                </label>
                <input
                  id="gradcam-opacity"
                  type="range"
                  min={0}
                  max={100}
                  value={heatmapOpacity}
                  onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                  className="pacs-slider flex-1"
                />
                <span className="w-10 text-right font-mono text-xs text-zinc-200 tabular-nums">
                  {heatmapOpacity}%
                </span>
              </div>
            )}
          </div>
        )}

        {/* Loading Scrim */}
        {isLoading && (
          <div
            aria-live="assertive"
            className="absolute inset-0 flex flex-col items-center justify-center bg-[#060709]/80 backdrop-blur-[2px]"
          >
            <div className="h-9 w-9 animate-spin rounded-full border-2 border-teal-400/25 border-t-teal-400" />
            <p className="mt-3 text-sm font-medium text-zinc-100">
              Menjalankan Segmentasi Paru &amp; Inferensi M-GAP…
            </p>
            <p className="mt-1 text-xs text-zinc-400">
              Stage 1 Attention U-Net (256px) → Stage 2 DenseNet121 (320px)
            </p>
          </div>
        )}
      </div>

      {/* Footer Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] bg-[#13161C] px-4 py-2.5 text-[11px] text-zinc-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            Kontur Paru U-Net
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            Aktivasi Lesi Tinggi
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            ROI Anatomi
          </span>
        </div>
        <span className="font-mono text-zinc-500">
          Alat Bantu Skrining · Bukan Diagnosis Medis Final
        </span>
      </div>
    </section>
  );
}
