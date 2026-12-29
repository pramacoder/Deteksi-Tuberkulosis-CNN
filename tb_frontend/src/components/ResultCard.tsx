import React from "react";
import { PredictResponse } from "@/lib/api";
import {
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  Crosshair,
  Clock,
  Info,
} from "lucide-react";

interface ResultCardProps {
  result: PredictResponse | null;
}

const CLASS_META: Record<
  string,
  {
    displayName: string;
    shortTag: string;
    accentText: string;
    badgeSurface: string;
    barColor: string;
    icon: "normal" | "tb" | "pneumonia" | "covid";
  }
> = {
  Normal: {
    displayName: "Normal",
    shortTag: "NON-PATOLOGIS",
    accentText: "text-emerald-400",
    badgeSurface: "bg-emerald-500/10 border-emerald-500/35 text-emerald-300",
    barColor: "bg-emerald-400",
    icon: "normal",
  },
  Tuberculosis: {
    displayName: "Tuberkulosis (TB)",
    shortTag: "PRIORITAS SKRINING",
    accentText: "text-rose-400",
    badgeSurface: "bg-rose-500/10 border-rose-500/40 text-rose-300",
    barColor: "bg-rose-500",
    icon: "tb",
  },
  TB: {
    displayName: "Tuberkulosis (TB)",
    shortTag: "PRIORITAS SKRINING",
    accentText: "text-rose-400",
    badgeSurface: "bg-rose-500/10 border-rose-500/40 text-rose-300",
    barColor: "bg-rose-500",
    icon: "tb",
  },
  Pneumonia: {
    displayName: "Pneumonia",
    shortTag: "INFEKSI AKUT",
    accentText: "text-amber-400",
    badgeSurface: "bg-amber-500/10 border-amber-500/35 text-amber-300",
    barColor: "bg-amber-400",
    icon: "pneumonia",
  },
  "COVID-19": {
    displayName: "COVID-19",
    shortTag: "INFEKSI VIRAL",
    accentText: "text-sky-400",
    badgeSurface: "bg-sky-500/10 border-sky-500/35 text-sky-300",
    barColor: "bg-sky-400",
    icon: "covid",
  },
};

const CONFIDENCE_ID: Record<string, string> = {
  High: "Tinggi",
  Medium: "Sedang",
  Low: "Rendah",
};

export default function ResultCard({ result }: ResultCardProps) {
  if (!result) return null;

  const meta = CLASS_META[result.label] || CLASS_META.Normal;
  const probEntries = Object.entries(result.class_probabilities || {}).sort(
    (a, b) => b[1] - a[1]
  );
  const lfr = result.lung_focus_ratio;
  const lfrVerified = typeof lfr === "number" && lfr >= 0.8;

  return (
    <section
      aria-label="Hasil Triage Respirasi"
      aria-live="polite"
      className="space-y-4"
    >
      {/* Primary Triage Summary */}
      <div className={`rounded-xl border p-4 ${meta.badgeSurface}`}>
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-black/25 border border-current/20">
              {meta.icon === "normal" ? (
                <CheckCircle2 className="h-5 w-5" strokeWidth={2} />
              ) : meta.icon === "covid" ? (
                <ShieldAlert className="h-5 w-5" strokeWidth={2} />
              ) : (
                <AlertTriangle className="h-5 w-5" strokeWidth={2} />
              )}
            </div>
            <div className="min-w-0">
              <p className="text-[11px] font-semibold uppercase tracking-[0.06em] opacity-80">
                {meta.shortTag}
              </p>
              <h2 className="text-lg font-semibold leading-tight text-white truncate">
                {meta.displayName}
              </h2>
            </div>
          </div>

          <div className="text-right shrink-0">
            <div className="text-2xl font-bold leading-none tracking-tight text-white tabular-nums">
              {(result.probability * 100).toFixed(1)}%
            </div>
            <div className="mt-1 text-[11px] font-medium opacity-85">
              Keyakinan: {CONFIDENCE_ID[result.confidence] || result.confidence}
            </div>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-current/15 pt-2.5 text-[11px] opacity-85 tabular-nums">
          <span>Ambang TB: {(result.threshold_used * 100).toFixed(1)}%</span>
          {typeof result.inference_time_ms === "number" && (
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3 w-3" strokeWidth={1.75} />
              {result.inference_time_ms.toFixed(0)} ms
            </span>
          )}
          <span className="font-mono opacity-80">{result.pipeline_version}</span>
        </div>
      </div>

      {/* Cross-Check Alert if TB crosses screening threshold while another class wins argmax */}
      {result.tb_screening_alert &&
        result.label !== "Tuberculosis" &&
        result.label !== "TB" && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs leading-relaxed text-rose-200"
          >
            <AlertTriangle
              className="mt-0.5 h-4 w-4 shrink-0 text-rose-400"
              strokeWidth={2}
            />
            <p className="text-pretty">
              <strong className="font-semibold text-rose-100">
                Peringatan Skrining TB:
              </strong>{" "}
              Probabilitas TB sebesar{" "}
              <span className="font-semibold tabular-nums">
                {(result.tb_probability * 100).toFixed(1)}%
              </span>{" "}
              melewati ambang kalibrasi (
              <span className="tabular-nums">
                {(result.threshold_used * 100).toFixed(1)}%
              </span>
              ). Disarankan evaluasi silang TB.
            </p>
          </div>
        )}

      {/* 4-Class Differential Breakdown */}
      <div className="rounded-xl border border-white/[0.08] bg-[#171A20] p-4">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-[0.06em] text-zinc-400">
            Diferensial Probabilitas ({probEntries.length} Kelas)
          </h3>
          <span className="text-[11px] text-zinc-500 tabular-nums">
            Total 100%
          </span>
        </div>

        <ul className="space-y-2.5" role="list">
          {probEntries.map(([clsName, prob]) => {
            const clsMeta = CLASS_META[clsName] || CLASS_META.Normal;
            const pct = Math.max(0, Math.min(100, prob * 100));
            const isPrimary = clsName === result.label;

            return (
              <li key={clsName} className="space-y-1">
                <div className="flex items-baseline justify-between gap-2 text-xs">
                  <span
                    className={
                      isPrimary
                        ? "font-semibold text-zinc-100"
                        : "font-normal text-zinc-400"
                    }
                  >
                    {clsMeta.displayName}
                  </span>
                  <span
                    className={`tabular-nums ${
                      isPrimary
                        ? "font-semibold text-white"
                        : "font-medium text-zinc-400"
                    }`}
                  >
                    {pct.toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-black/50">
                  <div
                    className={`h-full rounded-full transition-[width] duration-300 ease-out ${clsMeta.barColor} ${
                      isPrimary ? "opacity-100" : "opacity-55"
                    }`}
                    style={{ width: `${Math.max(pct, 1.5)}%` }}
                  />
                </div>
              </li>
            );
          })}
        </ul>
      </div>

      {/* Anti-Clever-Hans Lung Focus Ratio Verification */}
      {typeof lfr === "number" && (
        <div className="rounded-xl border border-white/[0.08] bg-[#171A20] p-3.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-medium text-zinc-300">
              <Crosshair
                className={`h-4 w-4 ${
                  lfrVerified ? "text-teal-400" : "text-amber-400"
                }`}
                strokeWidth={1.75}
              />
              <span>Lung-Focus Ratio (LFR)</span>
            </div>
            <span
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-semibold tabular-nums ${
                lfrVerified
                  ? "border-teal-500/35 bg-teal-500/10 text-teal-300"
                  : "border-amber-500/35 bg-amber-500/10 text-amber-300"
              }`}
            >
              {(lfr * 100).toFixed(1)}% ·{" "}
              {lfrVerified ? "Parenkim Paru" : "Tinjau Visual"}
            </span>
          </div>
          <p className="mt-1.5 text-[11px] leading-relaxed text-zinc-400 text-pretty">
            Proporsi aktivasi Grad-CAM yang jatuh tepat di dalam batas anatomi paru
            hasil segmentasi Stage-1 U-Net (bebas bias marker sudut &amp; bahu).
          </p>
        </div>
      )}

      {/* Concise Clinical Summary */}
      {result.clinical_summary && (
        <div className="flex items-start gap-2.5 rounded-xl border border-white/[0.08] bg-[#111317] p-3.5 text-xs leading-relaxed text-zinc-300">
          <Info
            className="mt-0.5 h-4 w-4 shrink-0 text-teal-400"
            strokeWidth={1.75}
          />
          <p className="max-w-[65ch] text-pretty">{result.clinical_summary}</p>
        </div>
      )}
    </section>
  );
}
