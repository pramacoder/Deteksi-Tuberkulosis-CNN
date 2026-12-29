import React from 'react';
import { PredictResponse } from '@/lib/api';
import {
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  Activity,
  Crosshair,
  Clock,
  Info,
} from 'lucide-react';

interface ResultCardProps {
  result: PredictResponse | null;
}

const CLASS_STYLE: Record<
  string,
  { badge: string; bar: string; displayName: string; icon: 'normal' | 'tb' | 'pneumonia' | 'covid' }
> = {
  Normal: {
    badge: 'bg-emerald-500/10 border-emerald-500/50 text-emerald-400',
    bar: 'bg-emerald-500',
    displayName: 'Normal',
    icon: 'normal',
  },
  Tuberculosis: {
    badge: 'bg-rose-500/10 border-rose-500/50 text-rose-400',
    bar: 'bg-rose-500',
    displayName: 'Tuberkulosis (TB)',
    icon: 'tb',
  },
  TB: {
    badge: 'bg-rose-500/10 border-rose-500/50 text-rose-400',
    bar: 'bg-rose-500',
    displayName: 'Tuberkulosis (TB)',
    icon: 'tb',
  },
  Pneumonia: {
    badge: 'bg-amber-500/10 border-amber-500/50 text-amber-400',
    bar: 'bg-amber-500',
    displayName: 'Pneumonia',
    icon: 'pneumonia',
  },
  'COVID-19': {
    badge: 'bg-violet-500/10 border-violet-500/50 text-violet-400',
    bar: 'bg-violet-500',
    displayName: 'COVID-19',
    icon: 'covid',
  },
};

export default function ResultCard({ result }: ResultCardProps) {
  if (!result) return null;

  const style = CLASS_STYLE[result.label] || CLASS_STYLE.Normal;
  const probEntries = Object.entries(result.class_probabilities || {}).sort((a, b) => b[1] - a[1]);
  const lfr = result.lung_focus_ratio;
  const lfrPass = typeof lfr === 'number' && lfr >= 0.80;

  return (
    <div className="w-full p-6 bg-slate-900 border border-slate-700/80 rounded-2xl shadow-xl mt-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <h3 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
          <Activity className="w-5 h-5 text-sky-400" />
          Hasil Triage Respirasi AI
        </h3>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="px-2.5 py-1 rounded-full bg-slate-800 border border-slate-700 text-slate-300 font-mono">
            {result.pipeline_version}
          </span>
          {typeof result.inference_time_ms === 'number' && (
            <span className="px-2.5 py-1 rounded-full bg-slate-800 border border-slate-700 text-slate-300 flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-sky-400" />
              {result.inference_time_ms.toFixed(0)} ms
            </span>
          )}
        </div>
      </div>

      {/* TB Screening Priority Alert */}
      {result.tb_screening_alert && result.label !== 'Tuberculosis' && result.label !== 'TB' && (
        <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/40 text-rose-300 text-sm flex items-start gap-2.5">
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-rose-400" />
          <div>
            <span className="font-semibold">Peringatan Skrining TB Aktif:</span> Probabilitas TB mencapai{' '}
            <span className="font-bold">{(result.tb_probability * 100).toFixed(1)}%</span> (melewati ambang
            kalibrasi {(result.threshold_used * 100).toFixed(1)}% untuk sensitivitas ≥ 95.5%). Disarankan evaluasi
            silang TB.
          </div>
        </div>
      )}

      <div className="flex flex-col md:flex-row gap-6 items-stretch">
        {/* Primary Triage Diagnosis Card */}
        <div
          className={`flex flex-col items-center justify-center p-6 rounded-xl border-2 w-full md:w-1/3 text-center ${style.badge}`}
        >
          {style.icon === 'normal' ? (
            <CheckCircle2 className="w-12 h-12 mb-2" />
          ) : style.icon === 'covid' ? (
            <ShieldAlert className="w-12 h-12 mb-2" />
          ) : (
            <AlertTriangle className="w-12 h-12 mb-2" />
          )}
          <span className="text-xl font-bold uppercase tracking-wide">{style.displayName}</span>
          <span className="text-3xl font-extrabold mt-1">{(result.probability * 100).toFixed(1)}%</span>
          <span className="text-xs mt-2 opacity-80">
            Kepercayaan: <strong>{result.confidence.toUpperCase()}</strong>
          </span>
          <span className="text-[11px] mt-1 opacity-70">
            Ambang Skrining TB: {(result.threshold_used * 100).toFixed(1)}%
          </span>
        </div>

        {/* Multi-Class Probability Distribution */}
        <div className="flex-1 w-full flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Distribusi Probabilitas ({probEntries.length} Kelas)
            </div>
            {probEntries.map(([clsName, prob]) => {
              const clsStyle = CLASS_STYLE[clsName] || CLASS_STYLE.Normal;
              const pct = Math.max(0, Math.min(100, prob * 100));
              const isWinner = clsName === result.label;
              return (
                <div key={clsName}>
                  <div className="flex justify-between text-sm mb-1">
                    <span className={isWinner ? 'font-semibold text-white' : 'text-slate-300'}>
                      {clsStyle.displayName}
                    </span>
                    <span className={isWinner ? 'font-bold text-white' : 'font-medium text-slate-400'}>
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="w-full h-2.5 bg-slate-950 rounded-full overflow-hidden border border-slate-800">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${clsStyle.bar}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Anti-Clever-Hans Lung-Focus Ratio Audit Bar */}
          {typeof lfr === 'number' && (
            <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-950/70 p-3 rounded-xl border border-slate-800">
              <div className="flex items-center gap-2 text-sm text-slate-300">
                <Crosshair className={`w-4 h-4 ${lfrPass ? 'text-emerald-400' : 'text-amber-400'}`} />
                <span>Fokus Parenkim Paru (Lung-Focus Ratio):</span>
              </div>
              <span
                className={`px-3 py-1 text-xs font-bold rounded-full border ${
                  lfrPass
                    ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                    : 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                }`}
              >
                {(lfr * 100).toFixed(1)}% {lfrPass ? '· TERVERIFIKASI' : '· PERLU TINJAUAN'}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Clinical Summary */}
      {result.clinical_summary && (
        <div className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800 text-sm text-slate-300 flex items-start gap-2.5">
          <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
          <p>{result.clinical_summary}</p>
        </div>
      )}

      <div className="pt-3 border-t border-slate-800 text-xs text-slate-500 text-center">
        *Catatan Klinis: Sistem ini adalah alat bantu skrining awal berbasis AI (Two-Stage M-GAP) dan bukan pengganti
        diagnosis resmi dokter spesialis radiologi atau tes laboratorium (TCM/BTA/PCR).
      </div>
    </div>
  );
}
