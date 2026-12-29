"use client";

import React, { useEffect, useState } from 'react';
import UploadZone from '@/components/UploadZone';
import ResultCard from '@/components/ResultCard';
import GradcamViewer from '@/components/GradcamViewer';
import {
  predictWithGradcam,
  fetchApiHealth,
  reloadBackendModel,
  GradcamResponse,
  ApiHealthResponse,
} from '@/lib/api';
import { Activity, Loader2, RefreshCw, ShieldCheck, AlertCircle } from 'lucide-react';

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

  const handleReloadModel = async () => {
    setReloading(true);
    try {
      const h = await reloadBackendModel();
      setHealth(h);
    } catch {
      // ignore
    } finally {
      setReloading(false);
    }
  };

  const handleFileSelect = (selectedFile: File) => {
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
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
      const message = err instanceof Error ? err.message : 'Terjadi kesalahan saat menghubungi server.';
      setError(message);
    } finally {
      setIsLoading(false);
    }
  };

  const isV22Active = health?.engine_mode === 'v22_two_stage_mgap_onnx';

  return (
    <main className="min-h-screen bg-slate-950 text-slate-200 py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-4xl mx-auto">
        {/* Header Section */}
        <div className="text-center mb-8">
          <div className="flex justify-center mb-4">
            <div className="p-3 bg-sky-500/15 rounded-2xl border border-sky-500/30">
              <Activity className="w-10 h-10 text-sky-400" />
            </div>
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold text-white mb-3 tracking-tight">
            Sistem Triage Respirasi AI (Chest X-Ray)
          </h1>
          <p className="text-base text-slate-400 max-w-2xl mx-auto">
            Skrining 4-kelas (<span className="text-emerald-400">Normal</span> ·{' '}
            <span className="text-rose-400">Tuberkulosis</span> ·{' '}
            <span className="text-amber-400">Pneumonia</span> ·{' '}
            <span className="text-violet-400">COVID-19</span>) berbasis{' '}
            <span className="text-slate-200 font-medium">Two-Stage Lung U-Net + M-GAP DenseNet121</span>.
          </p>

          {/* Live Engine Status Pill */}
          <div className="mt-4 flex flex-wrap justify-center items-center gap-2">
            {health ? (
              <span
                className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border ${
                  isV22Active
                    ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-300'
                    : 'bg-amber-500/10 border-amber-500/40 text-amber-300'
                }`}
              >
                {isV22Active ? <ShieldCheck className="w-3.5 h-3.5" /> : <AlertCircle className="w-3.5 h-3.5" />}
                <span>
                  {isV22Active
                    ? `Engine Aktif: v2.2 M-GAP 4-Kelas ONNX (${health.class_names.join(', ')})`
                    : `Engine Fallback: Legacy TB Biner (letakkan v22_bundle/ untuk 4-Kelas M-GAP)`}
                </span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs bg-slate-900 border border-slate-700 text-slate-400">
                Menghubungkan ke Backend API (localhost:8000)...
              </span>
            )}
            <button
              onClick={handleReloadModel}
              disabled={reloading}
              title="Muat ulang bundle model di backend tanpa restart"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 transition-colors"
            >
              <RefreshCw className={`w-3 h-3 ${reloading ? 'animate-spin' : ''}`} />
              <span>Reload Model</span>
            </button>
          </div>
        </div>

        {/* Upload Section */}
        <div className="bg-slate-900 border border-slate-800 p-6 md:p-8 rounded-2xl shadow-xl">
          <UploadZone onFileSelect={handleFileSelect} isLoading={isLoading} />

          <div className="mt-6 flex justify-center">
            <button
              onClick={handleAnalyze}
              disabled={!file || isLoading}
              className={`px-8 py-3 rounded-xl font-semibold flex items-center space-x-2 transition-all duration-200 ${
                !file || isLoading
                  ? 'bg-slate-800 text-slate-500 cursor-not-allowed'
                  : 'bg-sky-600 hover:bg-sky-500 text-white shadow-lg shadow-sky-500/20 hover:shadow-sky-500/40 transform hover:-translate-y-0.5'
              }`}
            >
              {isLoading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>Menjalankan Segmentasi Paru & Analisis AI...</span>
                </>
              ) : (
                <>
                  <Activity className="w-5 h-5" />
                  <span>Mulai Analisis AI</span>
                </>
              )}
            </button>
          </div>

          {error && (
            <div className="mt-4 p-4 bg-rose-500/10 border border-rose-500/50 rounded-xl text-rose-400 text-sm text-center">
              {error}
            </div>
          )}
        </div>

        {/* Results Section */}
        {result && (
          <div className="mt-8 space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-500">
            <ResultCard result={result} />
            <GradcamViewer
              originalImageSrc={preview}
              gradcamImageSrc={result.gradcam_image}
              lungMaskImageSrc={result.lung_mask_image}
              lungFocusRatio={result.lung_focus_ratio}
              predictedLabel={result.label}
            />
          </div>
        )}
      </div>
    </main>
  );
}
