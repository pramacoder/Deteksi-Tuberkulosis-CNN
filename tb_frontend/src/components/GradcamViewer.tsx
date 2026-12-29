import React, { useState } from 'react';
import { Columns2, Eye, Layers, Scan } from 'lucide-react';

interface GradcamViewerProps {
  originalImageSrc: string | null;
  gradcamImageSrc: string | null;
  lungMaskImageSrc?: string | null;
  lungFocusRatio?: number | null;
  predictedLabel?: string;
}

type ViewTab = 'gradcam' | 'lung_mask' | 'original' | 'side_by_side';

export default function GradcamViewer({
  originalImageSrc,
  gradcamImageSrc,
  lungMaskImageSrc,
  lungFocusRatio,
  predictedLabel,
}: GradcamViewerProps) {
  const [activeTab, setActiveTab] = useState<ViewTab>(lungMaskImageSrc ? 'side_by_side' : 'gradcam');

  if (!originalImageSrc || !gradcamImageSrc) return null;

  return (
    <div className="w-full mt-6 bg-slate-900 border border-slate-700/80 rounded-2xl shadow-xl overflow-hidden">
      <div className="flex flex-wrap justify-between items-center gap-3 p-4 border-b border-slate-800 bg-slate-900/70">
        <div>
          <h3 className="text-md font-semibold text-slate-100">
            Audit Visual Radiologi (Stage 1 Segmentasi Paru & Stage 2 Grad-CAM)
          </h3>
          {typeof lungFocusRatio === 'number' && (
            <p className="text-xs text-slate-400 mt-0.5">
              Fokus Grad-CAM kelas <span className="text-slate-200 font-medium">{predictedLabel}</span> berada{' '}
              <span className="text-emerald-400 font-semibold">{(lungFocusRatio * 100).toFixed(1)}%</span> di dalam
              area parenkim paru-paru.
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 bg-slate-950 p-1 rounded-xl border border-slate-800">
          {lungMaskImageSrc && (
            <button
              onClick={() => setActiveTab('side_by_side')}
              className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg transition-colors ${
                activeTab === 'side_by_side'
                  ? 'bg-sky-600 text-white font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" />
              <span>Bandingkan</span>
            </button>
          )}
          <button
            onClick={() => setActiveTab('gradcam')}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg transition-colors ${
              activeTab === 'gradcam'
                ? 'bg-sky-600 text-white font-medium'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Grad-CAM</span>
          </button>
          {lungMaskImageSrc && (
            <button
              onClick={() => setActiveTab('lung_mask')}
              className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg transition-colors ${
                activeTab === 'lung_mask'
                  ? 'bg-sky-600 text-white font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Scan className="w-3.5 h-3.5" />
              <span>Mask Paru</span>
            </button>
          )}
          <button
            onClick={() => setActiveTab('original')}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg transition-colors ${
              activeTab === 'original'
                ? 'bg-sky-600 text-white font-medium'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Asli</span>
          </button>
        </div>
      </div>

      <div className="p-6">
        {activeTab === 'side_by_side' && lungMaskImageSrc ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <div className="text-xs font-medium text-emerald-400 text-center uppercase tracking-wider">
                Stage 1: Segmentasi Paru U-Net & ROI
              </div>
              <div className="relative aspect-square rounded-xl overflow-hidden border border-slate-700 bg-black">
                <img
                  src={lungMaskImageSrc}
                  alt="Stage 1 Lung Segmentation"
                  className="w-full h-full object-contain"
                />
              </div>
            </div>
            <div className="space-y-2">
              <div className="text-xs font-medium text-rose-400 text-center uppercase tracking-wider">
                Stage 2: M-GAP Grad-CAM ({predictedLabel || 'Prediksi'})
              </div>
              <div className="relative aspect-square rounded-xl overflow-hidden border border-slate-700 bg-black">
                <img
                  src={gradcamImageSrc}
                  alt="Stage 2 M-GAP Grad-CAM"
                  className="w-full h-full object-contain"
                />
              </div>
            </div>
          </div>
        ) : (
          <div className="relative w-full max-w-xl mx-auto aspect-square rounded-xl overflow-hidden border border-slate-700 bg-black">
            <img
              src={
                activeTab === 'gradcam'
                  ? gradcamImageSrc
                  : activeTab === 'lung_mask' && lungMaskImageSrc
                  ? lungMaskImageSrc
                  : originalImageSrc
              }
              alt="Radiology Visualization"
              className="w-full h-full object-contain"
            />
          </div>
        )}

        <p className="mt-4 text-xs text-slate-400 text-center max-w-2xl mx-auto">
          <strong>Stage 1 (Kontur Hijau)</strong> memisahkan parenkim paru-paru dan menetralkan area luar (bahu &
          marker huruf sudut). <strong>Stage 2 Grad-CAM (Merah/Kuning)</strong> menyorot wilayah lesi paru yang paling
          berpengaruh terhadap klasifikasi AI.
        </p>
      </div>
    </div>
  );
}
