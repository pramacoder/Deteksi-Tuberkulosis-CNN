"use client";

import React, { useCallback, useRef, useState } from "react";
import { UploadCloud, FileImage, X, Replace } from "lucide-react";

interface UploadZoneProps {
  onFileSelect: (file: File | null) => void;
  selectedFile: File | null;
  previewUrl: string | null;
  isLoading: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function UploadZone({
  onFileSelect,
  selectedFile,
  previewUrl,
  isLoading,
}: UploadZoneProps) {
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  const handleFile = useCallback(
    (file: File) => {
      if (!file.type.startsWith("image/")) {
        return;
      }
      onFileSelect(file);
    },
    [onFileSelect]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      setDragActive(false);
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
      }
    },
    [handleFile]
  );

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  const triggerPicker = () => {
    if (!isLoading) {
      inputRef.current?.click();
    }
  };

  const handleClear = () => {
    if (inputRef.current) {
      inputRef.current.value = "";
    }
    onFileSelect(null);
  };

  return (
    <div className="w-full">
      <input
        ref={inputRef}
        type="file"
        aria-label="Unggah citra Chest X-Ray"
        className="sr-only"
        onChange={handleChange}
        accept="image/png,image/jpeg,image/webp"
        disabled={isLoading}
      />

      {!selectedFile ? (
        <button
          type="button"
          onClick={triggerPicker}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          disabled={isLoading}
          className={`group w-full flex flex-col items-center justify-center rounded-xl border border-dashed px-5 py-8 text-center transition-[border-color,background-color,transform] duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 focus-visible:ring-offset-2 focus-visible:ring-offset-[#111317] enabled:active:scale-[0.99] cursor-pointer ${
            dragActive
              ? "border-teal-400 bg-teal-500/10"
              : "border-white/15 bg-[#171A20] hover:border-teal-400/60 hover:bg-[#1B1F27]"
          }`}
        >
          <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-lg border border-white/10 bg-[#111317] text-zinc-300 transition-colors duration-150 group-hover:border-teal-400/40 group-hover:text-teal-300">
            <UploadCloud className="h-5 w-5" strokeWidth={1.75} />
          </div>
          <p className="text-sm font-medium text-zinc-100">
            Pilih citra Chest X-Ray atau seret ke sini
          </p>
          <p className="mt-1 text-xs text-zinc-400">
            Mendukung PNG, JPG, JPEG, WebP · Proyeksi PA/AP
          </p>
        </button>
      ) : (
        <div
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          className={`rounded-xl border p-2.5 transition-colors duration-150 ${
            dragActive
              ? "border-teal-400 bg-teal-500/10"
              : "border-white/10 bg-[#171A20]"
          }`}
        >
          <div className="flex items-center gap-3">
            {previewUrl ? (
              <div className="relative h-14 w-14 shrink-0 overflow-hidden rounded-lg bg-black outline-1 -outline-offset-1 outline-white/10">
                <img
                  src={previewUrl}
                  alt="Thumbnail Chest X-Ray"
                  className="h-full w-full object-cover"
                />
              </div>
            ) : (
              <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-lg bg-[#111317] text-zinc-400">
                <FileImage className="h-5 w-5" strokeWidth={1.75} />
              </div>
            )}

            <div className="min-w-0 flex-1">
              <p
                className="truncate text-sm font-medium text-zinc-100"
                title={selectedFile.name}
              >
                {selectedFile.name}
              </p>
              <p className="mt-0.5 text-xs text-zinc-400 tabular-nums">
                {formatBytes(selectedFile.size)} ·{" "}
                {(selectedFile.type.replace("image/", "") || "image").toUpperCase()}
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onClick={triggerPicker}
                disabled={isLoading}
                title="Ganti citra"
                aria-label="Ganti citra X-Ray"
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-[#111317] text-zinc-300 transition-[background-color,color,transform] duration-150 hover:bg-white/10 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-400/80 enabled:active:scale-[0.96] disabled:opacity-40 cursor-pointer"
              >
                <Replace className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
              <button
                type="button"
                onClick={handleClear}
                disabled={isLoading}
                title="Hapus citra"
                aria-label="Hapus citra X-Ray"
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-[#111317] text-zinc-400 transition-[background-color,color,transform] duration-150 hover:border-rose-500/40 hover:bg-rose-500/15 hover:text-rose-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-400/80 enabled:active:scale-[0.96] disabled:opacity-40 cursor-pointer"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.75} />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
