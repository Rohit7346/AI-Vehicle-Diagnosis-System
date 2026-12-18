import React, { useState, useRef } from 'react';
import { UploadCloud, Image as ImageIcon, Sliders, AlertCircle, Loader2, Trash2, FileCheck } from 'lucide-react';

const MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024;
const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];

export default function ImageUploader({
  onDiagnose,
  isLoading,
  uploadProgress = 0,
  processingStage = '',
  onImageChange = () => {},
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [imageDimensions, setImageDimensions] = useState(null);
  const [componentConf, setComponentConf] = useState(0.25);
  const [defectConf, setDefectConf] = useState(0.20);
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState(null);
  const fileInputRef = useRef(null);

  const applySelectedFile = (file) => {
    setValidationError(null);
    if (!file) return;

    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!ALLOWED_MIME_TYPES.includes(file.type) && !ALLOWED_EXTENSIONS.includes(ext)) {
      setValidationError(
        `Unsupported file format "${file.type || ext}". Supported formats: JPEG (.jpg, .jpeg), PNG (.png), WEBP (.webp).`,
      );
      return;
    }
    if (file.size === 0) {
      setValidationError('Selected file is empty (0 bytes). Please upload a valid vehicle photo.');
      return;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      setValidationError(
        `File size (${(file.size / (1024 * 1024)).toFixed(2)} MB) exceeds the 25 MB limit.`,
      );
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(url);

    const img = new Image();
    img.onload = () => {
      const dims = { width: img.naturalWidth, height: img.naturalHeight };
      setImageDimensions(dims);
      onImageChange({ file, previewUrl: url, dimensions: dims });
    };
    img.onerror = () => {
      setValidationError('The selected file could not be decoded as a valid browser image.');
    };
    img.src = url;
  };

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageDimensions(null);
    setValidationError(null);
    onImageChange(null);
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) applySelectedFile(file);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (isLoading) return;
    const file = e.dataTransfer.files?.[0];
    if (file) applySelectedFile(file);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!selectedFile || isLoading) return;
    onDiagnose(selectedFile, { componentConf, defectConf, previewUrl, imageDimensions });
  };

  return (
    <div className="bg-slate-800/40 border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
          <UploadCloud className="w-4 h-4 text-blue-400" />
          <span>Vehicle Inspection Image Ingestion</span>
        </h3>
        {selectedFile && !isLoading && (
          <button
            type="button"
            onClick={handleClear}
            className="flex items-center space-x-1 text-xs text-rose-400 hover:text-rose-300 transition"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Remove</span>
          </button>
        )}
      </div>

      {validationError && (
        <div className="p-3 bg-rose-950/40 border border-rose-800/80 rounded-lg flex items-start space-x-2 text-xs text-rose-300">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span>{validationError}</span>
        </div>
      )}

      <form onSubmit={handleSubmit} className="space-y-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!isLoading) setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => {
            if (!isLoading) fileInputRef.current?.click();
          }}
          className={`border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition ${
            isDragging
              ? 'border-blue-500 bg-blue-950/20'
              : 'border-slate-700 hover:border-blue-500 bg-slate-900/40 hover:bg-slate-900/80'
          } ${isLoading ? 'opacity-65 cursor-not-allowed' : ''}`}
        >
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileChange}
            accept="image/jpeg,image/png,image/webp"
            disabled={isLoading}
            className="hidden"
          />

          {previewUrl ? (
            <div className="flex flex-col items-center">
              <img
                src={previewUrl}
                alt="Selected inspection preview"
                className="max-h-52 rounded-lg object-contain border border-slate-700 shadow-md mb-2"
              />
              <div className="flex items-center space-x-1.5 text-xs text-slate-300 font-medium">
                <FileCheck className="w-4 h-4 text-emerald-400" />
                <span className="truncate max-w-xs">{selectedFile?.name}</span>
                <span className="text-slate-500 font-mono">
                  ({((selectedFile?.size || 0) / (1024 * 1024)).toFixed(2)} MB)
                </span>
                {imageDimensions && (
                  <span className="text-[11px] text-blue-400 font-mono">
                    [{imageDimensions.width}&times;{imageDimensions.height}]
                  </span>
                )}
              </div>
              <span className="text-[11px] text-blue-400 mt-1">Click or drag another image to replace</span>
            </div>
          ) : (
            <div className="flex flex-col items-center py-4">
              <div className="p-3 bg-slate-800 text-slate-400 rounded-full mb-3">
                <ImageIcon className="w-8 h-8" />
              </div>
              <p className="text-sm font-medium text-slate-200">
                Click to browse or drag &amp; drop engine-bay / battery photo
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Supports High-Res JPEG, PNG, WEBP (Max 25 MB)
              </p>
            </div>
          )}
        </div>

        {/* Dual Threshold Controls */}
        <div className="space-y-2.5 p-3.5 bg-slate-900/60 rounded-lg border border-slate-800 text-xs">
          <div className="flex items-center justify-between gap-2">
            <label className="text-slate-300 font-medium flex items-center space-x-1.5">
              <Sliders className="w-3.5 h-3.5 text-cyan-400" />
              <span>Model 1 Component Cutoff:</span>
              <span className="font-mono text-cyan-300">{(componentConf * 100).toFixed(0)}%</span>
            </label>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              value={componentConf}
              disabled={isLoading}
              onChange={(e) => setComponentConf(parseFloat(e.target.value))}
              className="w-36 accent-cyan-500 cursor-pointer"
            />
          </div>

          <div className="flex items-center justify-between gap-2">
            <label className="text-slate-300 font-medium flex items-center space-x-1.5">
              <Sliders className="w-3.5 h-3.5 text-rose-400" />
              <span>Model 2 Corrosion Cutoff:</span>
              <span className="font-mono text-rose-300">{(defectConf * 100).toFixed(0)}%</span>
            </label>
            <input
              type="range"
              min="0.10"
              max="0.80"
              step="0.05"
              value={defectConf}
              disabled={isLoading}
              onChange={(e) => setDefectConf(parseFloat(e.target.value))}
              className="w-36 accent-rose-500 cursor-pointer"
            />
          </div>
          <p className="text-[11px] text-slate-400">
            Validated defaults: Model 1 at 25%, Model 2 terminal corrosion at 20% (NMS IoU 0.45).
          </p>
        </div>

        {/* Upload / Inference Progress */}
        {isLoading && (
          <div className="p-3 bg-blue-950/30 border border-blue-800/60 rounded-lg space-y-2 text-xs">
            <div className="flex items-center justify-between text-blue-200 font-medium">
              <span>{processingStage || 'Executing Two-Stage Inspection...'}</span>
              <span className="font-mono">{uploadProgress}%</span>
            </div>
            <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-500 transition-all duration-200"
                style={{ width: `${Math.max(10, uploadProgress)}%` }}
              />
            </div>
          </div>
        )}

        <button
          type="submit"
          disabled={!selectedFile || isLoading}
          className={`w-full py-2.5 px-4 rounded-lg text-sm font-semibold flex items-center justify-center space-x-2 transition ${
            !selectedFile || isLoading
              ? 'bg-slate-800 text-slate-500 cursor-not-allowed'
              : 'bg-blue-600 hover:bg-blue-500 text-white shadow-lg shadow-blue-600/30'
          }`}
        >
          {isLoading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Running Component &amp; Corrosion Inspection...</span>
            </>
          ) : (
            <>
              <UploadCloud className="w-4 h-4" />
              <span>Run Vehicle &amp; Battery Inspection</span>
            </>
          )}
        </button>
      </form>
    </div>
  );
}
