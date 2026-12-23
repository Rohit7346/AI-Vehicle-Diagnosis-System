import React, { useState, useRef, useEffect } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  CheckCircle2,
  FileCheck,
  Image as ImageIcon,
  Info,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  UploadCloud,
  Wrench,
  Zap,
  AlertCircle,
  AlertTriangle,
} from 'lucide-react';
import DetectionViewer from './DetectionViewer';

const MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024;
const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];

const WORKFLOW_STEPS = [
  { id: 1, title: 'Vehicle Component Detection' },
  { id: 2, title: 'Selected Battery' },
  { id: 3, title: 'Battery Photo Capture / Upload' },
  { id: 4, title: 'Corrosion Inspection Results' },
];

export function TwoStageStepper({ currentStep, onNavigateStep, hasSelectedBattery, hasBatteryResult }) {
  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-3.5">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
        {WORKFLOW_STEPS.map((step) => {
          const isActive = currentStep === step.id;
          const isDone = currentStep > step.id;
          const canClick =
            step.id === 1 ||
            (step.id === 2 && hasSelectedBattery) ||
            (step.id === 3 && hasSelectedBattery) ||
            (step.id === 4 && hasBatteryResult);

          return (
            <button
              key={step.id}
              type="button"
              disabled={!canClick}
              onClick={() => canClick && onNavigateStep(step.id)}
              className={`flex items-center space-x-2.5 px-3 py-2 rounded-lg border text-left transition text-xs ${
                isActive
                  ? 'bg-blue-600/20 border-blue-500 text-white shadow-sm'
                  : isDone
                  ? 'bg-emerald-950/30 border-emerald-800/70 text-emerald-300 hover:border-emerald-600'
                  : canClick
                  ? 'bg-slate-950/60 border-slate-800 text-slate-300 hover:border-slate-700'
                  : 'bg-slate-950/40 border-slate-800/60 text-slate-500 cursor-not-allowed'
              }`}
            >
              <span
                className={`w-6 h-6 rounded-full flex items-center justify-center font-mono font-bold text-[11px] shrink-0 ${
                  isActive
                    ? 'bg-blue-500 text-white'
                    : isDone
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-600'
                    : 'bg-slate-800 text-slate-400'
                }`}
              >
                {isDone ? '✓' : step.id}
              </span>
              <span className="font-medium leading-tight">{step.title}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function SelectedBatteryScreen({
  sourceImageUrl,
  sourceDimensions,
  selectedBattery,
  onBack,
  onProceed,
}) {
  const [cropPreviewUrl, setCropPreviewUrl] = useState(null);

  useEffect(() => {
    if (!sourceImageUrl || !selectedBattery?.box_pixels) {
      setCropPreviewUrl(null);
      return;
    }

    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const { x_min, y_min, x_max, y_max } = selectedBattery.box_pixels;
      const bw = Math.max(1, x_max - x_min);
      const bh = Math.max(1, y_max - y_min);
      const padX = Math.round(bw * 0.08);
      const padY = Math.round(bh * 0.08);
      const sx = Math.max(0, x_min - padX);
      const sy = Math.max(0, y_min - padY);
      const ex = Math.min(img.naturalWidth, x_max + padX);
      const ey = Math.min(img.naturalHeight, y_max + padY);
      const cw = Math.max(1, ex - sx);
      const ch = Math.max(1, ey - sy);

      const canvas = document.createElement('canvas');
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(img, sx, sy, cw, ch, 0, 0, cw, ch);
        setCropPreviewUrl(canvas.toDataURL('image/jpeg', 0.92));
      }
    };
    img.src = sourceImageUrl;

    return () => {
      cancelled = true;
    };
  }, [sourceImageUrl, selectedBattery]);

  if (!selectedBattery) return null;

  const { box_pixels: bp, box_normalized: bn } = selectedBattery;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-wider text-emerald-400 font-semibold">
            Screen 2 &bull; Stage 1 Selection Confirmed
          </span>
          <h3 className="text-lg font-bold text-white mt-0.5 flex items-center space-x-2">
            <Zap className="w-5 h-5 text-emerald-400" />
            <span>Selected 12V Battery Region</span>
          </h3>
        </div>

        <button
          type="button"
          onClick={onBack}
          className="px-3.5 py-2 bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700 rounded-lg text-xs font-medium flex items-center space-x-1.5 transition"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          <span>Back to Component Detection</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-6 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Extracted Battery ROI Preview (From Stage 1)
          </h4>
          <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 flex items-center justify-center min-h-[260px]">
            {cropPreviewUrl ? (
              <img
                src={cropPreviewUrl}
                alt="Selected 12V battery crop"
                className="max-h-72 rounded border border-emerald-500/60 object-contain shadow-lg"
              />
            ) : (
              <img
                src={sourceImageUrl}
                alt="Stage 1 engine bay"
                className="max-h-72 rounded border border-slate-700 object-contain"
              />
            )}
          </div>
          <p className="text-[11px] text-slate-400">
            Next step: capture or upload a clear dedicated close-up photograph of this battery and its terminals for
            Stage 5 corrosion inspection.
          </p>
        </div>

        <div className="lg:col-span-6 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-5">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
            <div>
              <span className="font-mono text-xs text-emerald-300 bg-emerald-950/60 px-2 py-0.5 rounded border border-emerald-800">
                {selectedBattery.component_id}
              </span>
              <h4 className="text-base font-bold text-white mt-1.5">12V Battery (Class ID: 1)</h4>
            </div>
            <div className="text-right">
              <span className="text-[10px] text-slate-400 uppercase block">Stage 1 Confidence</span>
              <span className="text-xl font-black font-mono text-emerald-400">
                {(selectedBattery.confidence * 100).toFixed(1)}%
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg">
              <span className="text-[10px] text-slate-400 uppercase block">Pixel Bounding Box</span>
              <span className="font-mono text-slate-200 mt-0.5 block">
                [{bp.x_min}, {bp.y_min}, {bp.x_max}, {bp.y_max}]
              </span>
            </div>
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg">
              <span className="text-[10px] text-slate-400 uppercase block">Normalized Coords</span>
              <span className="font-mono text-slate-200 mt-0.5 block">
                [{bn.x_min.toFixed(2)}, {bn.y_min.toFixed(2)}, {bn.x_max.toFixed(2)}, {bn.y_max.toFixed(2)}]
              </span>
            </div>
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg">
              <span className="text-[10px] text-slate-400 uppercase block">Box Dimensions</span>
              <span className="font-mono text-slate-200 mt-0.5 block">
                {bp.x_max - bp.x_min} &times; {bp.y_max - bp.y_min} px
              </span>
            </div>
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg">
              <span className="text-[10px] text-slate-400 uppercase block">Source Frame</span>
              <span className="font-mono text-slate-200 mt-0.5 block">
                {sourceDimensions?.width || '--'} &times; {sourceDimensions?.height || '--'} px
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onProceed}
            className="w-full py-3 px-4 bg-blue-600 hover:bg-blue-500 text-white rounded-xl text-sm font-semibold flex items-center justify-center space-x-2 shadow-lg shadow-blue-600/30 transition"
          >
            <Camera className="w-4 h-4" />
            <span>Proceed to Battery Photo Capture / Upload</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}

export function BatteryCaptureUploadScreen({
  batteryFile,
  batteryPreviewUrl,
  batteryDimensions,
  batteryConfidence = 0.20,
  onBatteryConfidenceChange = () => {},
  onSelectBatteryFile,
  onClearBatteryFile,
  onInspectBattery,
  isLoading,
  errorNotice,
  onBackToSelected,
  onBackToComponents,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraNotice, setCameraNotice] = useState(null);

  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  };

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const handleStartCamera = async () => {
    setCameraNotice(null);
    setValidationError(null);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraNotice(
        'Live browser camera API is unavailable in this environment. Use file upload below to select a battery photograph.',
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      });
    } catch (err) {
      const reason =
        err?.name === 'NotAllowedError'
          ? 'Camera permission was denied.'
          : err?.name === 'NotFoundError'
          ? 'No camera hardware was found on this device.'
          : `Camera could not be started (${err?.message || 'permission or device error'}).`;
      setCameraNotice(`${reason} Falling back seamlessly to file upload.`);
      stopCamera();
    }
  };

  const handleCaptureFrame = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setCameraNotice('Camera stream is not ready yet; wait a moment or use file upload.');
      return;
    }

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const capturedFile = new File([blob], `battery_capture_${Date.now()}.jpg`, { type: 'image/jpeg' });
        stopCamera();
        onSelectBatteryFile(capturedFile);
      },
      'image/jpeg',
      0.92,
    );
  };

  const validateAndAccept = (file) => {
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
      setValidationError('Selected file is empty (0 bytes). Please upload a valid battery photograph.');
      return;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      setValidationError(
        `File size (${(file.size / (1024 * 1024)).toFixed(2)} MB) exceeds the 25 MB limit.`,
      );
      return;
    }
    stopCamera();
    onSelectBatteryFile(file);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-wider text-blue-400 font-semibold">
            Screen 3 &bull; Stage 2 Input Acquisition
          </span>
          <h3 className="text-lg font-bold text-white mt-0.5 flex items-center space-x-2">
            <Camera className="w-5 h-5 text-blue-400" />
            <span>Battery Photo Capture / Upload</span>
          </h3>
        </div>

        <div className="flex items-center space-x-2">
          <button
            type="button"
            onClick={() => {
              stopCamera();
              onBackToSelected();
            }}
            className="px-3 py-2 bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700 rounded-lg text-xs font-medium flex items-center space-x-1.5 transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back to Selected Battery</span>
          </button>
          <button
            type="button"
            onClick={() => {
              stopCamera();
              onBackToComponents();
            }}
            className="px-3 py-2 bg-slate-900 hover:bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-800 rounded-lg text-xs font-medium transition"
          >
            Component Detection
          </button>
        </div>
      </div>

      {cameraNotice && (
        <div className="p-3.5 bg-amber-950/30 border border-amber-800/80 rounded-xl flex items-start space-x-2.5 text-xs text-amber-200">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <span>{cameraNotice}</span>
        </div>
      )}

      {validationError && (
        <div className="p-3.5 bg-rose-950/40 border border-rose-800/80 rounded-xl flex items-start space-x-2.5 text-xs text-rose-300">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span>{validationError}</span>
        </div>
      )}

      {errorNotice && (
        <div className="p-4 bg-rose-950/40 border border-rose-800/80 rounded-xl flex items-start space-x-3 text-xs text-rose-300">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1 flex-1">
            <h4 className="font-bold text-rose-200 text-sm">
              Battery Inspection Request Failed (HTTP {errorNotice.status || 'Network Error'})
            </h4>
            <p className="font-mono text-[11px] text-rose-300">{errorNotice.error}</p>
            {errorNotice.actionRequired && <p className="text-rose-200 text-[11px]">{errorNotice.actionRequired}</p>}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Camera + File Upload */}
        <div className="lg:col-span-6 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
            <span className="text-sm font-semibold text-slate-200">Acquire Dedicated Battery Photo</span>
            {!cameraActive ? (
              <button
                type="button"
                disabled={isLoading}
                onClick={handleStartCamera}
                className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-blue-300 border border-slate-700 rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition"
              >
                <Camera className="w-3.5 h-3.5" />
                <span>Use Camera</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={stopCamera}
                className="px-3 py-1.5 bg-rose-950/60 hover:bg-rose-900 text-rose-300 border border-rose-800 rounded-lg text-xs font-semibold transition"
              >
                Cancel Camera
              </button>
            )}
          </div>

          {cameraActive ? (
            <div className="space-y-3">
              <div className="rounded-xl overflow-hidden border border-blue-500/60 bg-black">
                <video ref={videoRef} autoPlay playsInline muted className="w-full max-h-72 object-contain mx-auto" />
              </div>
              <button
                type="button"
                onClick={handleCaptureFrame}
                className="w-full py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-sm font-semibold flex items-center justify-center space-x-2 transition"
              >
                <Camera className="w-4 h-4" />
                <span>Capture Photo</span>
              </button>
            </div>
          ) : (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                if (!isLoading) setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                if (!isLoading && e.dataTransfer.files?.[0]) validateAndAccept(e.dataTransfer.files[0]);
              }}
              onClick={() => !isLoading && fileInputRef.current?.click()}
              className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition ${
                isDragging
                  ? 'border-blue-500 bg-blue-950/20'
                  : 'border-slate-700 hover:border-blue-500 bg-slate-950/50 hover:bg-slate-950/80'
              } ${isLoading ? 'opacity-60 cursor-not-allowed' : ''}`}
            >
              <input
                type="file"
                ref={fileInputRef}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) validateAndAccept(f);
                  if (fileInputRef.current) fileInputRef.current.value = '';
                }}
                accept="image/jpeg,image/png,image/webp"
                disabled={isLoading}
                className="hidden"
              />
              <div className="flex flex-col items-center space-y-2.5">
                <div className="p-3 bg-slate-800 text-blue-400 rounded-full">
                  <UploadCloud className="w-7 h-7" />
                </div>
                <p className="text-sm font-medium text-slate-200">
                  Click to upload or drag &amp; drop battery photograph
                </p>
                <p className="text-xs text-slate-400">
                  Close-up showing 12V battery terminals &bull; JPEG, PNG, WEBP (Max 25 MB)
                </p>
              </div>
            </div>
          )}

          <div className="p-3.5 bg-slate-950/60 border border-slate-800 rounded-lg text-[11px] text-slate-400 space-y-2.5">
            <div className="flex justify-between items-center">
              <span>Stage 5 Model:</span>
              <span className="font-mono text-slate-200">YOLOv8n (terminal_corrosion)</span>
            </div>
            <div className="flex justify-between items-center">
              <span>Operating Configuration:</span>
              <span
                className={`font-mono font-semibold ${
                  batteryConfidence < 0.20 ? 'text-amber-300' : 'text-emerald-300'
                }`}
              >
                Conf {batteryConfidence.toFixed(2)} &bull; IoU 0.45 &bull; 640px
              </span>
            </div>
            <div className="pt-2 border-t border-slate-800/80 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-slate-300 font-medium">Detection Sensitivity:</span>
                <span className="text-[10px] font-mono text-slate-500">Default: 20%</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={isLoading}
                  onClick={() => onBatteryConfidenceChange(0.20)}
                  className={`px-2.5 py-2 rounded-lg border text-left transition ${
                    Math.abs(batteryConfidence - 0.20) < 0.005
                      ? 'bg-emerald-950/50 border-emerald-500/80 text-emerald-200'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  <span className="block font-semibold text-[11px]">Standard (20%)</span>
                  <span className="block text-[10px] opacity-80">Production default</span>
                </button>
                <button
                  type="button"
                  disabled={isLoading}
                  onClick={() => onBatteryConfidenceChange(0.15)}
                  className={`px-2.5 py-2 rounded-lg border text-left transition ${
                    Math.abs(batteryConfidence - 0.15) < 0.005
                      ? 'bg-amber-950/50 border-amber-500/80 text-amber-200'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  <span className="block font-semibold text-[11px]">High Sensitivity (15%)</span>
                  <span className="block text-[10px] opacity-80">Presentation / borderline</span>
                </button>
              </div>
              <p className="text-[10px] text-slate-500 leading-snug">
                Production default stays at 0.20. Select High Sensitivity (0.15) for borderline visible corrosion during demos.
              </p>
            </div>
          </div>
        </div>

        {/* Right: Image Preview + Inspect Battery CTA */}
        <div className="lg:col-span-6 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
            <h4 className="text-sm font-semibold text-slate-200">Pre-Inspection Battery Preview</h4>
            {batteryFile && !isLoading && (
              <button
                type="button"
                onClick={onClearBatteryFile}
                className="text-xs text-amber-300 hover:text-amber-200 flex items-center space-x-1 transition"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Retake / Replace Image</span>
              </button>
            )}
          </div>

          {batteryPreviewUrl && batteryFile ? (
            <div className="space-y-4">
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-3 flex items-center justify-center">
                <img
                  src={batteryPreviewUrl}
                  alt="Battery inspection preview"
                  className="max-h-72 rounded object-contain shadow-lg"
                />
              </div>

              <div className="flex flex-wrap items-center justify-center gap-2 text-xs text-slate-300">
                <FileCheck className="w-4 h-4 text-emerald-400" />
                <span className="font-medium truncate max-w-xs">{batteryFile.name}</span>
                <span className="text-slate-500 font-mono">({(batteryFile.size / (1024 * 1024)).toFixed(2)} MB)</span>
                {batteryDimensions && (
                  <span className="text-blue-400 font-mono">
                    [{batteryDimensions.width}&times;{batteryDimensions.height}]
                  </span>
                )}
              </div>

              <button
                type="button"
                disabled={isLoading}
                onClick={onInspectBattery}
                className={`w-full py-3 px-4 rounded-xl text-sm font-semibold flex items-center justify-center space-x-2 transition ${
                  isLoading
                    ? 'bg-slate-800 text-slate-400 cursor-not-allowed'
                    : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-lg shadow-emerald-600/30'
                }`}
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Running Stage 5 Terminal Corrosion Model...</span>
                  </>
                ) : (
                  <>
                    <RefreshCw className="w-4 h-4" />
                    <span>Inspect Battery</span>
                    <ArrowRight className="w-4 h-4" />
                  </>
                )}
              </button>
            </div>
          ) : (
            <div className="bg-slate-950/50 border border-dashed border-slate-800 rounded-xl p-12 text-center text-slate-500 space-y-2">
              <ImageIcon className="w-8 h-8 mx-auto text-slate-600" />
              <p className="text-sm font-medium text-slate-300">No Battery Photograph Selected</p>
              <p className="text-xs text-slate-500">
                Capture a photo with the camera or upload a battery image on the left to enable inspection.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function BatteryResultsScreen({
  batteryPreviewUrl,
  batteryDimensions,
  result,
  onInspectAnother,
  onBackToComponents,
}) {
  const [hoveredDefectId, setHoveredDefectId] = useState(null);
  const [selectedDefectId, setSelectedDefectId] = useState(null);

  if (!result || !batteryPreviewUrl) return null;

  const detected = Boolean(result.corrosion_detected);
  const topConf =
    result.visible_defects && result.visible_defects.length > 0
      ? `${(result.visible_defects[0].confidence * 100).toFixed(1)}%`
      : '--';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-wider text-rose-400 font-semibold">
            Screen 4 &bull; Stage 5 Corrosion Output
          </span>
          <h3 className="text-lg font-bold text-white mt-0.5">Corrosion Inspection Results</h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onInspectAnother}
            className="px-3.5 py-2 bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700 rounded-lg text-xs font-medium flex items-center space-x-1.5 transition"
          >
            <Camera className="w-3.5 h-3.5" />
            <span>Inspect Another Battery Photo</span>
          </button>
          <button
            type="button"
            onClick={onBackToComponents}
            className="px-3.5 py-2 bg-blue-600 hover:bg-blue-500 text-white rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Return to Component Detection</span>
          </button>
        </div>
      </div>

      {/* Clear Outcome Banner */}
      {detected ? (
        <div className="p-4 bg-rose-950/50 border border-rose-500/70 rounded-xl flex items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <ShieldAlert className="w-6 h-6 text-rose-400 shrink-0" />
            <div>
              <h4 className="text-sm font-bold text-rose-100">{result.status_label}</h4>
              <p className="text-xs text-rose-300 mt-0.5">
                Stage 5 YOLOv8n localized {result.visible_defects.length} suspected terminal corrosion region(s) at{' '}
                {(result.confidence_threshold * 100).toFixed(0)}% cutoff
                {result.confidence_threshold < 0.20 ? ' (Presentation High Sensitivity).' : ' (Standard Default).'}
              </p>
            </div>
          </div>
          <span className="font-mono text-sm font-black text-rose-200 bg-rose-900/60 px-3 py-1 rounded border border-rose-500/60 shrink-0">
            Top Confidence: {topConf}
          </span>
        </div>
      ) : (
        <div className="p-4 bg-emerald-950/40 border border-emerald-500/60 rounded-xl flex items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <CheckCircle2 className="w-6 h-6 text-emerald-400 shrink-0" />
            <div>
              <h4 className="text-sm font-bold text-emerald-100">{result.status_label}</h4>
              <p className="text-xs text-emerald-300 mt-0.5">
                No regions exceeded the {(result.confidence_threshold * 100).toFixed(0)}% terminal corrosion cutoff.
              </p>
            </div>
          </div>
          <span className="font-mono text-xs text-emerald-300 bg-emerald-900/40 px-3 py-1 rounded border border-emerald-700/60 shrink-0">
            0 Defects
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-7">
          <DetectionViewer
            imageUrl={batteryPreviewUrl}
            imageDimensions={batteryDimensions || result.image}
            detections={[]}
            defects={result.visible_defects}
            showComponentToggles={false}
            showDefectToggle={true}
            hoveredId={hoveredDefectId}
            onHoverDetection={setHoveredDefectId}
            selectedId={selectedDefectId}
            onSelectDetection={setSelectedDefectId}
          />
        </div>

        <div className="lg:col-span-5 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-5">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
            <span className="font-mono text-xs text-blue-300 bg-blue-950/60 px-2 py-0.5 rounded border border-blue-900">
              ID: {result.inspection_id}
            </span>
            <span className="font-mono text-xs text-slate-400">
              {result.inference_latency_ms.toFixed(1)} ms ({result.device})
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg min-w-0">
              <span className="text-[10px] text-slate-400 uppercase block">Target Class (ID 0)</span>
              <span className="font-mono font-semibold text-slate-200 mt-0.5 block text-[11px] break-words">
                terminal_corrosion
              </span>
            </div>
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg min-w-0">
              <span className="text-[10px] text-slate-400 uppercase block">Sensitivity Cutoff</span>
              <span className="font-mono font-semibold text-slate-200 mt-0.5 block">
                {(result.confidence_threshold * 100).toFixed(0)}%
                {result.confidence_threshold < 0.20 ? ' (Demo)' : ' (Std)'}
              </span>
            </div>
            <div className="p-3 bg-slate-950/70 border border-slate-800 rounded-lg min-w-0">
              <span className="text-[10px] text-slate-400 uppercase block">Top Confidence</span>
              <span className={`font-mono text-lg font-black mt-0.5 block ${detected ? 'text-rose-400' : 'text-emerald-400'}`}>
                {topConf}
              </span>
            </div>
          </div>

          {result.visible_defects.length > 0 && (
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-rose-300">
                Detected Terminal Corrosion ({result.visible_defects.length})
              </h4>
              {result.visible_defects.map((def) => (
                <div
                  key={def.defect_id}
                  onMouseEnter={() => setHoveredDefectId(def.defect_id)}
                  onMouseLeave={() => setHoveredDefectId(null)}
                  onClick={() => setSelectedDefectId(def.defect_id)}
                  className="p-3 bg-rose-950/20 border border-rose-800/60 rounded-lg flex items-center justify-between text-xs cursor-pointer"
                >
                  <div>
                    <span className="font-semibold text-rose-200 block">terminal_corrosion</span>
                    <span className="font-mono text-[10px] text-slate-400">
                      bbox: [{def.bbox.map((v) => Math.round(v)).join(', ')}]
                    </span>
                  </div>
                  <span className="font-mono font-bold text-rose-300">{(def.confidence * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}

          <div className="p-3.5 bg-slate-950/70 border border-slate-800 rounded-lg flex items-start space-x-2.5 text-xs">
            <Wrench className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold text-slate-200 block">Inspection Recommendation</span>
              <p className="text-slate-300 mt-0.5 leading-relaxed">{result.recommendation}</p>
            </div>
          </div>

          <div className="p-3 bg-blue-950/20 border border-blue-900/50 rounded-lg flex items-start space-x-2 text-[11px] text-slate-400">
            <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
            <span>{result.disclaimer}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
