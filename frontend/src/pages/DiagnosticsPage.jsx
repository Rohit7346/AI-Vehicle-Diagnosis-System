import React, { useState, useEffect, useCallback } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Wrench,
  Zap,
} from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import DetectionViewer from '../components/DetectionViewer';
import apiService from '../services/api';

export default function DiagnosticsPage({ systemHealth }) {
  const [inspectionStatus, setInspectionStatus] = useState(null);
  const [lastPayload, setLastPayload] = useState(null);
  const [activeFileInfo, setActiveFileInfo] = useState(null);
  const [report, setReport] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [processingStage, setProcessingStage] = useState('');
  const [errorNotice, setErrorNotice] = useState(null);
  const [hoveredId, setHoveredId] = useState(null);
  const [selectedId, setSelectedId] = useState(null);

  const fetchStatus = useCallback(async () => {
    const res = await apiService.getInspectionStatus();
    if (res.success) setInspectionStatus(res.data);
  }, []);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  const compLoaded =
    inspectionStatus?.component_detector?.loaded ?? systemHealth?.models?.component_detector?.loaded ?? false;
  const defectLoaded =
    inspectionStatus?.battery_defect_detector?.loaded ?? systemHealth?.models?.battery_defect_detector?.loaded ?? false;
  const pipelineReady = compLoaded && defectLoaded;

  const handleDiagnose = async (file, opts) => {
    setLastPayload({ file, opts });
    setActiveFileInfo({ previewUrl: opts.previewUrl, dimensions: opts.imageDimensions });
    setIsLoading(true);
    setUploadProgress(0);
    setProcessingStage('Uploading inspection image & running Model 1 (Components)...');
    setErrorNotice(null);
    setReport(null);

    const res = await apiService.inspectVehicleImage(
      file,
      opts.componentConf,
      opts.defectConf,
      (pct) => {
        setUploadProgress(pct);
        if (pct >= 100) {
          setProcessingStage('Cropping detected batteries & running Model 2 (Terminal Corrosion)...');
        }
      },
    );

    setIsLoading(false);
    setProcessingStage('');

    if (res.success) {
      setReport(res.data);
    } else {
      setErrorNotice({
        status: res.status,
        error: res.error,
        actionRequired: res.actionRequired,
        details: res.details,
      });
    }
  };

  const handleRetry = () => {
    if (lastPayload?.file) {
      handleDiagnose(lastPayload.file, lastPayload.opts);
    }
  };

  const statusCode = report?.inference_status?.diagnosis_status;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <h2 className="text-xl font-bold text-white tracking-tight">
              Two-Stage Vehicle &amp; Battery Defect Inspection
            </h2>
            <span className="px-2 py-0.5 bg-emerald-950/60 border border-emerald-800 text-emerald-300 font-mono text-[11px] rounded">
              Model 1 + Model 2
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Localizes 4 engine-bay components (Model 1), crops each battery region, and inspects terminals for visible corrosion (Model 2).
          </p>
        </div>

        <div className="flex items-center space-x-2 shrink-0">
          <button
            onClick={fetchStatus}
            className="p-2 bg-slate-900 hover:bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-800 rounded-lg transition"
            title="Refresh pipeline status"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
          <div className="px-3 py-1.5 bg-slate-900 border border-slate-800 rounded-lg flex items-center space-x-2 text-xs">
            <Cpu className="w-4 h-4 text-slate-400" />
            <span className="text-slate-300 font-medium">Pipeline:</span>
            {pipelineReady ? (
              <span className="flex items-center space-x-1 text-emerald-400 font-semibold">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Model 1 &amp; 2 Ready</span>
              </span>
            ) : (
              <span className="flex items-center space-x-1 text-amber-400 font-semibold">
                <AlertTriangle className="w-3.5 h-3.5" />
                <span>Unavailable / Check Backend</span>
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Backend / Model Unavailable Warning */}
      {!systemHealth && (
        <div className="p-4 bg-amber-950/30 border border-amber-800/80 rounded-xl flex items-start space-x-3 text-xs text-amber-200">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <h4 className="font-bold text-amber-100 text-sm">Backend Service Unavailable</h4>
            <p className="text-amber-300 mt-0.5">
              Unable to reach the FastAPI inspection server. Ensure the backend is running on port 8000 before submitting images.
            </p>
          </div>
        </div>
      )}

      {systemHealth && !pipelineReady && (
        <div className="p-4 bg-amber-950/30 border border-amber-800/80 rounded-xl flex items-start space-x-3 text-xs text-amber-200">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <h4 className="font-bold text-amber-100 text-sm">Required Model Weights Unavailable</h4>
            <p className="text-amber-300 mt-0.5">
              One or both trained checkpoints (Stage 4 components / Stage 5 terminal_corrosion) are not currently loaded on the backend.
            </p>
          </div>
        </div>
      )}

      {/* API Error Notice */}
      {errorNotice && (
        <div className="p-4 bg-rose-950/40 border border-rose-800/80 rounded-xl flex items-start space-x-3 text-xs text-rose-300">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1.5 flex-1">
            <div className="flex items-center justify-between">
              <h4 className="font-bold text-rose-200 text-sm">
                Inspection Failed (HTTP {errorNotice.status || 'Network Error'})
              </h4>
              {lastPayload && (
                <button
                  onClick={handleRetry}
                  className="px-2.5 py-1 bg-rose-900/60 hover:bg-rose-800 text-rose-200 border border-rose-700 rounded text-xs flex items-center space-x-1 transition font-medium"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Retry</span>
                </button>
              )}
            </div>
            <p className="text-rose-300 font-mono text-[11px]">{errorNotice.error}</p>
            {errorNotice.actionRequired && (
              <p className="text-rose-200 text-[11px]">{errorNotice.actionRequired}</p>
            )}
          </div>
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 space-y-5">
          <ImageUploader
            onDiagnose={handleDiagnose}
            isLoading={isLoading}
            uploadProgress={uploadProgress}
            processingStage={processingStage}
            onImageChange={(info) => {
              setActiveFileInfo(info);
              setReport(null);
              setErrorNotice(null);
            }}
          />

          {/* Processing Checklist Card */}
          <div className="p-4 bg-slate-900/60 border border-slate-800 rounded-xl text-xs space-y-2.5">
            <h4 className="font-semibold text-slate-300 flex items-center space-x-2">
              <Zap className="w-4 h-4 text-emerald-400" />
              <span>Two-Stage Inference Flow</span>
            </h4>
            <div className="space-y-1.5 text-[11px] text-slate-400">
              <div className="flex items-center justify-between">
                <span>Stage 1 (Model 1): Component Localization</span>
                <span className={compLoaded ? 'text-emerald-400 font-mono' : 'text-amber-400 font-mono'}>
                  {compLoaded ? '4 Classes Ready' : 'Offline'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Stage 2 (ROI Crop + Model 2): Terminal Corrosion</span>
                <span className={defectLoaded ? 'text-emerald-400 font-mono' : 'text-amber-400 font-mono'}>
                  {defectLoaded ? 'Conf 0.20 / IoU 0.45' : 'Offline'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Coordinate Mapping: Crop &rarr; Full Image</span>
                <span className="text-blue-300 font-mono">Original Pixel Frame</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Visual Bounding Boxes & Diagnosis Summary */}
        <div className="lg:col-span-7 space-y-6">
          {report && activeFileInfo?.previewUrl ? (
            <>
              <DetectionViewer
                imageUrl={activeFileInfo.previewUrl}
                imageDimensions={activeFileInfo.dimensions || report.image}
                detections={report.components}
                defects={report.visible_defects}
                showDefectToggle={true}
                hoveredId={hoveredId}
                onHoverDetection={setHoveredId}
                selectedId={selectedId}
                onSelectDetection={setSelectedId}
              />

              {/* Diagnosis Summary Card */}
              <div className="bg-slate-800/40 border border-slate-800 rounded-xl p-5 shadow-sm space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-800">
                  <div>
                    <div className="flex items-center space-x-2">
                      <span className="font-mono text-xs text-blue-400 bg-blue-950/60 px-2 py-0.5 rounded border border-blue-900">
                        ID: {report.inspection_id}
                      </span>
                      <span className="text-xs text-slate-400 font-mono">
                        {report.inference_status.inference_latency_ms.toFixed(1)} ms ({report.inference_status.device})
                      </span>
                    </div>
                    <h3 className="text-base font-bold text-white mt-1.5">
                      Integrated Diagnosis Summary
                    </h3>
                  </div>

                  {/* Primary Corrosion Status Pill */}
                  {statusCode === 'visual_inspection_required' && (
                    <span className="px-3 py-1.5 rounded-lg bg-rose-950/70 border border-rose-500/70 text-rose-200 text-xs font-bold flex items-center space-x-1.5">
                      <ShieldAlert className="w-4 h-4 text-rose-400" />
                      <span>Terminal Corrosion Detected</span>
                    </span>
                  )}
                  {statusCode === 'no_visible_defect_detected' && (
                    <span className="px-3 py-1.5 rounded-lg bg-emerald-950/70 border border-emerald-500/70 text-emerald-200 text-xs font-bold flex items-center space-x-1.5">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      <span>No Visible Corrosion Detected</span>
                    </span>
                  )}
                  {statusCode === 'battery_not_detected' && (
                    <span className="px-3 py-1.5 rounded-lg bg-amber-950/70 border border-amber-500/70 text-amber-200 text-xs font-bold flex items-center space-x-1.5">
                      <AlertTriangle className="w-4 h-4 text-amber-400" />
                      <span>No Battery Detected</span>
                    </span>
                  )}
                </div>

                {/* Key Status Metrics */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                    <span className="text-[11px] text-slate-400 block">Components</span>
                    <span className="text-lg font-bold text-white">{report.summary.total_components}</span>
                  </div>
                  <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                    <span className="text-[11px] text-slate-400 block">Battery Status</span>
                    <span className={`text-sm font-bold ${report.inference_status.battery_detected ? 'text-emerald-400' : 'text-amber-400'}`}>
                      {report.inference_status.battery_detected
                        ? `${report.inference_status.batteries_inspected} Detected`
                        : 'Not Detected'}
                    </span>
                  </div>
                  <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                    <span className="text-[11px] text-slate-400 block">Terminal Corrosion</span>
                    <span className={`text-lg font-bold ${report.summary.total_defects > 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                      {report.summary.total_defects}
                    </span>
                  </div>
                  <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                    <span className="text-[11px] text-slate-400 block">Top Defect Conf</span>
                    <span className="text-lg font-mono font-bold text-slate-200">
                      {report.visible_defects.length > 0
                        ? `${(report.visible_defects[0].confidence * 100).toFixed(1)}%`
                        : '--'}
                    </span>
                  </div>
                </div>

                {/* Inspection Recommendation */}
                <div className="p-3.5 bg-slate-900/80 border border-slate-700/80 rounded-lg flex items-start space-x-2.5 text-xs">
                  <Wrench className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-semibold text-slate-200 block">Inspection Recommendation</span>
                    <p className="text-slate-300 mt-0.5">{report.recommendation}</p>
                  </div>
                </div>

                {/* Detected Corrosion Details */}
                {report.visible_defects.length > 0 && (
                  <div className="space-y-2">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-rose-300">
                      Mapped Corrosion Detections ({report.visible_defects.length})
                    </h4>
                    {report.visible_defects.map((d) => (
                      <div
                        key={d.defect_id}
                        onMouseEnter={() => setHoveredId(d.defect_id)}
                        onMouseLeave={() => setHoveredId(null)}
                        className="p-3 bg-rose-950/20 border border-rose-800/60 rounded-lg flex flex-wrap items-center justify-between gap-2 text-xs"
                      >
                        <div className="flex items-center space-x-2">
                          <span className="w-2 h-2 rounded-full bg-rose-400" />
                          <span className="font-semibold text-rose-200">terminal_corrosion</span>
                          <span className="text-[11px] text-slate-400">on {d.battery_component_id}</span>
                        </div>
                        <div className="flex items-center space-x-3 font-mono text-[11px]">
                          <span className="text-rose-300 font-bold">{(d.confidence * 100).toFixed(1)}%</span>
                          <span className="text-slate-400">bbox: [{d.bbox.map((v) => Math.round(v)).join(', ')}]</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* Detected Components List */}
                <div className="space-y-2">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center space-x-1.5">
                    <Layers className="w-4 h-4 text-blue-400" />
                    <span>Detected Components ({report.components.length})</span>
                  </h4>
                  {report.components.length === 0 ? (
                    <p className="text-xs text-slate-500">No target components exceeded confidence threshold.</p>
                  ) : (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {report.components.map((c) => (
                        <div
                          key={c.component_id}
                          onMouseEnter={() => setHoveredId(c.component_id)}
                          onMouseLeave={() => setHoveredId(null)}
                          className="p-2.5 bg-slate-900/60 border border-slate-800 rounded-lg flex items-center justify-between text-xs"
                        >
                          <span className="font-medium text-slate-200 capitalize">{c.name.replace(/_/g, ' ')}</span>
                          <span className="font-mono text-blue-300">{(c.confidence * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Prototype Limitation Disclaimer */}
                <p className="text-[11px] text-slate-500 pt-3 border-t border-slate-800/80">
                  {report.disclaimer}
                </p>
              </div>
            </>
          ) : (
            <div className="bg-slate-800/20 border border-dashed border-slate-800 rounded-xl p-12 text-center text-slate-500 space-y-2">
              <p className="text-sm font-medium text-slate-300">No Active Vehicle Inspection Report</p>
              <p className="text-xs text-slate-500 max-w-md mx-auto">
                Upload an engine-bay or battery image on the left to execute Model 1 component localization and Model 2 terminal corrosion analysis.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
