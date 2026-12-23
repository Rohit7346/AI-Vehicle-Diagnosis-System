import React, { useState, useEffect, useCallback } from 'react';
import {
  Layers,
  Cpu,
  AlertTriangle,
  AlertCircle,
  RefreshCw,
  CheckCircle2,
  ShieldCheck,
  RotateCcw,
  Zap,
  ArrowRight,
} from 'lucide-react';
import ComponentImageUploader from '../components/ComponentImageUploader';
import DetectionViewer from '../components/DetectionViewer';
import ComponentDetectionResults from '../components/ComponentDetectionResults';
import {
  TwoStageStepper,
  SelectedBatteryScreen,
  BatteryCaptureUploadScreen,
  BatteryResultsScreen,
} from '../components/BatteryWorkflowSteps';
import apiService from '../services/api';

export default function ComponentDetectionPage({ systemHealth }) {
  // Guided 4-Screen Presentation Workflow Step (1..4)
  const [workflowStep, setWorkflowStep] = useState(1);

  // Model and Readiness State
  const [detectorStatus, setDetectorStatus] = useState(null);
  const [isStatusLoading, setIsStatusLoading] = useState(false);

  // Stage 1 File and Image State
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [imageDimensions, setImageDimensions] = useState(null);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.25);

  // Stage 1 Inference Lifecycle State ('idle' | 'processing' | 'success' | 'error')
  const [uiState, setUiState] = useState('idle');
  const [detectionResult, setDetectionResult] = useState(null);
  const [errorNotice, setErrorNotice] = useState(null);

  // Interactive Hover/Selection State
  const [hoveredComponentId, setHoveredComponentId] = useState(null);
  const [selectedComponentId, setSelectedComponentId] = useState(null);

  // Stage 2 Separate Battery Inspection State
  const [selectedBattery, setSelectedBattery] = useState(null);
  const [batteryFile, setBatteryFile] = useState(null);
  const [batteryPreviewUrl, setBatteryPreviewUrl] = useState(null);
  const [batteryDimensions, setBatteryDimensions] = useState(null);
  const [batteryLoading, setBatteryLoading] = useState(false);
  const [batteryResult, setBatteryResult] = useState(null);
  const [batteryErrorNotice, setBatteryErrorNotice] = useState(null);
  const [batteryConfidenceThreshold, setBatteryConfidenceThreshold] = useState(0.20);

  // Fetch Component Detector Metadata
  const fetchStatus = useCallback(async () => {
    setIsStatusLoading(true);
    const res = await apiService.getComponentDetectorStatus();
    if (res.success) {
      setDetectorStatus(res.data);
    }
    setIsStatusLoading(false);
  }, []);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  // Handle Stage 1 File Selection and extract natural image dimensions
  const handleFileSelect = (file) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setErrorNotice(null);
    setDetectionResult(null);
    setSelectedBattery(null);
    setBatteryResult(null);
    setUiState('idle');
    setWorkflowStep(1);

    const img = new Image();
    img.onload = () => {
      setImageDimensions({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.src = url;
  };

  // Clear / Reset Stage 1 Image
  const handleClearImage = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (batteryPreviewUrl) URL.revokeObjectURL(batteryPreviewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageDimensions(null);
    setDetectionResult(null);
    setErrorNotice(null);
    setUiState('idle');
    setHoveredComponentId(null);
    setSelectedComponentId(null);
    setSelectedBattery(null);
    setBatteryFile(null);
    setBatteryPreviewUrl(null);
    setBatteryDimensions(null);
    setBatteryResult(null);
    setBatteryErrorNotice(null);
    setBatteryConfidenceThreshold(0.20);
    setWorkflowStep(1);
  };

  // Run Stage 1 YOLOv8 Component Detection
  const handleRunDetection = async () => {
    if (!selectedFile) return;

    setUiState('processing');
    setErrorNotice(null);
    setSelectedBattery(null);

    const res = await apiService.detectComponents(selectedFile, confidenceThreshold);

    if (res.success) {
      setDetectionResult(res.data);
      setUiState('success');
    } else {
      setErrorNotice({
        status: res.status,
        error: res.error,
        actionRequired: res.actionRequired,
        details: res.details,
      });
      setUiState('error');
    }
  };

  const handleSelectBatteryForStage2 = (batteryDet) => {
    setSelectedBattery(batteryDet);
    setSelectedComponentId(batteryDet.component_id);
    setWorkflowStep(2);
  };

  const handleSelectBatteryFile = (file) => {
    if (batteryPreviewUrl) URL.revokeObjectURL(batteryPreviewUrl);
    const url = URL.createObjectURL(file);
    setBatteryFile(file);
    setBatteryPreviewUrl(url);
    setBatteryResult(null);
    setBatteryErrorNotice(null);

    const img = new Image();
    img.onload = () => {
      setBatteryDimensions({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.src = url;
  };

  const handleClearBatteryFile = () => {
    if (batteryPreviewUrl) URL.revokeObjectURL(batteryPreviewUrl);
    setBatteryFile(null);
    setBatteryPreviewUrl(null);
    setBatteryDimensions(null);
    setBatteryResult(null);
    setBatteryErrorNotice(null);
  };

  const handleInspectBattery = async () => {
    if (!batteryFile) return;
    setBatteryLoading(true);
    setBatteryErrorNotice(null);

    const res = await apiService.inspectBatteryPhoto(batteryFile, batteryConfidenceThreshold);
    setBatteryLoading(false);

    if (res.success) {
      setBatteryResult(res.data);
      setWorkflowStep(4);
    } else {
      setBatteryErrorNotice({
        status: res.status,
        error: res.error,
        actionRequired: res.actionRequired,
        details: res.details,
      });
    }
  };

  // Retry Action
  const handleRetry = () => {
    handleRunDetection();
  };

  const isModelLoaded = detectorStatus?.loaded ?? systemHealth?.models?.component_detector?.loaded ?? true;
  const batteryDetections = (detectionResult?.detections || []).filter((d) => d.class_name === 'battery');

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <h2 className="text-xl font-bold text-white tracking-tight flex items-center space-x-2">
              <Layers className="w-5 h-5 text-blue-400" />
              <span>Two-Stage Vehicle Diagnosis Workflow</span>
            </h2>
            <span className="px-2 py-0.5 bg-blue-950/60 border border-blue-900 text-blue-300 font-mono text-[11px] rounded">
              YOLOv8 Nano
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1 max-w-2xl">
            Stage 1 locates four engine-bay components (engine bay, 12V battery, coolant reservoir, fuse box); Stage 2
            inspects a dedicated battery photograph for suspected terminal corrosion.
          </p>
        </div>

        {/* Model Status Badge */}
        <div className="flex items-center space-x-2 shrink-0">
          <button
            onClick={fetchStatus}
            disabled={isStatusLoading}
            className="p-2 bg-slate-900 hover:bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-800 rounded-lg transition"
            title="Refresh component detector status"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isStatusLoading ? 'animate-spin' : ''}`} />
          </button>
          <div className="px-3 py-1.5 bg-slate-900 border border-slate-800 rounded-lg flex items-center space-x-2 text-xs">
            <Cpu className="w-4 h-4 text-slate-400" />
            <span className="text-slate-300 font-medium">Detector:</span>
            {isModelLoaded ? (
              <span className="flex items-center space-x-1 text-emerald-400 font-semibold">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Active & Loaded</span>
              </span>
            ) : (
              <span className="flex items-center space-x-1 text-amber-400 font-semibold">
                <AlertTriangle className="w-3.5 h-3.5" />
                <span>Weights Missing (503)</span>
              </span>
            )}
          </div>
        </div>
      </div>

      {/* 4-Screen Presentation Stepper */}
      <TwoStageStepper
        currentStep={workflowStep}
        onNavigateStep={setWorkflowStep}
        hasSelectedBattery={Boolean(selectedBattery)}
        hasBatteryResult={Boolean(batteryResult)}
      />

      {/* Screen 2: Selected Battery */}
      {workflowStep === 2 && selectedBattery && (
        <SelectedBatteryScreen
          sourceImageUrl={previewUrl}
          sourceDimensions={imageDimensions || detectionResult?.image}
          selectedBattery={selectedBattery}
          onBack={() => setWorkflowStep(1)}
          onProceed={() => setWorkflowStep(3)}
        />
      )}

      {/* Screen 3: Battery Photo Capture / Upload */}
      {workflowStep === 3 && (
        <BatteryCaptureUploadScreen
          batteryFile={batteryFile}
          batteryPreviewUrl={batteryPreviewUrl}
          batteryDimensions={batteryDimensions}
          batteryConfidence={batteryConfidenceThreshold}
          onBatteryConfidenceChange={setBatteryConfidenceThreshold}
          onSelectBatteryFile={handleSelectBatteryFile}
          onClearBatteryFile={handleClearBatteryFile}
          onInspectBattery={handleInspectBattery}
          isLoading={batteryLoading}
          errorNotice={batteryErrorNotice}
          onBackToSelected={() => setWorkflowStep(2)}
          onBackToComponents={() => setWorkflowStep(1)}
        />
      )}

      {/* Screen 4: Corrosion Inspection Results */}
      {workflowStep === 4 && batteryResult && (
        <BatteryResultsScreen
          batteryPreviewUrl={batteryPreviewUrl}
          batteryDimensions={batteryDimensions || batteryResult.image}
          result={batteryResult}
          onInspectAnother={() => setWorkflowStep(3)}
          onBackToComponents={() => setWorkflowStep(1)}
        />
      )}

      {/* Screen 1: Vehicle Component Detection */}
      {workflowStep === 1 && (
        <>
          {/* Model Weights Missing Alert Notice */}
          {!isModelLoaded && (
            <div className="p-4 bg-amber-950/30 border border-amber-800/80 rounded-xl flex items-start space-x-3 text-xs text-amber-200">
              <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <h4 className="font-bold text-amber-100 text-sm">Model Weights Checkpoint Missing</h4>
                <p className="text-amber-300">
                  The Stage 4 component detector checkpoint is not loaded on the backend service. Inference requests
                  will return HTTP 503 until valid weights are available.
                </p>
              </div>
            </div>
          )}

          {/* API Error / Service Unavailable Notice */}
          {errorNotice && (
            <div className="p-4 bg-rose-950/40 border border-rose-800/80 rounded-xl flex items-start space-x-3 text-xs text-rose-300 animate-fadeIn">
              <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
              <div className="space-y-1 flex-1">
                <div className="flex items-center justify-between">
                  <h4 className="font-bold text-rose-200 text-sm">
                    Inference Request Failed (HTTP {errorNotice.status || 'Network Error'})
                  </h4>
                  <button
                    onClick={handleRetry}
                    className="px-2.5 py-1 bg-rose-900/60 hover:bg-rose-800 text-rose-200 border border-rose-700 rounded text-xs flex items-center space-x-1 transition font-medium"
                  >
                    <RotateCcw className="w-3 h-3" />
                    <span>Retry</span>
                  </button>
                </div>
                <p className="text-rose-300 font-mono text-[11px] mt-1">{errorNotice.error}</p>
                {errorNotice.actionRequired && (
                  <div className="mt-2 p-2.5 bg-rose-900/30 rounded border border-rose-800 text-[11px] text-rose-200">
                    <span className="font-bold text-rose-100">Recommended Action: </span>
                    {errorNotice.actionRequired}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Main Workspace Layout */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left Column: Image Uploader & Controls */}
            <div className="lg:col-span-5 space-y-6">
              <ComponentImageUploader
                selectedFile={selectedFile}
                previewUrl={previewUrl}
                imageDimensions={imageDimensions}
                confidenceThreshold={confidenceThreshold}
                onConfidenceChange={setConfidenceThreshold}
                onFileSelect={handleFileSelect}
                onClearImage={handleClearImage}
                onRunDetection={handleRunDetection}
                isLoading={uiState === 'processing'}
                detectorReady={isModelLoaded}
              />

              {/* Model Policy & Class Legend Card */}
              <div className="p-4 bg-slate-900/60 border border-slate-800 rounded-xl text-xs space-y-3">
                <h4 className="font-semibold text-slate-300 flex items-center space-x-2">
                  <ShieldCheck className="w-4 h-4 text-emerald-400" />
                  <span>Ontology & Class Operational Status</span>
                </h4>
                <div className="space-y-2">
                  <div className="flex items-center justify-between p-2 bg-slate-950/60 rounded border border-slate-800/80">
                    <div className="flex items-center space-x-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-cyan-400" />
                      <span className="font-medium text-slate-200">Class 0: Engine Bay</span>
                    </div>
                    <span className="text-[10px] bg-emerald-950 text-emerald-400 px-2 py-0.5 rounded border border-emerald-800 font-semibold">
                      Enabled
                    </span>
                  </div>
                  <div className="flex items-center justify-between p-2 bg-slate-950/60 rounded border border-slate-800/80">
                    <div className="flex items-center space-x-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" />
                      <span className="font-medium text-slate-200">Class 1: Battery</span>
                    </div>
                    <span className="text-[10px] bg-emerald-950 text-emerald-400 px-2 py-0.5 rounded border border-emerald-800 font-semibold">
                      Enabled
                    </span>
                  </div>
                  <div className="flex items-center justify-between p-2 bg-slate-950/60 rounded border border-slate-800/80">
                    <div className="flex items-center space-x-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-amber-400" />
                      <span className="font-medium text-slate-200">Class 2: Coolant Reservoir</span>
                    </div>
                    <span className="text-[10px] bg-emerald-950 text-emerald-400 px-2 py-0.5 rounded border border-emerald-800 font-semibold">
                      Enabled
                    </span>
                  </div>
                  <div className="flex items-center justify-between p-2 bg-slate-950/60 rounded border border-slate-800/80">
                    <div className="flex items-center space-x-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-purple-400" />
                      <span className="font-medium text-slate-200">Class 3: Fuse Box</span>
                    </div>
                    <span className="text-[10px] bg-emerald-950 text-emerald-400 px-2 py-0.5 rounded border border-emerald-800 font-semibold">
                      Enabled
                    </span>
                  </div>
                </div>
                <p className="text-[11px] text-slate-400">
                  After detecting the 12V battery above the threshold, select it to enter Stage 2 battery terminal
                  corrosion inspection.
                </p>
              </div>
            </div>

            {/* Right Column: Visualization & Results */}
            <div className="lg:col-span-7 space-y-6">
              {uiState === 'success' && detectionResult && previewUrl ? (
                <>
                  {/* Stage 2 Selection CTA */}
                  {batteryDetections.length > 0 ? (
                    <div className="p-4 bg-emerald-950/30 border border-emerald-700/70 rounded-xl flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs">
                      <div className="flex items-center space-x-2.5">
                        <Zap className="w-5 h-5 text-emerald-400 shrink-0" />
                        <div>
                          <h4 className="font-bold text-emerald-200 text-sm">
                            12V Battery Localized ({batteryDetections.length} found)
                          </h4>
                          <p className="text-emerald-300/90">
                            Select the battery to proceed to dedicated Stage 2 terminal corrosion inspection.
                          </p>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleSelectBatteryForStage2(batteryDetections[0])}
                        className="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-semibold flex items-center space-x-1.5 shrink-0 shadow shadow-emerald-600/25 transition"
                      >
                        <span>Select 12V Battery ({(batteryDetections[0].confidence * 100).toFixed(1)}%)</span>
                        <ArrowRight className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ) : (
                    <div className="p-4 bg-amber-950/30 border border-amber-800/70 rounded-xl flex items-start space-x-3 text-xs text-amber-200">
                      <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
                      <div>
                        <h4 className="font-bold text-amber-100 text-sm">12V Battery Not Detected</h4>
                        <p className="text-amber-300/90 mt-0.5">
                          No battery bounding box exceeded the {(confidenceThreshold * 100).toFixed(0)}% cutoff. Upload
                          a clearer engine-bay photograph showing the battery to unlock Stage 2 corrosion inspection.
                        </p>
                      </div>
                    </div>
                  )}

                  {/* Interactive Bounding Box Visualization */}
                  <DetectionViewer
                    imageUrl={previewUrl}
                    imageDimensions={imageDimensions || detectionResult.image}
                    detections={detectionResult.detections}
                    hoveredId={hoveredComponentId}
                    onHoverDetection={setHoveredComponentId}
                    selectedId={selectedComponentId}
                    onSelectDetection={(cid) => {
                      setSelectedComponentId(cid);
                      const clicked = detectionResult.detections.find((d) => d.component_id === cid);
                      if (clicked && clicked.class_name === 'battery') {
                        handleSelectBatteryForStage2(clicked);
                      }
                    }}
                  />

                  {/* Structured Detection Results Panel */}
                  <ComponentDetectionResults
                    result={detectionResult}
                    hoveredId={hoveredComponentId}
                    onHoverDetection={setHoveredComponentId}
                    selectedId={selectedComponentId}
                    onSelectDetection={setSelectedComponentId}
                    onSelectBatteryForStage2={handleSelectBatteryForStage2}
                  />
                </>
              ) : previewUrl ? (
                <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-6 text-center space-y-4">
                  <h4 className="text-sm font-semibold text-slate-200">Image Staged for Stage 1 Analysis</h4>
                  <div className="relative inline-block max-h-96 rounded-lg overflow-hidden border border-slate-700 shadow-xl">
                    <img
                      src={previewUrl}
                      alt="Staged inspection"
                      className="max-h-96 object-contain block mx-auto"
                    />
                  </div>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Click <span className="text-blue-400 font-semibold">"Detect Vehicle Components"</span> on the left
                    to execute Stage 1 four-class detection.
                  </p>
                </div>
              ) : (
                <div className="bg-slate-900/40 border border-dashed border-slate-800 rounded-xl p-16 text-center text-slate-500 space-y-3">
                  <div className="p-3 bg-slate-800 text-slate-400 rounded-full w-12 h-12 flex items-center justify-center mx-auto">
                    <Layers className="w-6 h-6" />
                  </div>
                  <h4 className="text-sm font-medium text-slate-300">Screen 1: Upload Engine-Bay Photograph</h4>
                  <p className="text-xs text-slate-400 max-w-sm mx-auto">
                    Upload a complete engine-bay photo on the left to detect Engine Bay, 12V Battery, Coolant Reservoir,
                    and Fuse Box, then select the battery for corrosion screening.
                  </p>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
