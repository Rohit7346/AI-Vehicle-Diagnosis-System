import React from 'react';
import { Cpu, CheckCircle2, AlertTriangle, Terminal } from 'lucide-react';

export default function ModelStatusPage({ healthData }) {
  const compModel = healthData?.models?.component_detector;
  const defectModel = healthData?.models?.battery_defect_detector;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white tracking-tight">Model Architecture &amp; Checkpoints</h2>
        <p className="text-xs text-slate-400 mt-1">
          Live readiness of the Stage 4 Vehicle Component Detector (Model 1) and Stage 5 Battery Terminal Corrosion Detector (Model 2).
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Component Detector Card */}
        <div className="p-5 bg-slate-800/40 border border-slate-800 rounded-xl space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
            <div className="flex items-center space-x-2.5">
              <Cpu className="w-5 h-5 text-blue-400" />
              <div>
                <h3 className="text-sm font-bold text-slate-200">Model 1: Vehicle Component Detector</h3>
                <span className="text-[11px] text-slate-400">Stage 4 Localization Backbone</span>
              </div>
            </div>
            {compModel?.loaded ? (
              <span className="flex items-center space-x-1 px-2.5 py-1 bg-emerald-950/60 border border-emerald-800 rounded text-xs text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Loaded</span>
              </span>
            ) : (
              <span className="flex items-center space-x-1 px-2.5 py-1 bg-amber-950/60 border border-amber-800 rounded text-xs text-amber-400">
                <AlertTriangle className="w-3.5 h-3.5" />
                <span>Missing Weights</span>
              </span>
            )}
          </div>

          <div className="space-y-2 text-xs">
            <div className="flex justify-between py-1 border-b border-slate-800/60">
              <span className="text-slate-400">Model Identifier:</span>
              <span className="font-mono text-slate-200">{compModel?.model_name || 'YOLOv8n-VehicleComponents-4Class'}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-800/60">
              <span className="text-slate-400">Checkpoint Ready:</span>
              <span className="font-mono text-emerald-400 font-semibold">{compModel?.weights_exist_on_disk ? 'Yes (Verified)' : 'No'}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-800/60">
              <span className="text-slate-400">Active Classes (4):</span>
              <span className="text-slate-200">0: engine_bay, 1: battery, 2: coolant_reservoir, 3: fuse_box</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">Architecture:</span>
              <span className="text-slate-200">Ultralytics YOLOv8 Nano (Stage 4.1 CPU Run)</span>
            </div>
          </div>

          <div className="p-3 bg-slate-900/80 rounded-lg border border-slate-800">
            <span className="text-[11px] text-slate-400 font-semibold block mb-1">Inference API Endpoint:</span>
            <code className="text-xs font-mono text-blue-300">POST /api/v1/detect/components</code>
          </div>
        </div>

        {/* Battery Defect Detector Card */}
        <div className="p-5 bg-slate-800/40 border border-slate-800 rounded-xl space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-800">
            <div className="flex items-center space-x-2.5">
              <Cpu className="w-5 h-5 text-emerald-400" />
              <div>
                <h3 className="text-sm font-bold text-slate-200">Model 2: Battery Terminal Corrosion</h3>
                <span className="text-[11px] text-slate-400">Stage 5 Crop-Level Defect Detector</span>
              </div>
            </div>
            {defectModel?.loaded ? (
              <span className="flex items-center space-x-1 px-2.5 py-1 bg-emerald-950/60 border border-emerald-800 rounded text-xs text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Loaded</span>
              </span>
            ) : (
              <span className="flex items-center space-x-1 px-2.5 py-1 bg-amber-950/60 border border-amber-800 rounded text-xs text-amber-400">
                <AlertTriangle className="w-3.5 h-3.5" />
                <span>Missing Weights</span>
              </span>
            )}
          </div>

          <div className="space-y-2 text-xs">
            <div className="flex justify-between py-1 border-b border-slate-800/60">
              <span className="text-slate-400">Model Identifier:</span>
              <span className="font-mono text-slate-200">{defectModel?.model_name || 'YOLOv8n-BatteryTerminalCorrosion-1Class'}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-800/60">
              <span className="text-slate-400">Checkpoint Ready:</span>
              <span className="font-mono text-emerald-400 font-semibold">{defectModel?.weights_exist_on_disk ? 'Yes (Verified)' : 'No'}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-800/60">
              <span className="text-slate-400">Active Classes (1):</span>
              <span className="text-slate-200">0: terminal_corrosion</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">Operating Config:</span>
              <span className="font-mono text-slate-200">
                conf={defectModel?.operating_config?.confidence_threshold ?? 0.2}, iou={defectModel?.operating_config?.iou_threshold ?? 0.45}, imgsz={defectModel?.operating_config?.imgsz ?? 640}
              </span>
            </div>
          </div>

          <div className="p-3 bg-slate-900/80 rounded-lg border border-slate-800">
            <span className="text-[11px] text-slate-400 font-semibold block mb-1">Two-Stage API Endpoint:</span>
            <code className="text-xs font-mono text-emerald-300">POST /api/v1/inspect/vehicle</code>
          </div>
        </div>
      </div>

      {/* Dataset Verification Protocol Box */}
      <div className="p-5 bg-slate-800/40 border border-slate-800 rounded-xl space-y-3">
        <h3 className="text-sm font-bold text-slate-200 flex items-center space-x-2">
          <Terminal className="w-4 h-4 text-blue-400" />
          <span>Dataset Pre-Flight Audit Tool</span>
        </h3>
        <p className="text-xs text-slate-400">
          Before launching training, run the built-in validator to confirm image dimensions, annotation formatting, and class index boundaries:
        </p>
        <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
          <code className="text-xs font-mono text-emerald-400 block">
            python -c "from ml.datasets.collector import DatasetCollector; print(DatasetCollector().audit_raw_data())"
          </code>
        </div>
      </div>
    </div>
  );
}
