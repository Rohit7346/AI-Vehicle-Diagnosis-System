import React, { useState, useRef, useMemo } from 'react';
import { Eye, EyeOff, Layers, AlertTriangle } from 'lucide-react';

const CLASS_THEMES = {
  engine_bay: {
    name: 'Engine Bay',
    stroke: '#06b6d4', // cyan-500
    fill: 'rgba(6, 182, 212, 0.14)',
    borderClass: 'border-cyan-500',
    bgBadge: 'bg-cyan-950/85 border-cyan-500/80 text-cyan-300',
    dotColor: 'bg-cyan-400',
    dashed: false,
  },
  battery: {
    name: '12V Battery',
    stroke: '#10b981', // emerald-500
    fill: 'rgba(16, 185, 129, 0.16)',
    borderClass: 'border-emerald-500',
    bgBadge: 'bg-emerald-950/85 border-emerald-500/80 text-emerald-300',
    dotColor: 'bg-emerald-400',
    dashed: false,
  },
  coolant_reservoir: {
    name: 'Coolant Reservoir',
    stroke: '#f59e0b', // amber-500
    fill: 'rgba(245, 158, 11, 0.16)',
    borderClass: 'border-amber-500',
    bgBadge: 'bg-amber-950/85 border-amber-500/80 text-amber-300',
    dotColor: 'bg-amber-400',
    dashed: false,
  },
  fuse_box: {
    name: 'Fuse Box',
    stroke: '#a855f7', // purple-500
    fill: 'rgba(168, 85, 247, 0.16)',
    borderClass: 'border-purple-500',
    bgBadge: 'bg-purple-950/85 border-purple-500/80 text-purple-300',
    dotColor: 'bg-purple-400',
    dashed: false,
  },
  terminal_corrosion: {
    name: 'Terminal Corrosion',
    stroke: '#f43f5e', // rose-500
    fill: 'rgba(244, 63, 94, 0.24)',
    borderClass: 'border-rose-500',
    bgBadge: 'bg-rose-950/95 border-rose-400 text-rose-200',
    dotColor: 'bg-rose-400',
    dashed: true,
  },
};

const COMPONENT_ORDER = ['engine_bay', 'battery', 'coolant_reservoir', 'fuse_box'];

const DEFAULT_THEME = {
  name: 'Component',
  stroke: '#3b82f6',
  fill: 'rgba(59, 130, 246, 0.15)',
  borderClass: 'border-blue-500',
  bgBadge: 'bg-blue-950/80 border-blue-500/80 text-blue-300',
  dotColor: 'bg-blue-400',
  dashed: false,
};

export default function DetectionViewer({
  imageUrl,
  imageDimensions,
  detections = [],
  defects = [],
  showComponentToggles = true,
  showDefectToggle = false,
  hoveredId = null,
  onHoverDetection = () => {},
  selectedId = null,
  onSelectDetection = () => {},
}) {
  const [visibleClasses, setVisibleClasses] = useState({
    engine_bay: true,
    battery: true,
    coolant_reservoir: true,
    fuse_box: true,
    terminal_corrosion: true,
  });
  const [coordMode, setCoordMode] = useState('normalized'); // 'normalized' | 'pixels'
  const [showLabels, setShowLabels] = useState(true);
  const containerRef = useRef(null);

  const naturalWidth = imageDimensions?.width || 640;
  const naturalHeight = imageDimensions?.height || 480;

  const normalizedDetections = useMemo(
    () =>
      detections.map((d) => ({
        ...d,
        _name: d.class_name || d.name || 'component',
        _id: d.component_id,
      })),
    [detections],
  );

  const normalizedDefects = useMemo(
    () =>
      defects.map((d, i) => {
        const bbox = d.bbox || d.bounding_box || [0, 0, 0, 0];
        return {
          ...d,
          _name: d.name || d.class || 'terminal_corrosion',
          _id: d.defect_id || `def_${i + 1}`,
          box_pixels: {
            x_min: bbox[0] ?? 0,
            y_min: bbox[1] ?? 0,
            x_max: bbox[2] ?? 0,
            y_max: bbox[3] ?? 0,
          },
          box_normalized: d.box_normalized || {
            x_min: naturalWidth ? (bbox[0] ?? 0) / naturalWidth : 0,
            y_min: naturalHeight ? (bbox[1] ?? 0) / naturalHeight : 0,
            x_max: naturalWidth ? (bbox[2] ?? 0) / naturalWidth : 0,
            y_max: naturalHeight ? (bbox[3] ?? 0) / naturalHeight : 0,
          },
        };
      }),
    [defects, naturalWidth, naturalHeight],
  );

  // Filter detections based on toggle visibility
  const filteredDetections = useMemo(() => {
    return normalizedDetections.filter((d) => visibleClasses[d._name] !== false);
  }, [normalizedDetections, visibleClasses]);

  const filteredDefects = useMemo(() => {
    return visibleClasses.terminal_corrosion === false ? [] : normalizedDefects;
  }, [normalizedDefects, visibleClasses]);

  const toggleClassVisibility = (className) => {
    setVisibleClasses((prev) => ({
      ...prev,
      [className]: !prev[className],
    }));
  };

  return (
    <div className="bg-slate-900/60 border border-slate-800 rounded-xl overflow-hidden shadow-lg flex flex-col">
      {/* Viewer Toolbar */}
      <div className="px-4 py-2.5 bg-slate-900 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex items-center space-x-2">
          <Layers className="w-4 h-4 text-blue-400" />
          <span className="font-semibold text-slate-200">Interactive Visual Inspection</span>
          <span className="text-[11px] text-slate-400">
            ({showComponentToggles ? `${filteredDetections.length} components` : ''}
            {showComponentToggles && (showDefectToggle || defects.length > 0) ? ', ' : ''}
            {showDefectToggle || defects.length > 0 ? `${filteredDefects.length} defects` : ''})
          </span>
        </div>

        {/* Visibility Toggles */}
        <div className="flex items-center flex-wrap gap-2">
          {[
            ...(showComponentToggles ? COMPONENT_ORDER : []),
            ...(showDefectToggle || defects.length > 0 ? ['terminal_corrosion'] : []),
          ].map((clsName) => {
            const theme = CLASS_THEMES[clsName] || DEFAULT_THEME;
            const isVisible = visibleClasses[clsName] !== false;
            const count =
              clsName === 'terminal_corrosion'
                ? normalizedDefects.length
                : normalizedDetections.filter((d) => d._name === clsName).length;
            return (
              <button
                key={clsName}
                onClick={() => toggleClassVisibility(clsName)}
                className={`flex items-center space-x-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium transition border ${
                  isVisible
                    ? 'bg-slate-800 border-slate-700 text-slate-200'
                    : 'bg-slate-950/60 border-slate-800/80 text-slate-500 line-through'
                }`}
                title={`Toggle ${theme.name} overlays`}
              >
                <span className={`w-2 h-2 rounded-full ${theme.dotColor}`} />
                <span>{theme.name}</span>
                <span className="text-[10px] opacity-75 font-mono">({count})</span>
              </button>
            );
          })}

          <div className="h-4 w-px bg-slate-800 mx-1 hidden sm:block" />

          {/* Coordinate System Toggle */}
          <button
            onClick={() => setCoordMode((prev) => (prev === 'normalized' ? 'pixels' : 'normalized'))}
            className="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-md text-[11px] text-slate-300 font-mono transition"
            title="Switch coordinate format display"
          >
            Coords: {coordMode === 'normalized' ? '[0.0, 1.0]' : '[px]'}
          </button>

          {/* Toggle Label Tags */}
          <button
            onClick={() => setShowLabels((prev) => !prev)}
            className="p-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-md text-slate-300 transition"
            title={showLabels ? 'Hide label badges' : 'Show label badges'}
          >
            {showLabels ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Main Viewport Container */}
      <div className="relative w-full bg-slate-950 flex items-center justify-center p-3 overflow-hidden min-h-[380px]">
        <div
          ref={containerRef}
          className="relative inline-block max-w-full rounded-lg overflow-hidden border border-slate-800/80 shadow-2xl"
          style={{
            maxHeight: '620px',
            aspectRatio: `${naturalWidth} / ${naturalHeight}`,
          }}
        >
          {/* Base Image */}
          <img
            src={imageUrl}
            alt="Vehicle inspection subsystem"
            className="block w-full h-full object-contain select-none pointer-events-none"
          />

          {/* Scalable SVG Bounding Box Overlay */}
          <svg
            className="absolute inset-0 w-full h-full pointer-events-none"
            viewBox={`0 0 ${naturalWidth} ${naturalHeight}`}
            preserveAspectRatio="xMidYMid meet"
          >
            <defs>
              <pattern
                id="experimental-stripe"
                width="10"
                height="10"
                patternTransform="rotate(45 0 0)"
                patternUnits="userSpaceOnUse"
              >
                <line x1="0" y1="0" x2="0" y2="10" stroke="#f59e0b" strokeWidth="2" strokeOpacity="0.3" />
              </pattern>
            </defs>

            {filteredDetections.map((det) => {
              const theme = CLASS_THEMES[det._name] || DEFAULT_THEME;
              const isHovered = hoveredId === det._id;
              const isSelected = selectedId === det._id;

              // Read coordinates (pixels conform directly to SVG viewBox)
              const x = det.box_pixels.x_min;
              const y = det.box_pixels.y_min;
              const w = Math.max(1, det.box_pixels.x_max - det.box_pixels.x_min);
              const h = Math.max(1, det.box_pixels.y_max - det.box_pixels.y_min);

              const strokeColor = theme.stroke;
              const strokeWidth = isHovered || isSelected ? 4 : 2.5;

              return (
                <g
                  key={det._id}
                  className="transition-all duration-150 cursor-pointer pointer-events-auto"
                  onMouseEnter={() => onHoverDetection(det._id)}
                  onMouseLeave={() => onHoverDetection(null)}
                  onClick={() => onSelectDetection(det._id)}
                >
                  {/* Bounding Rectangle Fill */}
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill={det.is_experimental ? 'url(#experimental-stripe)' : theme.fill}
                    className="transition-colors duration-150"
                  />

                  {/* Bounding Box Border */}
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke={strokeColor}
                    strokeWidth={strokeWidth}
                    strokeDasharray={theme.dashed ? '8,6' : 'none'}
                    className={isHovered || isSelected ? 'filter drop-shadow(0 0 6px ' + strokeColor + ')' : ''}
                  />

                  {/* Corner Accent Grips */}
                  <circle cx={x} cy={y} r="3.5" fill={strokeColor} />
                  <circle cx={x + w} cy={y} r="3.5" fill={strokeColor} />
                  <circle cx={x} cy={y + h} r="3.5" fill={strokeColor} />
                  <circle cx={x + w} cy={y + h} r="3.5" fill={strokeColor} />
                </g>
              );
            })}

            {/* Model 2 Defect Overlays (drawn on top in high-contrast crimson) */}
            {filteredDefects.map((def) => {
              const theme = CLASS_THEMES.terminal_corrosion;
              const isHovered = hoveredId === def._id;
              const isSelected = selectedId === def._id;

              const x = def.box_pixels.x_min;
              const y = def.box_pixels.y_min;
              const w = Math.max(2, def.box_pixels.x_max - def.box_pixels.x_min);
              const h = Math.max(2, def.box_pixels.y_max - def.box_pixels.y_min);

              return (
                <g
                  key={def._id}
                  className="transition-all duration-150 cursor-pointer pointer-events-auto"
                  onMouseEnter={() => onHoverDetection(def._id)}
                  onMouseLeave={() => onHoverDetection(null)}
                  onClick={() => onSelectDetection(def._id)}
                >
                  <rect x={x} y={y} width={w} height={h} fill={theme.fill} />
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke={theme.stroke}
                    strokeWidth={isHovered || isSelected ? 4.5 : 3}
                    strokeDasharray="6,4"
                  />
                </g>
              );
            })}
          </svg>

          {/* HTML Overlay for Rich CSS Badges & Tooltips */}
          {showLabels && (
            <div className="absolute inset-0 pointer-events-none">
              {filteredDetections.map((det) => {
                const theme = CLASS_THEMES[det._name] || DEFAULT_THEME;
                const isHovered = hoveredId === det._id;
                const isSelected = selectedId === det._id;

                // Position via normalized coordinates to maintain responsive alignment
                const leftPercent = det.box_normalized.x_min * 100;
                const topPercent = det.box_normalized.y_min * 100;
                const pinInsideTop = topPercent < 7;

                const formattedCoords =
                  coordMode === 'normalized'
                    ? `[${det.box_normalized.x_min.toFixed(2)}, ${det.box_normalized.y_min.toFixed(2)}, ${det.box_normalized.x_max.toFixed(2)}, ${det.box_normalized.y_max.toFixed(2)}]`
                    : `[${det.box_pixels.x_min}, ${det.box_pixels.y_min}, ${det.box_pixels.x_max}, ${det.box_pixels.y_max}]`;

                return (
                  <div
                    key={det._id}
                    className={`absolute pointer-events-auto ${pinInsideTop ? 'mt-1' : 'transform -translate-y-full mb-1'} transition-all`}
                    style={{
                      left: `${leftPercent}%`,
                      top: `${topPercent}%`,
                      zIndex: isHovered || isSelected ? 30 : 20,
                    }}
                    onMouseEnter={() => onHoverDetection(det._id)}
                    onMouseLeave={() => onHoverDetection(null)}
                    onClick={() => onSelectDetection(det._id)}
                  >
                    <div
                      className={`inline-flex items-center space-x-1.5 px-2 py-0.5 rounded shadow-md border backdrop-blur-md text-[11px] font-semibold transition-all ${
                        theme.bgBadge
                      } ${isHovered || isSelected ? 'scale-105 ring-2 ring-white/60' : ''}`}
                    >
                      <span className={`w-1.5 h-1.5 rounded-full ${theme.dotColor}`} />
                      <span className="capitalize">{det._name.replace(/_/g, ' ')}</span>
                      <span className="font-mono text-[10px] opacity-90">
                        {(det.confidence * 100).toFixed(1)}%
                      </span>
                    </div>

                    {/* Extended Info Tooltip on Hover */}
                    {isHovered && (
                      <div className="absolute left-0 top-full mt-1.5 w-64 p-2.5 bg-slate-900/95 border border-slate-700 rounded-lg shadow-2xl text-[11px] text-slate-200 z-50 pointer-events-none space-y-1 backdrop-blur-md">
                        <div className="flex items-center justify-between border-b border-slate-800 pb-1">
                          <span className="font-bold text-white capitalize">
                            {det._name.replace(/_/g, ' ')} ({det._id})
                          </span>
                          <span className="font-mono text-blue-300 text-[10px]">
                            Conf: {(det.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-400 font-mono">
                          Coords: {formattedCoords}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}

              {filteredDefects.map((def) => {
                const theme = CLASS_THEMES.terminal_corrosion;
                const isHovered = hoveredId === def._id;
                const isSelected = selectedId === def._id;
                const leftPercent = Math.min(82, def.box_normalized.x_min * 100);
                const bottomPercent = Math.min(96, def.box_normalized.y_max * 100);
                return (
                  <div
                    key={def._id}
                    className="absolute pointer-events-auto mt-0.5 transition-all"
                    style={{
                      left: `${leftPercent}%`,
                      top: `${bottomPercent}%`,
                      zIndex: isHovered || isSelected ? 40 : 35,
                    }}
                    onMouseEnter={() => onHoverDetection(def._id)}
                    onMouseLeave={() => onHoverDetection(null)}
                    onClick={() => onSelectDetection(def._id)}
                  >
                    <div
                      className={`inline-flex items-center space-x-1.5 px-2 py-0.5 rounded shadow-lg border text-[11px] font-bold ${theme.bgBadge} ${
                        isHovered || isSelected ? 'scale-105 ring-2 ring-white/70' : ''
                      }`}
                    >
                      <span className={`w-1.5 h-1.5 rounded-full ${theme.dotColor}`} />
                      <span>Terminal Corrosion</span>
                      <span className="font-mono text-[10px]">{(def.confidence * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Viewer Footer Legend */}
      <div className="px-4 py-2 bg-slate-900/90 border-t border-slate-800 flex flex-wrap items-center justify-between text-[11px] text-slate-400 gap-2">
        <div className="flex flex-wrap items-center gap-3">
          {showComponentToggles && (
            <>
              <span className="flex items-center space-x-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-cyan-500/30 border border-cyan-500" />
                <span>Engine Bay</span>
              </span>
              <span className="flex items-center space-x-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500/30 border border-emerald-500" />
                <span>Battery</span>
              </span>
              <span className="flex items-center space-x-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-amber-500/30 border border-amber-500" />
                <span>Coolant Reservoir</span>
              </span>
              <span className="flex items-center space-x-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-purple-500/30 border border-purple-500" />
                <span>Fuse Box</span>
              </span>
            </>
          )}
          {(showDefectToggle || defects.length > 0) && (
            <span className="flex items-center space-x-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-rose-500/30 border border-rose-500 border-dashed" />
              <span className="text-rose-300 font-medium">Terminal Corrosion (Model 2)</span>
            </span>
          )}
        </div>
        <div className="text-[10px] text-slate-500">
          Source Resolution: {naturalWidth} &times; {naturalHeight} px
        </div>
      </div>
    </div>
  );
}
