import React, { useEffect, useRef, useState } from 'react';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download } from 'lucide-react';
import { ChartSpec } from '../types';
import { exportChartContainerPNG, exportChartContainerSVG } from '../utils/exporters';
import { Surface3D } from './Surface3D';
import { useAppearance } from '../context/AppearanceContext';
import { SurfacePaletteId, sampleSurfaceRgb } from '../data/themes';

interface ChartCardProps {
  chart: ChartSpec;
  onNotify: (msg: string) => void;
}

function colorForCell(
  val: number,
  min: number,
  max: number,
  paletteId: Exclude<SurfacePaletteId, 'auto'>
): { bg: string; isDarkText: boolean } {
  const norm = max > min ? Math.max(0, Math.min(1, (val - min) / (max - min))) : 0.5;
  const [r, g, b] = sampleSurfaceRgb(norm, paletteId);
  const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return { bg: `rgb(${r},${g},${b})`, isDarkText: luminance > 0.58 };
}

export const ChartCard: React.FC<ChartCardProps> = ({ chart, onNotify }) => {
  const ref = useRef<HTMLDivElement>(null);
  const { theme, seriesColors, surfacePaletteId } = useAppearance();
  const canToggle3D = Boolean(chart.heatmapMeta && chart.surfaceMeta);
  const [view3D, setView3D] = useState(chart.kind === 'surface3d');
  const [customColor, setCustomColor] = useState<string>('');

  useEffect(() => {
    setView3D(chart.kind === 'surface3d');
  }, [chart.id, chart.kind]);

  const show3D = chart.surfaceMeta && (chart.kind === 'surface3d' || (canToggle3D && view3D));

  const resolvedSeriesColor = (idx: number) => {
    if (idx === 0 && customColor) return customColor;
    return seriesColors[idx % seriesColors.length];
  };

  const activeHeatmapPalette: Exclude<SurfacePaletteId, 'auto'> =
    surfacePaletteId === 'auto'
      ? chart.heatmapMeta?.palette === 'diverging'
        ? 'diverging'
        : 'sequential'
      : surfacePaletteId;

  const tooltipStyle = {
    fontSize: 12,
    borderColor: theme.isDark ? '#334155' : '#cbd5e1',
    backgroundColor: theme.chartBg,
    color: theme.chartText,
    borderRadius: 6,
  };

  return (
    <div ref={ref} className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="font-display text-sm font-semibold text-slate-900">{chart.title}</h4>
          {chart.subtitle && <p className="text-xs text-slate-500">{chart.subtitle}</p>}
        </div>
        <div className="flex items-center gap-1.5">
          {!show3D && chart.kind !== 'heatmap' && (
            <label
              title="Change primary color for this figure"
              className="inline-flex cursor-pointer items-center gap-1 rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] text-slate-600 hover:bg-slate-50"
            >
              <input
                type="color"
                value={customColor || seriesColors[0]}
                onChange={(e) => setCustomColor(e.target.value)}
                className="h-3.5 w-4 cursor-pointer rounded border-0 bg-transparent p-0"
              />
              <span>Color</span>
            </label>
          )}
          {canToggle3D && (
            <div className="inline-flex rounded border border-slate-200 bg-slate-100 p-0.5 text-[11px] font-medium">
              <button
                type="button"
                onClick={() => setView3D(false)}
                className={`rounded px-2 py-0.5 transition-colors whitespace-nowrap ${
                  !view3D ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                2D
              </button>
              <button
                type="button"
                onClick={() => setView3D(true)}
                className={`rounded px-2 py-0.5 transition-colors whitespace-nowrap ${
                  view3D ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                3D
              </button>
            </div>
          )}
          {!show3D && chart.kind !== 'heatmap' && (
            <>
              <button
                type="button"
                onClick={() => {
                  if (exportChartContainerSVG(ref.current, chart.id)) onNotify('Figure exported as SVG.');
                }}
                className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3 w-3" />
                SVG
              </button>
              <button
                type="button"
                onClick={() => {
                  if (exportChartContainerPNG(ref.current, chart.id)) onNotify('Figure exported as PNG.');
                }}
                className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3 w-3" />
                PNG
              </button>
            </>
          )}
        </div>
      </div>

      {show3D && chart.surfaceMeta ? (
        <Surface3D id={chart.id} title={chart.title} meta={chart.surfaceMeta} onNotify={onNotify} />
      ) : chart.kind === 'heatmap' && chart.heatmapMeta ? (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-[11px] font-mono tabular-nums">
            <thead>
              <tr>
                <th className="p-1.5 text-left font-sans text-slate-500">{chart.heatmapMeta.valueLabel}</th>
                {chart.heatmapMeta.xLabels.map((xl) => (
                  <th key={xl} className="p-1.5 text-center font-normal text-slate-600 whitespace-nowrap">
                    {xl}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {chart.heatmapMeta.matrix.map((row, r) => (
                <tr key={r}>
                  <td className="p-1.5 pr-2 font-medium text-slate-700 whitespace-nowrap">
                    {chart.heatmapMeta!.yLabels[r]}
                  </td>
                  {row.map((val, c) => {
                    const { bg, isDarkText } = colorForCell(
                      val,
                      chart.heatmapMeta!.min,
                      chart.heatmapMeta!.max,
                      activeHeatmapPalette
                    );
                    return (
                      <td
                        key={c}
                        style={{ backgroundColor: bg }}
                        className={`border border-white p-1.5 text-center ${isDarkText ? 'text-slate-900' : 'text-white'}`}
                        title={`${chart.heatmapMeta!.yLabels[r]} × ${chart.heatmapMeta!.xLabels[c]}: ${val}`}
                      >
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : chart.kind === 'bar_acf' || chart.kind === 'histogram' ? (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart.data} margin={{ top: 8, right: 14, left: -12, bottom: 0 }}>
              <CartesianGrid stroke={theme.chartGrid} vertical={false} />
              <XAxis dataKey={chart.xKey ?? 'lag'} tick={{ fontSize: 10, fill: theme.chartAxis }} />
              <YAxis tick={{ fontSize: 10, fill: theme.chartAxis }} />
              <Tooltip contentStyle={tooltipStyle} />
              <ReferenceLine y={0} stroke={theme.chartAxis} />
              {chart.ciBound !== undefined && (
                <>
                  <ReferenceLine y={chart.ciBound} stroke={resolvedSeriesColor(2)} strokeDasharray="4 4" />
                  <ReferenceLine y={-chart.ciBound} stroke={resolvedSeriesColor(2)} strokeDasharray="4 4" />
                </>
              )}
              {(chart.series ?? []).map((s, idx) => (
                <Bar key={s.key} dataKey={s.key} name={s.label} fill={resolvedSeriesColor(idx)} radius={[2, 2, 0, 0]} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : chart.kind === 'forecast' ? (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chart.data} margin={{ top: 8, right: 14, left: -8, bottom: 0 }}>
              <CartesianGrid stroke={theme.chartGrid} vertical={false} />
              <XAxis dataKey={chart.xKey ?? 'label'} tick={{ fontSize: 10, fill: theme.chartAxis }} minTickGap={18} />
              <YAxis tick={{ fontSize: 10, fill: theme.chartAxis }} domain={['auto', 'auto']} />
              <Tooltip contentStyle={tooltipStyle} />
              <Area dataKey="hi95" name="Upper 95%" stroke={resolvedSeriesColor(0)} strokeOpacity={0.4} fill={resolvedSeriesColor(0)} fillOpacity={0.14} connectNulls isAnimationActive={false} />
              <Area dataKey="lo95" name="Lower 95%" stroke={resolvedSeriesColor(0)} strokeOpacity={0.4} fill={theme.chartBg} fillOpacity={1} connectNulls isAnimationActive={false} />
              {(chart.series ?? []).map((s, idx) => (
                <Line
                  key={s.key}
                  type="monotone"
                  dataKey={s.key}
                  name={s.label}
                  stroke={resolvedSeriesColor(idx)}
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      ) : chart.kind === 'scatter' ? (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 8, right: 14, left: -8, bottom: 0 }}>
              <CartesianGrid stroke={theme.chartGrid} />
              <XAxis dataKey={chart.xKey ?? 'fitted'} name="Fitted" tick={{ fontSize: 10, fill: theme.chartAxis }} />
              <YAxis dataKey="resid" name="Residual" tick={{ fontSize: 10, fill: theme.chartAxis }} />
              <Tooltip contentStyle={tooltipStyle} />
              <ReferenceLine y={0} stroke={theme.chartAxis} strokeDasharray="3 3" />
              <Scatter data={chart.data} fill={resolvedSeriesColor(0)} fillOpacity={0.75} isAnimationActive={false} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chart.data} margin={{ top: 8, right: 14, left: -8, bottom: 0 }}>
              <CartesianGrid stroke={theme.chartGrid} vertical={false} />
              <XAxis dataKey={chart.xKey ?? 'date'} tick={{ fontSize: 10, fill: theme.chartAxis }} minTickGap={20} />
              <YAxis tick={{ fontSize: 10, fill: theme.chartAxis }} domain={['auto', 'auto']} />
              <Tooltip contentStyle={tooltipStyle} />
              {chart.refLineY !== undefined && <ReferenceLine y={chart.refLineY} stroke={theme.chartAxis} strokeDasharray="4 4" />}
              {(chart.series ?? []).map((s, idx) => (
                <Line
                  key={s.key}
                  type="monotone"
                  dataKey={s.key}
                  name={s.label}
                  stroke={resolvedSeriesColor(idx)}
                  strokeWidth={s.dashed ? 1.5 : 2}
                  strokeDasharray={s.dashed ? '5 4' : undefined}
                  dot={chart.kind === 'quantile_proc' ? { r: 3 } : false}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
};
