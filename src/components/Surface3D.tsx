import React, { useEffect, useRef, useState } from 'react';
import { Download, RotateCcw } from 'lucide-react';
import { SURFACE_PALETTES, SurfacePaletteId, sampleSurfaceRgb } from '../data/themes';
import { useAppearance } from '../context/AppearanceContext';

export interface Surface3DMeta {
  xLabels: string[];
  yLabels: string[];
  matrix: number[][];
  min: number;
  max: number;
  palette: 'diverging' | 'sequential';
  xAxisLabel: string;
  yAxisLabel: string;
  zAxisLabel: string;
}

interface Surface3DProps {
  id: string;
  title: string;
  meta: Surface3DMeta;
  onNotify: (msg: string) => void;
}

export const Surface3D: React.FC<Surface3DProps> = ({ id, title, meta, onNotify }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { theme, surfacePaletteId } = useAppearance();
  const [azimuth, setAzimuth] = useState(-42);
  const [elevation, setElevation] = useState(28);
  const [localPalette, setLocalPalette] = useState<SurfacePaletteId | null>(null);
  const dragRef = useRef<{ active: boolean; x: number; y: number; az: number; el: number }>({
    active: false,
    x: 0,
    y: 0,
    az: -42,
    el: 28,
  });

  const chosenPalette = localPalette ?? surfacePaletteId;
  const activePalette: Exclude<SurfacePaletteId, 'auto'> =
    chosenPalette === 'auto'
      ? meta.palette === 'diverging'
        ? 'diverging'
        : 'viridis'
      : chosenPalette;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const width = 680;
    const height = 400;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear with active template canvas color
    ctx.fillStyle = theme.chartBg;
    ctx.fillRect(0, 0, width, height);

    const rows = meta.matrix.length;
    const cols = meta.matrix[0]?.length ?? 0;
    if (rows < 2 || cols < 2) {
      ctx.fillStyle = theme.chartAxis;
      ctx.font = '12px sans-serif';
      ctx.fillText('Insufficient grid dimensions for 3D surface.', 24, 48);
      return;
    }

    const zMin = Number.isFinite(meta.min) ? meta.min : Math.min(...meta.matrix.flat());
    const zMax = Number.isFinite(meta.max) ? meta.max : Math.max(...meta.matrix.flat());
    const zSpan = Math.max(1e-9, zMax - zMin);

    const az = (azimuth * Math.PI) / 180;
    const el = (elevation * Math.PI) / 180;
    const cosA = Math.cos(az);
    const sinA = Math.sin(az);
    const cosE = Math.cos(el);
    const sinE = Math.sin(el);

    const cx = width * 0.44;
    const cy = height * 0.56;
    const scale = 128;

    const project = (x: number, y: number, z: number): { sx: number; sy: number; depth: number } => {
      const rx = x * cosA - y * sinA;
      const ry = x * sinA + y * cosA;
      const rz = z;
      const yRot = ry * sinE - rz * cosE;
      const depth = ry * cosE + rz * sinE;
      const persp = 4.2 / (4.2 + depth * 0.6);
      return {
        sx: cx + rx * scale * persp,
        sy: cy + yRot * scale * persp,
        depth,
      };
    };

    const drawLine3D = (
      p1: [number, number, number],
      p2: [number, number, number],
      stroke: string,
      lw = 1
    ) => {
      const a = project(p1[0], p1[1], p1[2]);
      const b = project(p2[0], p2[1], p2[2]);
      ctx.save();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
      ctx.restore();
    };

    const zBase = -0.62;
    const zTop = 0.68;
    const gridSteps = 4;
    for (let i = 0; i <= gridSteps; i++) {
      const g = -1 + (2 * i) / gridSteps;
      drawLine3D([g, -1, zBase], [g, 1, zBase], theme.chartGrid, 1);
      drawLine3D([-1, g, zBase], [1, g, zBase], theme.chartGrid, 1);
    }

    const corners: [number, number, number][] = [
      [-1, -1, zBase],
      [1, -1, zBase],
      [1, 1, zBase],
      [-1, 1, zBase],
      [-1, -1, zTop],
      [1, -1, zTop],
      [1, 1, zTop],
      [-1, 1, zTop],
    ];
    const edges: [number, number][] = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    edges.forEach(([a, b]) => {
      drawLine3D(corners[a], corners[b], theme.isDark ? '#475569' : '#94a3b8', 1);
    });

    interface Quad {
      pts: { sx: number; sy: number; depth: number }[];
      depth: number;
      normVal: number;
      shade: number;
    }

    const quads: Quad[] = [];
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const x0 = -1 + (2 * c) / (cols - 1);
        const x1 = -1 + (2 * (c + 1)) / (cols - 1);
        const y0 = -1 + (2 * r) / (rows - 1);
        const y1 = -1 + (2 * (r + 1)) / (rows - 1);

        const v00 = meta.matrix[r][c];
        const v10 = meta.matrix[r][c + 1];
        const v11 = meta.matrix[r + 1][c + 1];
        const v01 = meta.matrix[r + 1][c];

        const z00 = zBase + ((v00 - zMin) / zSpan) * (zTop - zBase);
        const z10 = zBase + ((v10 - zMin) / zSpan) * (zTop - zBase);
        const z11 = zBase + ((v11 - zMin) / zSpan) * (zTop - zBase);
        const z01 = zBase + ((v01 - zMin) / zSpan) * (zTop - zBase);

        const p00 = project(x0, y0, z00);
        const p10 = project(x1, y0, z10);
        const p11 = project(x1, y1, z11);
        const p01 = project(x0, y1, z01);

        const avgZ = (v00 + v10 + v11 + v01) / 4;
        const normVal = (avgZ - zMin) / zSpan;

        const dx = z10 - z00 + (z11 - z01);
        const dy = z01 - z00 + (z11 - z10);
        const shade = Math.max(0.84, Math.min(1.08, 0.98 - dx * 0.25 + dy * 0.2));

        quads.push({
          pts: [p00, p10, p11, p01],
          depth: (p00.depth + p10.depth + p11.depth + p01.depth) / 4,
          normVal,
          shade,
        });
      }
    }

    quads.sort((a, b) => b.depth - a.depth);

    for (const q of quads) {
      const [cr, cg, cb] = sampleSurfaceRgb(q.normVal, activePalette);
      const r = Math.min(255, Math.max(0, Math.round(cr * q.shade)));
      const g = Math.min(255, Math.max(0, Math.round(cg * q.shade)));
      const b = Math.min(255, Math.max(0, Math.round(cb * q.shade)));
      ctx.beginPath();
      ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
      ctx.lineTo(q.pts[1].sx, q.pts[1].sy);
      ctx.lineTo(q.pts[2].sx, q.pts[2].sy);
      ctx.lineTo(q.pts[3].sx, q.pts[3].sy);
      ctx.closePath();
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fill();
      ctx.strokeStyle = theme.isDark ? 'rgba(255,255,255,0.16)' : 'rgba(15,23,42,0.18)';
      ctx.lineWidth = 0.65;
      ctx.stroke();
    }

    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = theme.chartAxis;
    ctx.textAlign = 'center';

    const xTickIndices = [0, Math.floor((cols - 1) / 2), cols - 1];
    Array.from(new Set(xTickIndices)).forEach((ci) => {
      const x = -1 + (2 * ci) / (cols - 1);
      const p = project(x, 1.12, zBase);
      ctx.fillText(meta.xLabels[ci] ?? '', p.sx, p.sy + 4);
    });
    const xTitlePos = project(0, 1.38, zBase);
    ctx.font = 'bold 11px "DM Sans", sans-serif';
    ctx.fillStyle = theme.chartText;
    ctx.fillText(meta.xAxisLabel, xTitlePos.sx, xTitlePos.sy + 4);

    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = theme.chartAxis;
    const yTickIndices = [0, Math.floor((rows - 1) / 2), rows - 1];
    Array.from(new Set(yTickIndices)).forEach((ri) => {
      const y = -1 + (2 * ri) / (rows - 1);
      const p = project(-1.14, y, zBase);
      ctx.fillText(meta.yLabels[ri] ?? '', p.sx, p.sy + 4);
    });
    const yTitlePos = project(-1.42, 0, zBase);
    ctx.font = 'bold 11px "DM Sans", sans-serif';
    ctx.fillStyle = theme.chartText;
    ctx.fillText(meta.yAxisLabel, yTitlePos.sx, yTitlePos.sy + 4);

    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = theme.chartAxis;
    ctx.textAlign = 'right';
    [0, 0.5, 1].forEach((f) => {
      const z = zBase + f * (zTop - zBase);
      const p = project(-1.08, -1.04, z);
      ctx.fillText((zMin + f * zSpan).toFixed(2), p.sx - 2, p.sy + 3);
    });
    const zTitlePos = project(-1.1, -1.04, zTop + 0.16);
    ctx.font = 'bold 11px "DM Sans", sans-serif';
    ctx.fillStyle = theme.chartText;
    ctx.textAlign = 'center';
    ctx.fillText(meta.zAxisLabel, zTitlePos.sx, zTitlePos.sy);

    const barX = width - 82;
    const barY = 74;
    const barW = 14;
    const barH = 210;
    for (let i = 0; i < barH; i++) {
      const t = 1 - i / (barH - 1);
      const [cr, cg, cb] = sampleSurfaceRgb(t, activePalette);
      ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
      ctx.fillRect(barX, barY + i, barW, 1.5);
    }
    ctx.strokeStyle = theme.isDark ? '#475569' : '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.strokeRect(barX, barY, barW, barH);

    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = theme.chartText;
    ctx.textAlign = 'left';
    [1, 0.75, 0.5, 0.25, 0].forEach((t) => {
      const val = zMin + t * zSpan;
      const py = barY + (1 - t) * barH + 3;
      ctx.fillText(val.toFixed(2), barX + barW + 6, py);
    });
    ctx.font = 'bold 10px "DM Sans", sans-serif';
    ctx.fillStyle = theme.chartText;
    ctx.fillText(meta.zAxisLabel, barX - 2, barY - 10);

    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = theme.chartAxis;
    ctx.textAlign = 'left';
    ctx.fillText(`Azimuth ${azimuth}° · Elevation ${elevation}° · ${activePalette}`, 14, height - 12);
  }, [meta, azimuth, elevation, activePalette, theme]);

  const handleExportPNG = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = `${id}_3d.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
    onNotify(`Exported 3D figure "${title}" as PNG.`);
  };

  return (
    <div className="space-y-2.5">
      <div className="relative overflow-hidden rounded-md border border-slate-200 bg-white">
        <canvas
          ref={canvasRef}
          className="h-[340px] w-full cursor-grab active:cursor-grabbing select-none"
          style={{ width: '100%', height: '340px', objectFit: 'contain' }}
          onPointerDown={(e) => {
            dragRef.current = { active: true, x: e.clientX, y: e.clientY, az: azimuth, el: elevation };
            (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!dragRef.current.active) return;
            const dx = e.clientX - dragRef.current.x;
            const dy = e.clientY - dragRef.current.y;
            setAzimuth(Math.max(-180, Math.min(180, Math.round(dragRef.current.az - dx * 0.45))));
            setElevation(Math.max(8, Math.min(78, Math.round(dragRef.current.el + dy * 0.35))));
          }}
          onPointerUp={() => {
            dragRef.current.active = false;
          }}
        />
        <span className="pointer-events-none absolute right-2 top-2 rounded border border-slate-200 bg-white/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
          Drag to rotate
        </span>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-md bg-slate-50 px-3 py-2 text-[11px] text-slate-700">
        <div className="flex flex-wrap items-center gap-4">
          <label className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="font-medium">Az</span>
            <input
              type="range"
              min={-180}
              max={180}
              value={azimuth}
              onChange={(e) => setAzimuth(Number(e.target.value))}
              className="w-20"
            />
            <span className="w-9 font-mono tabular-nums text-slate-500">{azimuth}°</span>
          </label>
          <label className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="font-medium">El</span>
            <input
              type="range"
              min={8}
              max={78}
              value={elevation}
              onChange={(e) => setElevation(Number(e.target.value))}
              className="w-20"
            />
            <span className="w-8 font-mono tabular-nums text-slate-500">{elevation}°</span>
          </label>
          <select
            value={localPalette ?? 'global'}
            onChange={(e) =>
              setLocalPalette(e.target.value === 'global' ? null : (e.target.value as SurfacePaletteId))
            }
            className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] text-slate-800"
          >
            <option value="global">Colors: Global ({surfacePaletteId})</option>
            {SURFACE_PALETTES.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setAzimuth(-42);
              setElevation(28);
              setLocalPalette(null);
            }}
            className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 whitespace-nowrap"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
          <button
            type="button"
            onClick={handleExportPNG}
            className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 whitespace-nowrap"
          >
            <Download className="h-3 w-3" />
            3D PNG
          </button>
        </div>
      </div>
    </div>
  );
};
