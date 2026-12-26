import React, { useEffect, useRef, useState } from 'react';
import { Check, Palette, RotateCcw } from 'lucide-react';
import {
  FIGURE_PALETTES,
  SURFACE_PALETTES,
  THEME_TEMPLATES,
  sampleSurfaceRgb,
} from '../data/themes';
import { useAppearance } from '../context/AppearanceContext';

function buildGradientCss(id: (typeof SURFACE_PALETTES)[number]['id']): string {
  const effective = id === 'auto' ? 'viridis' : id;
  const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const [r, g, b] = sampleSurfaceRgb(t, effective);
    return `rgb(${r},${g},${b})`;
  });
  return `linear-gradient(to right, ${stops.join(', ')})`;
}

export const ThemePopover: React.FC = () => {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const {
    themeId,
    figurePaletteId,
    surfacePaletteId,
    customPrimaryColor,
    seriesColors,
    setThemeId,
    setFigurePaletteId,
    setSurfacePaletteId,
    setCustomPrimaryColor,
    resetAppearance,
  } = useAppearance();

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, [open]);

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-label="Choose color template and figure colors"
        className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-900"
      >
        <Palette className="h-3.5 w-3.5" />
        <span>Colors</span>
      </button>

      {open && (
        <div className="fixed right-4 top-14 z-50 w-80 max-w-[calc(100vw-2rem)] rounded-lg border border-slate-200 bg-white p-4 shadow-xl space-y-4">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <span className="font-display text-xs font-bold text-slate-900">
              Template & Figure Colors
            </span>
            <button
              type="button"
              onClick={resetAppearance}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 hover:text-slate-900"
            >
              <RotateCcw className="h-3 w-3" />
              Reset
            </button>
          </div>

          {/* Color-only app templates */}
          <div>
            <div className="mb-1.5 text-[11px] font-semibold text-slate-700">
              App Color Template
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {THEME_TEMPLATES.map((t) => {
                const active = themeId === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setThemeId(t.id)}
                    className={`flex items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left text-[11px] transition-colors ${
                      active
                        ? 'border-blue-900 bg-slate-50 font-semibold text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <span className="flex items-center gap-1.5 min-w-0">
                      <span className="inline-flex shrink-0 overflow-hidden rounded border border-slate-300">
                        {t.swatches.map((hex, i) => (
                          <span
                            key={i}
                            style={{ backgroundColor: hex }}
                            className="h-3.5 w-2.5"
                          />
                        ))}
                      </span>
                      <span className="truncate">{t.name.split(' ')[0]}</span>
                    </span>
                    {active && <Check className="h-3 w-3 shrink-0 text-blue-900" />}
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2D Figure colors */}
          <div className="border-t border-slate-200 pt-3">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-semibold text-slate-700">
                2D Figure Palette
              </span>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-[10px] text-slate-600">
                <span>Primary</span>
                <input
                  type="color"
                  value={customPrimaryColor || seriesColors[0]}
                  onChange={(e) => setCustomPrimaryColor(e.target.value)}
                  className="h-4 w-5 cursor-pointer rounded border border-slate-300 bg-transparent p-0"
                />
              </label>
            </div>
            <div className="grid grid-cols-1 gap-1">
              {FIGURE_PALETTES.map((p) => {
                const active = figurePaletteId === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setFigurePaletteId(p.id)}
                    className={`flex items-center justify-between rounded-md border px-2 py-1 text-[11px] transition-colors ${
                      active
                        ? 'border-blue-900 bg-slate-50 font-semibold text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <span>{p.name}</span>
                    <span className="inline-flex items-center gap-0.5">
                      {p.colors.map((hex, i) => (
                        <span
                          key={i}
                          style={{ backgroundColor: hex }}
                          className="h-3 w-3 rounded-[2px]"
                        />
                      ))}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 3D & Heatmap ramp */}
          <div className="border-t border-slate-200 pt-3">
            <div className="mb-1.5 text-[11px] font-semibold text-slate-700">
              3D Surface & Heatmap Colors
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {SURFACE_PALETTES.map((p) => {
                const active = surfacePaletteId === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setSurfacePaletteId(p.id)}
                    className={`flex flex-col gap-1 rounded-md border px-2 py-1 text-left text-[10px] transition-colors ${
                      active
                        ? 'border-blue-900 bg-slate-50 font-semibold text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <span className="truncate">{p.name}</span>
                    <span
                      style={{ background: buildGradientCss(p.id) }}
                      className="h-2 w-full rounded-[2px]"
                    />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
