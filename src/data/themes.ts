export type ThemeId =
  | 'academic_navy'
  | 'emerald_journal'
  | 'oxford_burgundy'
  | 'amber_paper'
  | 'nordic_indigo'
  | 'midnight_studio';

export type FigurePaletteId =
  | 'classic'
  | 'grayscale'
  | 'viridis'
  | 'ocean_coral'
  | 'warm_monograph'
  | 'emerald_gold';

export type SurfacePaletteId =
  | 'auto'
  | 'viridis'
  | 'plasma'
  | 'inferno'
  | 'coolwarm'
  | 'diverging'
  | 'sequential'
  | 'emerald'
  | 'grayscale';

export interface ThemeTemplate {
  id: ThemeId;
  name: string;
  description: string;
  swatches: [string, string, string];
  isDark: boolean;
  chartBg: string;
  chartGrid: string;
  chartAxis: string;
  chartText: string;
}

export interface FigurePalette {
  id: FigurePaletteId;
  name: string;
  colors: [string, string, string, string, string];
}

export interface SurfacePaletteDef {
  id: SurfacePaletteId;
  name: string;
  stops: [number, number, number][];
}

export const THEME_TEMPLATES: ThemeTemplate[] = [
  {
    id: 'academic_navy',
    name: 'Academic Navy',
    description: 'Crisp white & slate with deep navy',
    swatches: ['#ffffff', '#e2e8f0', '#1e3a8a'],
    isDark: false,
    chartBg: '#ffffff',
    chartGrid: '#f1f5f9',
    chartAxis: '#64748b',
    chartText: '#0f172a',
  },
  {
    id: 'emerald_journal',
    name: 'Emerald Journal',
    description: 'Light stone with forest emerald accents',
    swatches: ['#fcfcfb', '#d6d3d1', '#065f46'],
    isDark: false,
    chartBg: '#ffffff',
    chartGrid: '#f0f2ef',
    chartAxis: '#57534e',
    chartText: '#1c1917',
  },
  {
    id: 'oxford_burgundy',
    name: 'Oxford Burgundy',
    description: 'Clean white with journal burgundy',
    swatches: ['#ffffff', '#e5e7eb', '#7f1d1d'],
    isDark: false,
    chartBg: '#ffffff',
    chartGrid: '#f3f4f6',
    chartAxis: '#52525b',
    chartText: '#18181b',
  },
  {
    id: 'amber_paper',
    name: 'Amber Paper',
    description: 'Warm monograph cream with burnt amber',
    swatches: ['#fffcf5', '#e7dfd0', '#9a3412'],
    isDark: false,
    chartBg: '#fffdf9',
    chartGrid: '#f2eadb',
    chartAxis: '#78716c',
    chartText: '#292524',
  },
  {
    id: 'nordic_indigo',
    name: 'Nordic Indigo',
    description: 'Cool slate canvas with indigo accents',
    swatches: ['#f8fafc', '#cbd5e1', '#3730a3'],
    isDark: false,
    chartBg: '#ffffff',
    chartGrid: '#eef2f6',
    chartAxis: '#475569',
    chartText: '#0f172a',
  },
  {
    id: 'midnight_studio',
    name: 'Midnight Studio',
    description: 'High-contrast dark research studio',
    swatches: ['#0f172a', '#334155', '#3b82f6'],
    isDark: true,
    chartBg: '#111827',
    chartGrid: '#1f2937',
    chartAxis: '#94a3b8',
    chartText: '#f1f5f9',
  },
];

export const FIGURE_PALETTES: FigurePalette[] = [
  {
    id: 'classic',
    name: 'Classic Academic',
    colors: ['#1e3a8a', '#0f766e', '#b91c1c', '#b45309', '#6d28d9'],
  },
  {
    id: 'ocean_coral',
    name: 'Ocean & Coral',
    colors: ['#0369a1', '#0d9488', '#e11d48', '#d97706', '#4f46e5'],
  },
  {
    id: 'viridis',
    name: 'Viridis Scientific',
    colors: ['#440154', '#3b528b', '#21918c', '#35b779', '#ca8a04'],
  },
  {
    id: 'warm_monograph',
    name: 'Warm Monograph',
    colors: ['#9a3412', '#0f766e', '#b45309', '#7f1d1d', '#57534e'],
  },
  {
    id: 'emerald_gold',
    name: 'Emerald & Gold',
    colors: ['#065f46', '#b45309', '#1e3a8a', '#be123c', '#0d9488'],
  },
  {
    id: 'grayscale',
    name: 'Journal Print (B&W)',
    colors: ['#0f172a', '#475569', '#64748b', '#94a3b8', '#334155'],
  },
];

export const SURFACE_PALETTES: SurfacePaletteDef[] = [
  {
    id: 'auto',
    name: 'Auto (Recommended)',
    stops: [
      [68, 1, 84],
      [33, 145, 140],
      [253, 231, 37],
    ],
  },
  {
    id: 'viridis',
    name: 'Viridis',
    stops: [
      [68, 1, 84],
      [59, 82, 139],
      [33, 145, 140],
      [94, 201, 98],
      [253, 231, 37],
    ],
  },
  {
    id: 'plasma',
    name: 'Plasma',
    stops: [
      [13, 8, 135],
      [126, 3, 168],
      [204, 71, 120],
      [248, 149, 64],
      [240, 249, 33],
    ],
  },
  {
    id: 'inferno',
    name: 'Inferno',
    stops: [
      [0, 0, 4],
      [87, 16, 110],
      [188, 55, 84],
      [249, 142, 9],
      [252, 255, 164],
    ],
  },
  {
    id: 'coolwarm',
    name: 'Coolwarm',
    stops: [
      [59, 76, 192],
      [141, 176, 254],
      [242, 242, 242],
      [244, 154, 123],
      [180, 4, 38],
    ],
  },
  {
    id: 'diverging',
    name: 'Red–White–Navy',
    stops: [
      [185, 28, 28],
      [248, 250, 252],
      [30, 58, 138],
    ],
  },
  {
    id: 'sequential',
    name: 'Navy Sequential',
    stops: [
      [239, 246, 255],
      [147, 197, 253],
      [30, 58, 138],
    ],
  },
  {
    id: 'emerald',
    name: 'Emerald Sequential',
    stops: [
      [236, 253, 245],
      [52, 211, 153],
      [6, 95, 70],
    ],
  },
  {
    id: 'grayscale',
    name: 'Grayscale Print',
    stops: [
      [241, 245, 249],
      [100, 116, 139],
      [15, 23, 42],
    ],
  },
];

export function sampleSurfaceRgb(
  t: number,
  paletteId: Exclude<SurfacePaletteId, 'auto'>
): [number, number, number] {
  const def = SURFACE_PALETTES.find((p) => p.id === paletteId) ?? SURFACE_PALETTES[1];
  const stops = def.stops;
  const u = Math.max(0, Math.min(1, t));
  const pos = u * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(pos));
  const frac = pos - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

export function getThemeTemplate(id: ThemeId): ThemeTemplate {
  return THEME_TEMPLATES.find((t) => t.id === id) ?? THEME_TEMPLATES[0];
}

export function getFigurePalette(id: FigurePaletteId): FigurePalette {
  return FIGURE_PALETTES.find((p) => p.id === id) ?? FIGURE_PALETTES[0];
}
