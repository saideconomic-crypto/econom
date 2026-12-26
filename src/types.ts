export type TopView = 'workbench' | 'catalog' | 'transforms' | 'simulation' | 'notebook';

export type Frequency = 'Daily' | 'Weekly' | 'Monthly' | 'Quarterly' | 'Annual' | 'Index';

export interface DataRow {
  [key: string]: string | number | null;
}

export interface Dataset {
  id: string;
  name: string;
  description: string;
  sourceLabel: string;
  frequency: Frequency;
  dateColumn: string;
  columns: string[];
  numericColumns: string[];
  rows: DataRow[];
  isUploaded?: boolean;
}

export interface TransformParamDef {
  key: string;
  label: string;
  type: 'number' | 'integer' | 'select';
  default: number | string;
  min?: number;
  max?: number;
  step?: number;
  options?: { value: string; label: string }[];
}

export interface TransformFormula {
  id: string;
  index: number;
  name: string;
  category: TransformCategory;
  formula: string;
  description: string;
  params: TransformParamDef[];
  requiresPositive?: boolean;
  requiresUnitInterval?: boolean;
  pythonTemplate: (col: string, params: Record<string, number | string>) => string;
  apply: (values: (number | null)[], params: Record<string, number | string>) => (number | null)[];
}

export type TransformCategory =
  | 'Log & Power'
  | 'Differencing & Growth'
  | 'Ratios & Indexes'
  | 'Scaling & Normalization'
  | 'Ranks & Distributional'
  | 'Rolling & Expanding'
  | 'Filters & Smoothing'
  | 'Partial-Sum & Asymmetric'
  | 'Spectral, Fourier & Wavelet'
  | 'Lags, Leads & Basis';

export interface TransformHistoryItem {
  id: string;
  timestamp: string;
  datasetId: string;
  sourceColumn: string;
  newColumn: string;
  formulaId: string;
  formulaName: string;
  params: Record<string, number | string>;
  pythonCode: string;
}

export type FamilyId =
  | 'explore'
  | 'arima'
  | 'unit_root'
  | 'cointegration'
  | 'ardl'
  | 'var'
  | 'volatility'
  | 'quantile_wavelet'
  | 'causality'
  | 'regime_lp_ml'
  | 'diagnostics'
  | 'reference';

export interface CatalogSubOption {
  id: string;
  label: string;
  canonicalMethodId: string;
  description?: string;
}

export interface CatalogPage {
  id: string;
  code: string;
  title: string;
  shortTitle: string;
  family: FamilyId;
  familyLabel: string;
  stage: 'explore' | 'identification' | 'estimation' | 'causality' | 'validation' | 'reference';
  mode: 'live' | 'python_ready';
  liveEngine?: string;
  summary: string;
  equation: string;
  hypotheses?: string;
  pythonPackages: string[];
  citation: string;
  needsExog?: boolean;
  needsMultiSeries?: boolean;
  isIntervention?: boolean;
  subOptions: CatalogSubOption[];
}

export interface TableColumn {
  key: string;
  label: string;
  align?: 'left' | 'right' | 'center';
  decimals?: number;
  isPValue?: boolean;
}

export interface ResultTable {
  id: string;
  title: string;
  subtitle?: string;
  columns: TableColumn[];
  rows: Record<string, string | number | null>[];
  footnote?: string;
}

export interface MetricItem {
  label: string;
  value: string;
  detail?: string;
  tone?: 'neutral' | 'pass' | 'warn' | 'fail';
}

export interface ChartSpec {
  id: string;
  title: string;
  subtitle?: string;
  kind:
    | 'line'
    | 'forecast'
    | 'bar_acf'
    | 'irf'
    | 'cusum'
    | 'quantile_proc'
    | 'unit_circle'
    | 'heatmap'
    | 'surface3d'
    | 'scatter'
    | 'histogram';
  xKey?: string;
  series?: {
    key: string;
    label: string;
    color: string;
    dashed?: boolean;
    type?: 'line' | 'area' | 'bar';
  }[];
  data: Record<string, number | string | null>[];
  ciBound?: number;
  heatmapMeta?: {
    xLabels: string[];
    yLabels: string[];
    matrix: number[][];
    min: number;
    max: number;
    palette: 'diverging' | 'sequential';
    valueLabel: string;
  };
  surfaceMeta?: {
    xLabels: string[];
    yLabels: string[];
    matrix: number[][];
    min: number;
    max: number;
    palette: 'diverging' | 'sequential';
    xAxisLabel: string;
    yAxisLabel: string;
    zAxisLabel: string;
  };
  circleRoots?: { re: number; im: number; modulus: number }[];
  yLabel?: string;
  xLabel?: string;
  refLineY?: number;
  refLineX?: number;
}

export interface AnalysisOutput {
  pageId: string;
  pageTitle: string;
  subOptionId: string;
  subOptionLabel: string;
  mode: 'live' | 'python_ready';
  timestamp: string;
  headlineMetrics: MetricItem[];
  verdict?: {
    label: string;
    detail: string;
    tone: 'pass' | 'warn' | 'fail' | 'neutral';
  };
  tables: ResultTable[];
  charts: ChartSpec[];
  notes: string[];
  pythonCode: string;
  variablesUsed: {
    y: string;
    exog: string[];
    dateCol: string;
  };
  parameters: Record<string, string | number | boolean>;
}

export interface PinnedNotebookItem {
  id: string;
  savedAt: string;
  datasetName: string;
  output: AnalysisOutput;
  userNote?: string;
}

export interface ModelParams {
  yCol: string;
  exogCols: string[];
  p: number;
  d: number;
  q: number;
  P: number;
  D: number;
  Q: number;
  seasonalPeriod: number;
  maxLag: number;
  horizon: number;
  deterministic: 'none' | 'c' | 'ct';
  dMode: 'gph' | 'whittle' | 'css_grid' | 'fixed';
  fixedD: number;
  fourierK: number;
  breakType: 'c' | 't' | 'ct';
  interventionIndex: number;
  interventionType: 'pulse' | 'step' | 'ramp';
  exogScenario: 'last' | 'mean' | 'drift' | 'shock_up' | 'shock_down';
  exogShockPct: number;
  quantileTau: number;
  quantileOrder: 'asc' | 'desc';
  quantileGrid: string;
  delayD: number;
  regimeCount: number;
  surface3D: boolean;
  nardlAsymCols: string[];
  alpha: number;
  bootstrapReps: number;
  trainRatio: number;
  distribution: 'normal' | 't' | 'chi2' | 'f' | 'adf';
  df1: number;
  df2: number;
  testStatInput: number;
}
