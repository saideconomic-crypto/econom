import { TransformCategory, TransformFormula } from '../types';

export const TRANSFORM_CATEGORIES: TransformCategory[] = [
  'Log & Power',
  'Differencing & Growth',
  'Ratios & Indexes',
  'Scaling & Normalization',
  'Ranks & Distributional',
  'Rolling & Expanding',
  'Filters & Smoothing',
  'Partial-Sum & Asymmetric',
  'Spectral, Fourier & Wavelet',
  'Lags, Leads & Basis',
];

function validNums(vals: (number | null)[]): number[] {
  return vals.filter((v): v is number => v !== null && Number.isFinite(v));
}

function mean(arr: number[]): number {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function std(arr: number[], ddof = 1): number {
  if (arr.length <= ddof) return 1;
  const m = mean(arr);
  return Math.sqrt(arr.reduce((s, x) => s + (x - m) ** 2, 0) / (arr.length - ddof)) || 1;
}

function median(arr: number[]): number {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function quantile(arr: number[], q: number): number {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

function erfInv(x: number): number {
  const c = Math.max(-0.999999, Math.min(0.999999, x));
  const a = 0.147;
  const ln = Math.log(1 - c * c);
  const t1 = 2 / (Math.PI * a) + ln / 2;
  const sgn = c < 0 ? -1 : 1;
  return sgn * Math.sqrt(Math.max(0, Math.sqrt(t1 * t1 - ln / a) - t1));
}

function normalInv(p: number): number {
  const clamped = Math.max(1e-6, Math.min(1 - 1e-6, p));
  return Math.SQRT2 * erfInv(2 * clamped - 1);
}

function hpFilter(vals: (number | null)[], lambda: number): { trend: (number | null)[]; cycle: (number | null)[] } {
  const n = vals.length;
  const filled = vals.map((v) => v ?? 0);
  // Fill missing linearly for solve
  const vn = validNums(vals);
  const fallback = vn.length ? mean(vn) : 0;
  let last = fallback;
  for (let i = 0; i < n; i++) {
    if (vals[i] === null) filled[i] = last;
    else last = vals[i] as number;
  }
  if (n < 5) {
    return { trend: vals, cycle: vals.map(() => 0) };
  }
  // Pentadiagonal solve (I + lambda * K'K) g = y via banded Gaussian elimination
  const a: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) a[i][i] = 1;
  for (let i = 0; i < n - 2; i++) {
    const idx = [i, i + 1, i + 2];
    const coef = [1, -2, 1];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        a[idx[r]][idx[c]] += lambda * coef[r] * coef[c];
      }
    }
  }
  const b = [...filled];
  for (let i = 0; i < n; i++) {
    const piv = a[i][i] || 1e-12;
    const end = Math.min(n, i + 3);
    for (let j = i + 1; j < end; j++) {
      const f = a[j][i] / piv;
      if (Math.abs(f) < 1e-14) continue;
      for (let k = i; k < end; k++) a[j][k] -= f * a[i][k];
      b[j] -= f * b[i];
    }
  }
  const g = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    const end = Math.min(n, i + 3);
    for (let k = i + 1; k < end; k++) s -= a[i][k] * g[k];
    g[i] = s / (a[i][i] || 1e-12);
  }
  return {
    trend: vals.map((v, i) => (v === null ? null : g[i])),
    cycle: vals.map((v, i) => (v === null ? null : v - g[i])),
  };
}

function fractionalDiff(vals: (number | null)[], d: number, maxTerms = 80): (number | null)[] {
  const weights: number[] = [1];
  for (let k = 1; k < maxTerms; k++) {
    const w = (-weights[k - 1] * (d - k + 1)) / k;
    weights.push(w);
    if (Math.abs(w) < 1e-5) break;
  }
  return vals.map((v, t) => {
    if (v === null) return null;
    let sum = 0;
    let ok = true;
    const lim = Math.min(t + 1, weights.length);
    for (let k = 0; k < lim; k++) {
      const x = vals[t - k];
      if (x === null) {
        ok = false;
        break;
      }
      sum += weights[k] * x;
    }
    return ok && t >= 4 ? sum : null;
  });
}

function rollingApply(vals: (number | null)[], w: number, fn: (arr: number[]) => number | null): (number | null)[] {
  const win = Math.max(2, Math.floor(w));
  return vals.map((_, i) => {
    if (i + 1 < win) return null;
    const slice = vals.slice(i + 1 - win, i + 1).filter((v): v is number => v !== null);
    return slice.length >= Math.max(2, Math.floor(win * 0.6)) ? fn(slice) : null;
  });
}

function expandingApply(vals: (number | null)[], fn: (arr: number[]) => number | null): (number | null)[] {
  const seen: number[] = [];
  return vals.map((v) => {
    if (v !== null) seen.push(v);
    return seen.length >= 2 ? fn(seen) : null;
  });
}

function roundOut(v: number | null): number | null {
  if (v === null || !Number.isFinite(v)) return null;
  return Number(v.toFixed(6));
}

function wrap(vals: (number | null)[]): (number | null)[] {
  return vals.map(roundOut);
}

const rawTransforms: Omit<TransformFormula, 'index'>[] = [
  // === 1. Log & Power (10) ===
  {
    id: 'ln',
    name: 'Natural Log',
    category: 'Log & Power',
    formula: 'ln(x_t)',
    description: 'Stabilizes exponential growth and variance; interprets differences as approximate percent changes.',
    params: [],
    requiresPositive: true,
    pythonTemplate: (c) => `np.log(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 ? Math.log(v) : null))),
  },
  {
    id: 'log10',
    name: 'Base-10 Log',
    category: 'Log & Power',
    formula: 'log₁₀(x_t)',
    description: 'Order-of-magnitude logarithmic scaling.',
    params: [],
    requiresPositive: true,
    pythonTemplate: (c) => `np.log10(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 ? Math.log10(v) : null))),
  },
  {
    id: 'log2',
    name: 'Base-2 Log',
    category: 'Log & Power',
    formula: 'log₂(x_t)',
    description: 'Doubling-rate logarithmic scaling.',
    params: [],
    requiresPositive: true,
    pythonTemplate: (c) => `np.log2(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 ? Math.log2(v) : null))),
  },
  {
    id: 'log1p',
    name: 'Shifted Log (1+x)',
    category: 'Log & Power',
    formula: 'ln(1 + x_t)',
    description: 'Handles zero-valued non-negative economic series smoothly.',
    params: [],
    pythonTemplate: (c) => `np.log1p(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > -1 ? Math.log1p(v) : null))),
  },
  {
    id: 'asinh',
    name: 'Inverse Hyperbolic Sine (IHS)',
    category: 'Log & Power',
    formula: 'asinh(θ·x_t) = ln(θx + √(θ²x²+1))',
    description: 'Log-like transformation defined for negative, zero, and positive values.',
    params: [{ key: 'theta', label: 'Scale θ', type: 'number', default: 1, min: 0.01, max: 100, step: 0.1 }],
    pythonTemplate: (c, p) => `np.arcsinh(${p.theta} * df['${c}'])`,
    apply: (vs, p) => wrap(vs.map((v) => (v !== null ? Math.asinh(Number(p.theta) * v) : null))),
  },
  {
    id: 'boxcox',
    name: 'Box-Cox Power',
    category: 'Log & Power',
    formula: '(x_t^λ − 1) / λ  (λ≠0), ln(x_t) (λ=0)',
    description: 'Parametric power family for variance stabilization and normality.',
    params: [{ key: 'lam', label: 'Lambda λ', type: 'number', default: 0.5, min: -2, max: 3, step: 0.1 }],
    requiresPositive: true,
    pythonTemplate: (c, p) => `((df['${c}']**${p.lam} - 1) / ${p.lam}) if ${p.lam} != 0 else np.log(df['${c}'])`,
    apply: (vs, p) => {
      const lam = Number(p.lam);
      return wrap(vs.map((v) => (v !== null && v > 0 ? (Math.abs(lam) < 1e-8 ? Math.log(v) : (v ** lam - 1) / lam) : null)));
    },
  },
  {
    id: 'yeojohnson',
    name: 'Yeo-Johnson Power',
    category: 'Log & Power',
    formula: 'Piecewise signed power transform(λ)',
    description: 'Generalizes Box-Cox to handle negative and zero observations.',
    params: [{ key: 'lam', label: 'Lambda λ', type: 'number', default: 0.5, min: -2, max: 3, step: 0.1 }],
    pythonTemplate: (c, p) => `pd.Series(PowerTransformer(method='yeo-johnson').fit_transform(df[['${c}']]).ravel(), index=df.index)  # lambda=${p.lam}`,
    apply: (vs, p) => {
      const l = Number(p.lam);
      return wrap(
        vs.map((v) => {
          if (v === null) return null;
          if (v >= 0) return Math.abs(l) < 1e-8 ? Math.log1p(v) : ((v + 1) ** l - 1) / l;
          return Math.abs(l - 2) < 1e-8 ? -Math.log1p(-v) : -((-v + 1) ** (2 - l) - 1) / (2 - l);
        })
      );
    },
  },
  {
    id: 'sqrt',
    name: 'Square Root',
    category: 'Log & Power',
    formula: '√x_t',
    description: 'Stabilizes variance for count-like non-negative data.',
    params: [],
    requiresPositive: true,
    pythonTemplate: (c) => `np.sqrt(df['${c}'].clip(lower=0))`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v >= 0 ? Math.sqrt(v) : null))),
  },
  {
    id: 'cbrt',
    name: 'Signed Cube Root',
    category: 'Log & Power',
    formula: 'cbrt(x_t)',
    description: 'Compresses extreme tails while preserving sign.',
    params: [],
    pythonTemplate: (c) => `np.cbrt(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.cbrt(v) : null))),
  },
  {
    id: 'power_k',
    name: 'Power (x^k)',
    category: 'Log & Power',
    formula: 'x_t^k',
    description: 'Raises each observation to exponent k (e.g., quadratic or reciprocal).',
    params: [{ key: 'k', label: 'Exponent k', type: 'number', default: 2, min: -4, max: 5, step: 0.5 }],
    pythonTemplate: (c, p) => `df['${c}'] ** ${p.k}`,
    apply: (vs, p) => {
      const k = Number(p.k);
      return wrap(vs.map((v) => (v !== null ? (v === 0 && k < 0 ? null : v ** k) : null)));
    },
  },

  // === 2. Differencing & Growth (10) ===
  {
    id: 'diff1',
    name: 'First Difference',
    category: 'Differencing & Growth',
    formula: 'Δx_t = x_t − x_{t−1}',
    description: 'Removes stochastic unit root or linear trend.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff(1)`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? v - (vs[i - 1] as number) : null))),
  },
  {
    id: 'diff2',
    name: 'Second Difference',
    category: 'Differencing & Growth',
    formula: 'Δ²x_t = Δx_t − Δx_{t−1}',
    description: 'Removes I(2) integration or quadratic trend.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff(2)  # iterated: .diff().diff()`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 1 && v !== null && vs[i - 1] !== null && vs[i - 2] !== null ? v - 2 * (vs[i - 1] as number) + (vs[i - 2] as number) : null))),
  },
  {
    id: 'diff_k',
    name: 'Seasonal / k-Lag Difference',
    category: 'Differencing & Growth',
    formula: 'Δ_k x_t = x_t − x_{t−k}',
    description: 'Removes periodic seasonality at period k (4=Q, 12=M).',
    params: [{ key: 'k', label: 'Lag k', type: 'integer', default: 4, min: 1, max: 52, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].diff(${p.k})`,
    apply: (vs, p) => {
      const k = Math.max(1, Math.floor(Number(p.k)));
      return wrap(vs.map((v, i) => (i >= k && v !== null && vs[i - k] !== null ? v - (vs[i - k] as number) : null)));
    },
  },
  {
    id: 'pct_change',
    name: 'Simple Growth Rate (%)',
    category: 'Differencing & Growth',
    formula: '100 · (x_t − x_{t−1}) / x_{t−1}',
    description: 'Period-over-period percentage change.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].pct_change(1) * 100`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null && vs[i - 1] !== 0 ? ((v - (vs[i - 1] as number)) / (vs[i - 1] as number)) * 100 : null))),
  },
  {
    id: 'log_return',
    name: 'Log Return (×100)',
    category: 'Differencing & Growth',
    formula: '100 · (ln x_t − ln x_{t−1})',
    description: 'Continuously compounded return or growth rate.',
    params: [],
    requiresPositive: true,
    pythonTemplate: (c) => `np.log(df['${c}']).diff() * 100`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null && v > 0 && (vs[i - 1] as number) > 0 ? (Math.log(v) - Math.log(vs[i - 1] as number)) * 100 : null))),
  },
  {
    id: 'yoy_growth',
    name: 'Period-k Growth (%)',
    category: 'Differencing & Growth',
    formula: '100 · (x_t / x_{t−k} − 1)',
    description: 'Year-over-year percentage change (k=4 quarterly, k=12 monthly).',
    params: [{ key: 'k', label: 'Periods k', type: 'integer', default: 12, min: 1, max: 52, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].pct_change(${p.k}) * 100`,
    apply: (vs, p) => {
      const k = Math.max(1, Math.floor(Number(p.k)));
      return wrap(vs.map((v, i) => (i >= k && v !== null && vs[i - k] !== null && vs[i - k] !== 0 ? (v / (vs[i - k] as number) - 1) * 100 : null)));
    },
  },
  {
    id: 'ann_growth',
    name: 'Annualized Growth (%)',
    category: 'Differencing & Growth',
    formula: '100 · ((x_t / x_{t−1})^m − 1)',
    description: 'Compounds single-period growth to annual rate using frequency m.',
    params: [{ key: 'm', label: 'Obs/Year m', type: 'integer', default: 4, min: 1, max: 252, step: 1 }],
    requiresPositive: true,
    pythonTemplate: (c, p) => `((df['${c}'] / df['${c}'].shift(1)) ** ${p.m} - 1) * 100`,
    apply: (vs, p) => {
      const m = Number(p.m);
      return wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null && v > 0 && (vs[i - 1] as number) > 0 ? ((v / (vs[i - 1] as number)) ** m - 1) * 100 : null)));
    },
  },
  {
    id: 'frac_diff',
    name: 'Fractional Difference (1−L)^d',
    category: 'Differencing & Growth',
    formula: 'Σ_{k=0}^K (-1)^k C(d,k) x_{t−k}',
    description: 'Preserves long memory while achieving stationarity (ARFIMA core operator).',
    params: [{ key: 'd', label: 'Order d', type: 'number', default: 0.35, min: -0.5, max: 1.5, step: 0.05 }],
    pythonTemplate: (c, p) => `fractional_diff(df['${c}'], d=${p.d})  # see models/arfima_arfimax.py`,
    apply: (vs, p) => wrap(fractionalDiff(vs, Number(p.d))),
  },
  {
    id: 'abs_change',
    name: 'Absolute First Change',
    category: 'Differencing & Growth',
    formula: '|x_t − x_{t−1}|',
    description: 'Unsigned magnitude of period-to-period moves.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff().abs()`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? Math.abs(v - (vs[i - 1] as number)) : null))),
  },
  {
    id: 'signed_accel',
    name: 'Velocity Acceleration',
    category: 'Differencing & Growth',
    formula: 'Δ(Δx_t / |x_{t−1}|)',
    description: 'Change in normalized momentum rate.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'].diff() / df['${c}'].shift(1).abs()).diff()`,
    apply: (vs) => {
      const mom = vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null && Math.abs(vs[i - 1] as number) > 1e-9 ? (v - (vs[i - 1] as number)) / Math.abs(vs[i - 1] as number) : null));
      return wrap(mom.map((v, i) => (i > 0 && v !== null && mom[i - 1] !== null ? v - (mom[i - 1] as number) : null)));
    },
  },

  // === 3. Ratios & Indexes (10) ===
  {
    id: 'base100',
    name: 'Base-100 Index',
    category: 'Ratios & Indexes',
    formula: '100 · x_t / x_0',
    description: 'Rebases series to 100 at the first valid observation.',
    params: [],
    pythonTemplate: (c) => `100 * df['${c}'] / df['${c}'].dropna().iloc[0]`,
    apply: (vs) => {
      const base = vs.find((v): v is number => v !== null && v !== 0);
      return wrap(vs.map((v) => (v !== null && base !== undefined ? (100 * v) / base : null)));
    },
  },
  {
    id: 'base100_mean',
    name: 'Mean-Rebased Index (100)',
    category: 'Ratios & Indexes',
    formula: '100 · x_t / x̄',
    description: 'Rebases the full sample average to 100.',
    params: [],
    pythonTemplate: (c) => `100 * df['${c}'] / df['${c}'].mean()`,
    apply: (vs) => {
      const m = mean(validNums(vs));
      return wrap(vs.map((v) => (v !== null && m !== 0 ? (100 * v) / m : null)));
    },
  },
  {
    id: 'ratio_max',
    name: 'Share of Maximum (%)',
    category: 'Ratios & Indexes',
    formula: '100 · x_t / max(x)',
    description: 'Expresses observations relative to peak level.',
    params: [],
    pythonTemplate: (c) => `100 * df['${c}'] / df['${c}'].max()`,
    apply: (vs) => {
      const mx = Math.max(...validNums(vs));
      return wrap(vs.map((v) => (v !== null && mx !== 0 ? (100 * v) / mx : null)));
    },
  },
  {
    id: 'drawdown',
    name: 'Peak-to-Trough Drawdown (%)',
    category: 'Ratios & Indexes',
    formula: '100 · (x_t / max_{s≤t} x_s − 1)',
    description: 'Cumulative percentage decline from running maximum.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] / df['${c}'].cummax() - 1) * 100`,
    apply: (vs) => {
      let peak = -Infinity;
      return wrap(
        vs.map((v) => {
          if (v === null) return null;
          if (v > peak) peak = v;
          return peak !== 0 ? (v / peak - 1) * 100 : null;
        })
      );
    },
  },
  {
    id: 'cumsum',
    name: 'Cumulative Sum',
    category: 'Ratios & Indexes',
    formula: 'Σ_{s=1}^t x_s',
    description: 'Integrates a stationary flow or return series into a level.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].cumsum()`,
    apply: (vs) => {
      let s = 0;
      return wrap(vs.map((v) => (v !== null ? (s += v) : null)));
    },
  },
  {
    id: 'cumprod_idx',
    name: 'Compounded Return Index',
    category: 'Ratios & Indexes',
    formula: '100 · Π_{s=1}^t (1 + x_s/100)',
    description: 'Builds wealth index from percentage returns.',
    params: [],
    pythonTemplate: (c) => `100 * (1 + df['${c}'].fillna(0) / 100).cumprod()`,
    apply: (vs) => {
      let idx = 100;
      return wrap(vs.map((v) => (v !== null ? (idx *= 1 + v / 100) : null)));
    },
  },
  {
    id: 'reciprocal',
    name: 'Reciprocal (1/x)',
    category: 'Ratios & Indexes',
    formula: '1 / x_t',
    description: 'Inverts rates or exchange quotes.',
    params: [],
    pythonTemplate: (c) => `1.0 / df['${c}'].replace(0, np.nan)`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v !== 0 ? 1 / v : null))),
  },
  {
    id: 'odds_ratio',
    name: 'Odds Ratio',
    category: 'Ratios & Indexes',
    formula: 'p_t / (1 − p_t)',
    description: 'Converts probabilities or shares in (0,1) to odds.',
    params: [],
    requiresUnitInterval: true,
    pythonTemplate: (c) => `df['${c}'] / (1 - df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 && v < 1 ? v / (1 - v) : null))),
  },
  {
    id: 'logit',
    name: 'Logit (Log-Odds)',
    category: 'Ratios & Indexes',
    formula: 'ln(p_t / (1 − p_t))',
    description: 'Maps bounded proportions in (0,1) to (−∞, +∞).',
    params: [],
    requiresUnitInterval: true,
    pythonTemplate: (c) => `np.log(df['${c}'] / (1 - df['${c}']))`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 && v < 1 ? Math.log(v / (1 - v)) : null))),
  },
  {
    id: 'arcsin_sqrt',
    name: 'Arcsine Square-Root',
    category: 'Ratios & Indexes',
    formula: 'arcsin(√p_t)',
    description: 'Angular variance-stabilizing transform for proportions in [0,1].',
    params: [],
    requiresUnitInterval: true,
    pythonTemplate: (c) => `np.arcsin(np.sqrt(df['${c}'].clip(0, 1)))`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v >= 0 && v <= 1 ? Math.asin(Math.sqrt(v)) : null))),
  },

  // === 4. Scaling & Normalization (10) ===
  {
    id: 'zscore',
    name: 'Z-Score Standardization',
    category: 'Scaling & Normalization',
    formula: '(x_t − x̄) / s',
    description: 'Zero mean and unit variance standardization.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].mean()) / df['${c}'].std()`,
    apply: (vs) => {
      const vn = validNums(vs);
      const m = mean(vn);
      const s = std(vn);
      return wrap(vs.map((v) => (v !== null ? (v - m) / s : null)));
    },
  },
  {
    id: 'demean',
    name: 'Demean (Center)',
    category: 'Scaling & Normalization',
    formula: 'x_t − x̄',
    description: 'Centers series around zero mean without rescaling.',
    params: [],
    pythonTemplate: (c) => `df['${c}'] - df['${c}'].mean()`,
    apply: (vs) => {
      const m = mean(validNums(vs));
      return wrap(vs.map((v) => (v !== null ? v - m : null)));
    },
  },
  {
    id: 'minmax',
    name: 'Min-Max [0, 1]',
    category: 'Scaling & Normalization',
    formula: '(x_t − min) / (max − min)',
    description: 'Linearly maps range onto unit interval [0, 1].',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].min()) / (df['${c}'].max() - df['${c}'].min())`,
    apply: (vs) => {
      const vn = validNums(vs);
      const lo = Math.min(...vn);
      const hi = Math.max(...vn);
      const rng = hi - lo || 1;
      return wrap(vs.map((v) => (v !== null ? (v - lo) / rng : null)));
    },
  },
  {
    id: 'minmax_sym',
    name: 'Min-Max [−1, 1]',
    category: 'Scaling & Normalization',
    formula: '2·(x_t − min)/(max − min) − 1',
    description: 'Symmetric scaling onto [−1, 1] for neural/STAR inputs.',
    params: [],
    pythonTemplate: (c) => `2 * (df['${c}'] - df['${c}'].min()) / (df['${c}'].max() - df['${c}'].min()) - 1`,
    apply: (vs) => {
      const vn = validNums(vs);
      const lo = Math.min(...vn);
      const hi = Math.max(...vn);
      const rng = hi - lo || 1;
      return wrap(vs.map((v) => (v !== null ? (2 * (v - lo)) / rng - 1 : null)));
    },
  },
  {
    id: 'robust_iqr',
    name: 'Robust IQR Scaler',
    category: 'Scaling & Normalization',
    formula: '(x_t − median) / IQR',
    description: 'Outlier-resistant centering and dispersion scaling.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].median()) / (df['${c}'].quantile(0.75) - df['${c}'].quantile(0.25))`,
    apply: (vs) => {
      const vn = validNums(vs);
      const med = median(vn);
      const iqr = quantile(vn, 0.75) - quantile(vn, 0.25) || 1;
      return wrap(vs.map((v) => (v !== null ? (v - med) / iqr : null)));
    },
  },
  {
    id: 'mad_zscore',
    name: 'Modified Z-Score (MAD)',
    category: 'Scaling & Normalization',
    formula: '0.6745 · (x_t − median) / MAD',
    description: 'Iglewicz-Hoaglin outlier-robust z-score.',
    params: [],
    pythonTemplate: (c) => `0.6745 * (df['${c}'] - df['${c}'].median()) / (df['${c}'] - df['${c}'].median()).abs().median()`,
    apply: (vs) => {
      const vn = validNums(vs);
      const med = median(vn);
      const mad = median(vn.map((x) => Math.abs(x - med))) || 1;
      return wrap(vs.map((v) => (v !== null ? (0.6745 * (v - med)) / mad : null)));
    },
  },
  {
    id: 'l2_norm',
    name: 'Unit L2 Vector Norm',
    category: 'Scaling & Normalization',
    formula: 'x_t / √(Σ x_s²)',
    description: 'Normalizes full series vector to Euclidean length 1.',
    params: [],
    pythonTemplate: (c) => `df['${c}'] / np.sqrt((df['${c}']**2).sum())`,
    apply: (vs) => {
      const norm = Math.sqrt(validNums(vs).reduce((s, x) => s + x * x, 0)) || 1;
      return wrap(vs.map((v) => (v !== null ? v / norm : null)));
    },
  },
  {
    id: 'decimal_scale',
    name: 'Decimal Scaling',
    category: 'Scaling & Normalization',
    formula: 'x_t / 10^j',
    description: 'Shifts decimal point so |x_t| < 1.',
    params: [],
    pythonTemplate: (c) => `df['${c}'] / (10 ** np.ceil(np.log10(df['${c}'].abs().max() + 1e-12)))`,
    apply: (vs) => {
      const mx = Math.max(...validNums(vs).map(Math.abs), 1);
      const div = 10 ** Math.ceil(Math.log10(mx + 1e-12));
      return wrap(vs.map((v) => (v !== null ? v / div : null)));
    },
  },
  {
    id: 'tanh_norm',
    name: 'Hyperbolic Tangent Estimator',
    category: 'Scaling & Normalization',
    formula: '0.5 · (tanh(0.01·z_t) + 1)',
    description: 'Smoothly squashes extreme z-scores into (0, 1).',
    params: [],
    pythonTemplate: (c) => `0.5 * (np.tanh(0.01 * (df['${c}'] - df['${c}'].mean()) / df['${c}'].std()) + 1)`,
    apply: (vs) => {
      const vn = validNums(vs);
      const m = mean(vn);
      const s = std(vn);
      return wrap(vs.map((v) => (v !== null ? 0.5 * (Math.tanh(0.5 * ((v - m) / s)) + 1) : null)));
    },
  },
  {
    id: 'sigmoid',
    name: 'Logistic Sigmoid',
    category: 'Scaling & Normalization',
    formula: '1 / (1 + exp(−z_t))',
    description: 'Maps standardized values to smooth transition weights (0, 1).',
    params: [],
    pythonTemplate: (c) => `1 / (1 + np.exp(-(df['${c}'] - df['${c}'].mean()) / df['${c}'].std()))`,
    apply: (vs) => {
      const vn = validNums(vs);
      const m = mean(vn);
      const s = std(vn);
      return wrap(vs.map((v) => (v !== null ? 1 / (1 + Math.exp(-((v - m) / s))) : null)));
    },
  },

  // === 5. Ranks & Distributional (10) ===
  {
    id: 'rank_pct',
    name: 'Empirical CDF (Percentile Rank)',
    category: 'Ranks & Distributional',
    formula: 'F_n(x_t) = rank(x_t) / (N+1)',
    description: 'Uniform quantile rank mapping into (0, 1).',
    params: [],
    pythonTemplate: (c) => `df['${c}'].rank(method='average') / (df['${c}'].count() + 1)`,
    apply: (vs) => {
      const vn = validNums(vs).sort((a, b) => a - b);
      const n = vn.length;
      return wrap(vs.map((v) => {
        if (v === null) return null;
        const idx = vn.findIndex((x) => x >= v);
        return (idx + 1) / (n + 1);
      }));
    },
  },
  {
    id: 'blom_normal',
    name: 'Normal Quantile Score (Blom)',
    category: 'Ranks & Distributional',
    formula: 'Φ⁻¹((r_t − 3/8) / (N + 1/4))',
    description: 'Inverse-normal rank score forcing Gaussian marginal distribution.',
    params: [],
    pythonTemplate: (c) => `stats.norm.ppf((df['${c}'].rank() - 0.375) / (df['${c}'].count() + 0.25))`,
    apply: (vs) => {
      const vn = validNums(vs).sort((a, b) => a - b);
      const n = vn.length;
      return wrap(vs.map((v) => {
        if (v === null) return null;
        const r = vn.findIndex((x) => x >= v) + 1;
        return normalInv((r - 0.375) / (n + 0.25));
      }));
    },
  },
  {
    id: 'winsor',
    name: 'Winsorized Series',
    category: 'Ranks & Distributional',
    formula: 'clip(x_t, Q_p, Q_{1−p})',
    description: 'Caps tail observations at symmetric quantiles.',
    params: [{ key: 'p', label: 'Tail prob p', type: 'number', default: 0.05, min: 0.01, max: 0.2, step: 0.01 }],
    pythonTemplate: (c, p) => `df['${c}'].clip(df['${c}'].quantile(${p.p}), df['${c}'].quantile(${1 - Number(p.p)}))`,
    apply: (vs, p) => {
      const vn = validNums(vs);
      const q = Number(p.p);
      const lo = quantile(vn, q);
      const hi = quantile(vn, 1 - q);
      return wrap(vs.map((v) => (v !== null ? Math.max(lo, Math.min(hi, v)) : null)));
    },
  },
  {
    id: 'trim_outliers',
    name: 'Trimmed Tails (IQR)',
    category: 'Ranks & Distributional',
    formula: 'NaN if |x_t − Q50| beyond k·IQR',
    description: 'Masks extreme IQR outliers as missing.',
    params: [{ key: 'k', label: 'Multiplier k', type: 'number', default: 1.5, min: 1, max: 4, step: 0.5 }],
    pythonTemplate: (c, p) => `df['${c}'].where(df['${c}'].between(q1 - ${p.k}*iqr, q3 + ${p.k}*iqr))`,
    apply: (vs, p) => {
      const vn = validNums(vs);
      const q1 = quantile(vn, 0.25);
      const q3 = quantile(vn, 0.75);
      const iqr = q3 - q1;
      const k = Number(p.k);
      return wrap(vs.map((v) => (v !== null && v >= q1 - k * iqr && v <= q3 + k * iqr ? v : null)));
    },
  },
  {
    id: 'probit',
    name: 'Inverse Normal (Probit)',
    category: 'Ranks & Distributional',
    formula: 'Φ⁻¹(p_t)',
    description: 'Maps probabilities in (0,1) to standard normal quantiles.',
    params: [],
    requiresUnitInterval: true,
    pythonTemplate: (c) => `stats.norm.ppf(df['${c}'].clip(1e-6, 1-1e-6))`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 && v < 1 ? normalInv(v) : null))),
  },
  {
    id: 'cloglog',
    name: 'Complementary Log-Log',
    category: 'Ranks & Distributional',
    formula: 'ln(−ln(1 − p_t))',
    description: 'Asymmetric link transform for hazard rates/shares.',
    params: [],
    requiresUnitInterval: true,
    pythonTemplate: (c) => `np.log(-np.log(1 - df['${c}'].clip(1e-6, 1-1e-6)))`,
    apply: (vs) => wrap(vs.map((v) => (v !== null && v > 0 && v < 1 ? Math.log(-Math.log(1 - v)) : null))),
  },
  {
    id: 'sign_fn',
    name: 'Sign Indicator',
    category: 'Ranks & Distributional',
    formula: 'sgn(x_t) ∈ {−1, 0, +1}',
    description: 'Extracts direction only for nonparametric sign tests.',
    params: [],
    pythonTemplate: (c) => `np.sign(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.sign(v) : null))),
  },
  {
    id: 'above_median',
    name: 'Above-Median Regime Dummy',
    category: 'Ranks & Distributional',
    formula: '1{x_t > median(x)}',
    description: 'Binary high/low regime indicator based on sample median.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] > df['${c}'].median()).astype(float)`,
    apply: (vs) => {
      const m = median(validNums(vs));
      return wrap(vs.map((v) => (v !== null ? (v > m ? 1 : 0) : null)));
    },
  },
  {
    id: 'squared_resid',
    name: 'Squared Deviations (x−x̄)²',
    category: 'Ranks & Distributional',
    formula: '(x_t − x̄)²',
    description: 'Instantaneous variance proxy for volatility clustering inspection.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].mean()) ** 2`,
    apply: (vs) => {
      const m = mean(validNums(vs));
      return wrap(vs.map((v) => (v !== null ? (v - m) ** 2 : null)));
    },
  },
  {
    id: 'abs_dev',
    name: 'Absolute Deviations |x−x̄|',
    category: 'Ranks & Distributional',
    formula: '|x_t − x̄|',
    description: 'Robust volatility proxy emphasizing persistent magnitude.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].mean()).abs()`,
    apply: (vs) => {
      const m = mean(validNums(vs));
      return wrap(vs.map((v) => (v !== null ? Math.abs(v - m) : null)));
    },
  },

  // === 6. Rolling & Expanding (10) ===
  {
    id: 'roll_mean',
    name: 'Rolling Mean',
    category: 'Rolling & Expanding',
    formula: 'SMA_w(x_t) = (1/w)Σ x_{t−i}',
    description: 'Simple moving average over trailing window w.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 6, min: 2, max: 60, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).mean()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), mean)),
  },
  {
    id: 'roll_median',
    name: 'Rolling Median',
    category: 'Rolling & Expanding',
    formula: 'Median_w(x_t)',
    description: 'Outlier-robust trailing median filter.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 5, min: 3, max: 51, step: 2 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).median()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), median)),
  },
  {
    id: 'roll_std',
    name: 'Rolling Std. Deviation',
    category: 'Rolling & Expanding',
    formula: 's_w(x_t)',
    description: 'Local trailing volatility measure.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 12, min: 3, max: 60, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).std()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), (a) => std(a))),
  },
  {
    id: 'roll_var',
    name: 'Rolling Variance',
    category: 'Rolling & Expanding',
    formula: 's_w²(x_t)',
    description: 'Time-varying variance proxy across window w.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 12, min: 3, max: 60, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).var()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), (a) => std(a) ** 2)),
  },
  {
    id: 'roll_z',
    name: 'Rolling Z-Score',
    category: 'Rolling & Expanding',
    formula: '(x_t − SMA_w) / s_w',
    description: 'Detects local anomalies relative to trailing window.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 12, min: 4, max: 60, step: 1 }],
    pythonTemplate: (c, p) => `(df['${c}'] - df['${c}'].rolling(${p.w}).mean()) / df['${c}'].rolling(${p.w}).std()`,
    apply: (vs, p) => {
      const m = rollingApply(vs, Number(p.w), mean);
      const s = rollingApply(vs, Number(p.w), (a) => std(a));
      return wrap(vs.map((v, i) => (v !== null && m[i] !== null && s[i] !== null && s[i]! > 0 ? (v - m[i]!) / s[i]! : null)));
    },
  },
  {
    id: 'roll_min',
    name: 'Rolling Minimum',
    category: 'Rolling & Expanding',
    formula: 'min_{i<w} x_{t−i}',
    description: 'Lower trailing envelope.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 12, min: 2, max: 60, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).min()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), (a) => Math.min(...a))),
  },
  {
    id: 'roll_max',
    name: 'Rolling Maximum',
    category: 'Rolling & Expanding',
    formula: 'max_{i<w} x_{t−i}',
    description: 'Upper trailing envelope.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 12, min: 2, max: 60, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).max()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), (a) => Math.max(...a))),
  },
  {
    id: 'roll_skew',
    name: 'Rolling Skewness',
    category: 'Rolling & Expanding',
    formula: 'γ₁,w(x_t)',
    description: 'Tracks tail asymmetry over time.',
    params: [{ key: 'w', label: 'Window w', type: 'integer', default: 20, min: 6, max: 80, step: 2 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.w}).skew()`,
    apply: (vs, p) => wrap(rollingApply(vs, Number(p.w), (a) => {
      const m = mean(a);
      const s = std(a, 0);
      return mean(a.map((x) => ((x - m) / s) ** 3));
    })),
  },
  {
    id: 'exp_mean',
    name: 'Expanding Mean',
    category: 'Rolling & Expanding',
    formula: '(1/t)Σ_{s=1}^t x_s',
    description: 'Recursive historical mean available at time t.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].expanding().mean()`,
    apply: (vs) => wrap(expandingApply(vs, mean)),
  },
  {
    id: 'exp_std',
    name: 'Expanding Std. Deviation',
    category: 'Rolling & Expanding',
    formula: 's_{1:t}(x)',
    description: 'Recursive historical dispersion avoiding look-ahead bias.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].expanding().std()`,
    apply: (vs) => wrap(expandingApply(vs, (a) => std(a))),
  },

  // === 7. Filters & Smoothing (10) ===
  {
    id: 'ema',
    name: 'Exponential Moving Average (EMA)',
    category: 'Filters & Smoothing',
    formula: 'EMA_t = α·x_t + (1−α)·EMA_{t−1}',
    description: 'Exponentially weighted smoother emphasizing recent data.',
    params: [{ key: 'alpha', label: 'Smoothing α', type: 'number', default: 0.25, min: 0.02, max: 0.95, step: 0.05 }],
    pythonTemplate: (c, p) => `df['${c}'].ewm(alpha=${p.alpha}, adjust=False).mean()`,
    apply: (vs, p) => {
      const a = Number(p.alpha);
      let prev: number | null = null;
      return wrap(vs.map((v) => {
        if (v === null) return null;
        prev = prev === null ? v : a * v + (1 - a) * prev;
        return prev;
      }));
    },
  },
  {
    id: 'hp_trend',
    name: 'Hodrick-Prescott Trend',
    category: 'Filters & Smoothing',
    formula: 'min Σ(x_t−g_t)² + λΣ(Δ²g_t)²',
    description: 'Extracts smooth low-frequency trend (λ=1600 Q, 100 A, 14400 M).',
    params: [{ key: 'lam', label: 'Lambda λ', type: 'number', default: 1600, min: 6.25, max: 14400, step: 100 }],
    pythonTemplate: (c, p) => `sm.tsa.filters.hpfilter(df['${c}'].interpolate(), lamb=${p.lam})[1]`,
    apply: (vs, p) => wrap(hpFilter(vs, Number(p.lam)).trend),
  },
  {
    id: 'hp_cycle',
    name: 'Hodrick-Prescott Cycle',
    category: 'Filters & Smoothing',
    formula: 'c_t = x_t − g_t^{HP}',
    description: 'Detrended business-cycle component from HP filter.',
    params: [{ key: 'lam', label: 'Lambda λ', type: 'number', default: 1600, min: 6.25, max: 14400, step: 100 }],
    pythonTemplate: (c, p) => `sm.tsa.filters.hpfilter(df['${c}'].interpolate(), lamb=${p.lam})[0]`,
    apply: (vs, p) => wrap(hpFilter(vs, Number(p.lam)).cycle),
  },
  {
    id: 'hamilton_cycle',
    name: 'Hamilton Regression Cycle',
    category: 'Filters & Smoothing',
    formula: 'x_{t+h} − E[x_{t+h} | x_t, …, x_{t−3}]',
    description: 'Avoids HP spurious dynamics using h-step linear projection residual.',
    params: [{ key: 'h', label: 'Horizon h', type: 'integer', default: 8, min: 1, max: 24, step: 1 }],
    pythonTemplate: (c, p) => `hamilton_filter(df['${c}'], h=${p.h}, p=4)['cycle']`,
    apply: (vs, p) => {
      const h = Math.max(1, Math.floor(Number(p.h)));
      const n = vs.length;
      const out: (number | null)[] = new Array(n).fill(null);
      const vn = validNums(vs);
      const m = mean(vn);
      // Lightweight trailing AR(1) projection residual matching h
      let num = 0;
      let den = 0;
      for (let t = h; t < n; t++) {
        if (vs[t] !== null && vs[t - h] !== null) {
          num += ((vs[t] as number) - m) * ((vs[t - h] as number) - m);
          den += ((vs[t - h] as number) - m) ** 2;
        }
      }
      const phi = den > 0 ? num / den : 0;
      for (let t = h; t < n; t++) {
        if (vs[t] !== null && vs[t - h] !== null) {
          out[t] = (vs[t] as number) - (m + phi * ((vs[t - h] as number) - m));
        }
      }
      return wrap(out);
    },
  },
  {
    id: 'centered_ma',
    name: 'Centered Moving Average',
    category: 'Filters & Smoothing',
    formula: '(1/(2k+1))Σ_{j=−k}^k x_{t+j}',
    description: 'Symmetric zero-phase smoother for seasonality/trend inspection.',
    params: [{ key: 'k', label: 'Half-width k', type: 'integer', default: 2, min: 1, max: 12, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${2 * Number(p.k) + 1}, center=True).mean()`,
    apply: (vs, p) => {
      const k = Math.max(1, Math.floor(Number(p.k)));
      return wrap(vs.map((_, i) => {
        if (i < k || i + k >= vs.length) return null;
        const sl = vs.slice(i - k, i + k + 1).filter((v): v is number => v !== null);
        return sl.length ? mean(sl) : null;
      }));
    },
  },
  {
    id: 'hampel',
    name: 'Hampel Outlier Filter',
    category: 'Filters & Smoothing',
    formula: 'Replace |x_t − med_w| > 3·1.4826·MAD_w',
    description: 'Replaces isolated spikes with local rolling median.',
    params: [{ key: 'w', label: 'Half-width w', type: 'integer', default: 3, min: 1, max: 10, step: 1 }],
    pythonTemplate: (c, p) => `hampel_filter(df['${c}'], window=${p.w}, n_sigmas=3.0)`,
    apply: (vs, p) => {
      const w = Math.max(1, Math.floor(Number(p.w)));
      return wrap(vs.map((v, i) => {
        if (v === null) return null;
        const sl = vs.slice(Math.max(0, i - w), Math.min(vs.length, i + w + 1)).filter((x): x is number => x !== null);
        if (sl.length < 3) return v;
        const med = median(sl);
        const mad = 1.4826 * median(sl.map((x) => Math.abs(x - med)));
        return mad > 0 && Math.abs(v - med) > 3 * mad ? med : v;
      }));
    },
  },
  {
    id: 'linear_detrend',
    name: 'Linear Detrending Residual',
    category: 'Filters & Smoothing',
    formula: 'x_t − (â + b̂·t)',
    description: 'Subtracts global OLS linear time trend.',
    params: [],
    pythonTemplate: (c) => `signal.detrend(df['${c}'].interpolate(), type='linear')`,
    apply: (vs) => {
      const pts = vs.map((v, i) => (v !== null ? { t: i, y: v } : null)).filter((x): x is { t: number; y: number } => x !== null);
      const mt = mean(pts.map((p) => p.t));
      const my = mean(pts.map((p) => p.y));
      const b = pts.reduce((s, p) => s + (p.t - mt) * (p.y - my), 0) / (pts.reduce((s, p) => s + (p.t - mt) ** 2, 0) || 1);
      const a = my - b * mt;
      return wrap(vs.map((v, i) => (v !== null ? v - (a + b * i) : null)));
    },
  },
  {
    id: 'quad_detrend',
    name: 'Quadratic Detrending Residual',
    category: 'Filters & Smoothing',
    formula: 'x_t − (â + b̂·t + ĉ·t²)',
    description: 'Removes smooth accelerating/decelerating deterministic trend.',
    params: [],
    pythonTemplate: (c) => `pd.Series(df['${c}'] - np.polyval(np.polyfit(np.arange(len(df)), df['${c}'].interpolate(), 2), np.arange(len(df))))`,
    apply: (vs) => {
      const n = vs.length;
      const pts = vs.map((v, i) => (v !== null ? { x: (i - n / 2) / (n / 2 || 1), y: v } : null)).filter((z): z is { x: number; y: number } => z !== null);
      if (pts.length < 4) return vs;
      let sx = 0, sx2 = 0, sx3 = 0, sx4 = 0, sy = 0, sxy = 0, sx2y = 0;
      for (const p of pts) {
        const x2 = p.x * p.x;
        sx += p.x; sx2 += x2; sx3 += x2 * p.x; sx4 += x2 * x2;
        sy += p.y; sxy += p.x * p.y; sx2y += x2 * p.y;
      }
      const m = [
        [pts.length, sx, sx2, sy],
        [sx, sx2, sx3, sxy],
        [sx2, sx3, sx4, sx2y],
      ];
      for (let i = 0; i < 3; i++) {
        const piv = m[i][i] || 1e-12;
        for (let j = i; j < 4; j++) m[i][j] /= piv;
        for (let r = 0; r < 3; r++) {
          if (r !== i) {
            const f = m[r][i];
            for (let j = i; j < 4; j++) m[r][j] -= f * m[i][j];
          }
        }
      }
      const [c0, c1, c2] = [m[0][3], m[1][3], m[2][3]];
      return wrap(vs.map((v, i) => {
        if (v === null) return null;
        const x = (i - n / 2) / (n / 2 || 1);
        return v - (c0 + c1 * x + c2 * x * x);
      }));
    },
  },
  {
    id: 'bk_approx',
    name: 'Bandpass Cycle (MA Diff)',
    category: 'Filters & Smoothing',
    formula: 'SMA_short(x_t) − SMA_long(x_t)',
    description: 'Highlights intermediate business-cycle frequencies.',
    params: [
      { key: 's', label: 'Short MA', type: 'integer', default: 3, min: 2, max: 12, step: 1 },
      { key: 'l', label: 'Long MA', type: 'integer', default: 12, min: 4, max: 40, step: 1 },
    ],
    pythonTemplate: (c, p) => `df['${c}'].rolling(${p.s}).mean() - df['${c}'].rolling(${p.l}).mean()`,
    apply: (vs, p) => {
      const sh = rollingApply(vs, Number(p.s), mean);
      const lg = rollingApply(vs, Number(p.l), mean);
      return wrap(vs.map((_, i) => (sh[i] !== null && lg[i] !== null ? sh[i]! - lg[i]! : null)));
    },
  },
  {
    id: 'ewm_vol',
    name: 'EWMA Volatility (RiskMetrics)',
    category: 'Filters & Smoothing',
    formula: '√(λ·σ²_{t−1} + (1−λ)·r²_t)',
    description: 'RiskMetrics exponentially weighted conditional volatility.',
    params: [{ key: 'lam', label: 'Decay λ', type: 'number', default: 0.94, min: 0.7, max: 0.99, step: 0.01 }],
    pythonTemplate: (c, p) => `np.sqrt((df['${c}']**2).ewm(alpha=1-${p.lam}, adjust=False).mean())`,
    apply: (vs, p) => {
      const lam = Number(p.lam);
      const vn = validNums(vs);
      let v2 = vn.length ? mean(vn.map((x) => x * x)) : 1;
      return wrap(vs.map((v) => {
        if (v === null) return null;
        v2 = lam * v2 + (1 - lam) * v * v;
        return Math.sqrt(v2);
      }));
    },
  },

  // === 8. Partial-Sum & Asymmetric (10) ===
  {
    id: 'pos_partsum',
    name: 'NARDL Positive Partial Sum (x⁺)',
    category: 'Partial-Sum & Asymmetric',
    formula: 'x_t⁺ = Σ_{j=1}^t max(Δx_j, 0)',
    description: 'Cumulative positive changes for Shin-Yu-Greenwood NARDL.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff().clip(lower=0).fillna(0).cumsum()`,
    apply: (vs) => {
      let acc = 0;
      return wrap(vs.map((v, i) => {
        if (i === 0 || v === null || vs[i - 1] === null) return 0;
        const d = v - (vs[i - 1] as number);
        acc += Math.max(d, 0);
        return acc;
      }));
    },
  },
  {
    id: 'neg_partsum',
    name: 'NARDL Negative Partial Sum (x⁻)',
    category: 'Partial-Sum & Asymmetric',
    formula: 'x_t⁻ = Σ_{j=1}^t min(Δx_j, 0)',
    description: 'Cumulative negative changes for Shin-Yu-Greenwood NARDL.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff().clip(upper=0).fillna(0).cumsum()`,
    apply: (vs) => {
      let acc = 0;
      return wrap(vs.map((v, i) => {
        if (i === 0 || v === null || vs[i - 1] === null) return 0;
        const d = v - (vs[i - 1] as number);
        acc += Math.min(d, 0);
        return acc;
      }));
    },
  },
  {
    id: 'mtnardl_low',
    name: 'MTNARDL Lower Partial Sum',
    category: 'Partial-Sum & Asymmetric',
    formula: 'Σ Δx_j · 1{Δx_j ≤ q_τ}',
    description: 'Multiple-threshold NARDL lower regime accumulation.',
    params: [{ key: 'q', label: 'Lower Quantile', type: 'number', default: 0.33, min: 0.1, max: 0.45, step: 0.05 }],
    pythonTemplate: (c, p) => `d=df['${c}'].diff(); d.where(d<=d.quantile(${p.q}), 0).cumsum()`,
    apply: (vs, p) => {
      const diffs = vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? v - (vs[i - 1] as number) : null));
      const thr = quantile(validNums(diffs), Number(p.q));
      let acc = 0;
      return wrap(diffs.map((d) => (d === null ? 0 : (acc += d <= thr ? d : 0))));
    },
  },
  {
    id: 'mtnardl_mid',
    name: 'MTNARDL Middle Partial Sum',
    category: 'Partial-Sum & Asymmetric',
    formula: 'Σ Δx_j · 1{q_low < Δx_j ≤ q_high}',
    description: 'Multiple-threshold NARDL middle band accumulation.',
    params: [],
    pythonTemplate: (c) => `d=df['${c}'].diff(); d.where((d>d.quantile(0.33))&(d<=d.quantile(0.67)), 0).cumsum()`,
    apply: (vs) => {
      const diffs = vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? v - (vs[i - 1] as number) : null));
      const lo = quantile(validNums(diffs), 0.33);
      const hi = quantile(validNums(diffs), 0.67);
      let acc = 0;
      return wrap(diffs.map((d) => (d === null ? 0 : (acc += d > lo && d <= hi ? d : 0))));
    },
  },
  {
    id: 'mtnardl_high',
    name: 'MTNARDL Upper Partial Sum',
    category: 'Partial-Sum & Asymmetric',
    formula: 'Σ Δx_j · 1{Δx_j > q_τ}',
    description: 'Multiple-threshold NARDL upper regime accumulation.',
    params: [{ key: 'q', label: 'Upper Quantile', type: 'number', default: 0.67, min: 0.55, max: 0.9, step: 0.05 }],
    pythonTemplate: (c, p) => `d=df['${c}'].diff(); d.where(d>d.quantile(${p.q}), 0).cumsum()`,
    apply: (vs, p) => {
      const diffs = vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? v - (vs[i - 1] as number) : null));
      const thr = quantile(validNums(diffs), Number(p.q));
      let acc = 0;
      return wrap(diffs.map((d) => (d === null ? 0 : (acc += d > thr ? d : 0))));
    },
  },
  {
    id: 'pos_diff',
    name: 'Positive Change (Δx⁺)',
    category: 'Partial-Sum & Asymmetric',
    formula: 'max(Δx_t, 0)',
    description: 'Short-run positive shock component.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff().clip(lower=0)`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? Math.max(v - (vs[i - 1] as number), 0) : null))),
  },
  {
    id: 'neg_diff',
    name: 'Negative Change (Δx⁻)',
    category: 'Partial-Sum & Asymmetric',
    formula: 'min(Δx_t, 0)',
    description: 'Short-run negative shock component.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].diff().clip(upper=0)`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? Math.min(v - (vs[i - 1] as number), 0) : null))),
  },
  {
    id: 'pos_level',
    name: 'Positive Part max(x,0)',
    category: 'Partial-Sum & Asymmetric',
    formula: 'max(x_t, 0)',
    description: 'Rectified positive component (ReLU).',
    params: [],
    pythonTemplate: (c) => `df['${c}'].clip(lower=0)`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.max(v, 0) : null))),
  },
  {
    id: 'neg_level',
    name: 'Negative Part min(x,0)',
    category: 'Partial-Sum & Asymmetric',
    formula: 'min(x_t, 0)',
    description: 'Negative shock component only.',
    params: [],
    pythonTemplate: (c) => `df['${c}'].clip(upper=0)`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.min(v, 0) : null))),
  },
  {
    id: 'cusum_centered',
    name: 'Centered CUSUM Path',
    category: 'Partial-Sum & Asymmetric',
    formula: 'Σ_{s=1}^t (x_s − x̄)',
    description: 'Cumulative deviation path for structural shift inspection.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].mean()).cumsum()`,
    apply: (vs) => {
      const m = mean(validNums(vs));
      let acc = 0;
      return wrap(vs.map((v) => (v !== null ? (acc += v - m) : null)));
    },
  },

  // === 9. Spectral, Fourier & Wavelet (10) ===
  {
    id: 'fourier_sin',
    name: 'Fourier Sine Term',
    category: 'Spectral, Fourier & Wavelet',
    formula: 'sin(2πkt / T)',
    description: 'Smooth low-frequency break harmonic for Fourier ADF/ARDL.',
    params: [{ key: 'k', label: 'Frequency k', type: 'number', default: 1, min: 0.5, max: 5, step: 0.5 }],
    pythonTemplate: (c, p) => `np.sin(2 * np.pi * ${p.k} * np.arange(1, len(df)+1) / len(df))  # for ${c}`,
    apply: (vs, p) => {
      const n = vs.length;
      const k = Number(p.k);
      return wrap(vs.map((_, i) => Math.sin((2 * Math.PI * k * (i + 1)) / n)));
    },
  },
  {
    id: 'fourier_cos',
    name: 'Fourier Cosine Term',
    category: 'Spectral, Fourier & Wavelet',
    formula: 'cos(2πkt / T)',
    description: 'Paired smooth harmonic term for Fourier unit-root/ARDL tests.',
    params: [{ key: 'k', label: 'Frequency k', type: 'number', default: 1, min: 0.5, max: 5, step: 0.5 }],
    pythonTemplate: (c, p) => `np.cos(2 * np.pi * ${p.k} * np.arange(1, len(df)+1) / len(df))  # for ${c}`,
    apply: (vs, p) => {
      const n = vs.length;
      const k = Number(p.k);
      return wrap(vs.map((_, i) => Math.cos((2 * Math.PI * k * (i + 1)) / n)));
    },
  },
  {
    id: 'haar_approx',
    name: 'Haar Wavelet Approximation (A1)',
    category: 'Spectral, Fourier & Wavelet',
    formula: '(x_t + x_{t−1}) / √2',
    description: 'Level-1 Haar scaling low-pass component.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] + df['${c}'].shift(1)) / np.sqrt(2)`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? (v + (vs[i - 1] as number)) / Math.SQRT2 : null))),
  },
  {
    id: 'haar_detail',
    name: 'Haar Wavelet Detail (D1)',
    category: 'Spectral, Fourier & Wavelet',
    formula: '(x_t − x_{t−1}) / √2',
    description: 'Level-1 Haar high-frequency detail component.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] - df['${c}'].shift(1)) / np.sqrt(2)`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? (v - (vs[i - 1] as number)) / Math.SQRT2 : null))),
  },
  {
    id: 'haar_d2',
    name: 'Haar Wavelet Detail (D2)',
    category: 'Spectral, Fourier & Wavelet',
    formula: '(x_t+x_{t−1}−x_{t−2}−x_{t−3}) / 2',
    description: 'Level-2 medium-short frequency detail component.',
    params: [],
    pythonTemplate: (c) => `(df['${c}'] + df['${c}'].shift(1) - df['${c}'].shift(2) - df['${c}'].shift(3)) / 2`,
    apply: (vs) => wrap(vs.map((v, i) => (i >= 3 && v !== null && vs[i - 1] !== null && vs[i - 2] !== null && vs[i - 3] !== null ? (v + (vs[i - 1] as number) - (vs[i - 2] as number) - (vs[i - 3] as number)) / 2 : null))),
  },
  {
    id: 'wave_energy',
    name: 'Instantaneous Wavelet Energy',
    category: 'Spectral, Fourier & Wavelet',
    formula: 'D1_t²',
    description: 'Local high-frequency energy spike indicator.',
    params: [],
    pythonTemplate: (c) => `((df['${c}'] - df['${c}'].shift(1)) / np.sqrt(2)) ** 2`,
    apply: (vs) => wrap(vs.map((v, i) => (i > 0 && v !== null && vs[i - 1] !== null ? ((v - (vs[i - 1] as number)) ** 2) / 2 : null))),
  },
  {
    id: 'seasonal_sin',
    name: 'Seasonal Sine Harmonic',
    category: 'Spectral, Fourier & Wavelet',
    formula: 'sin(2πt / s)',
    description: 'Periodic seasonal regressor (s=4 quarterly, s=12 monthly).',
    params: [{ key: 's', label: 'Period s', type: 'integer', default: 12, min: 2, max: 365, step: 1 }],
    pythonTemplate: (c, p) => `np.sin(2 * np.pi * np.arange(len(df)) / ${p.s})  # for ${c}`,
    apply: (vs, p) => wrap(vs.map((_, i) => Math.sin((2 * Math.PI * i) / Number(p.s)))),
  },
  {
    id: 'seasonal_cos',
    name: 'Seasonal Cosine Harmonic',
    category: 'Spectral, Fourier & Wavelet',
    formula: 'cos(2πt / s)',
    description: 'Orthogonal periodic seasonal regressor.',
    params: [{ key: 's', label: 'Period s', type: 'integer', default: 12, min: 2, max: 365, step: 1 }],
    pythonTemplate: (c, p) => `np.cos(2 * np.pi * np.arange(len(df)) / ${p.s})  # for ${c}`,
    apply: (vs, p) => wrap(vs.map((_, i) => Math.cos((2 * Math.PI * i) / Number(p.s)))),
  },
  {
    id: 'dft_mag',
    name: 'DFT Amplitude Spectrum Index',
    category: 'Spectral, Fourier & Wavelet',
    formula: '|DFT(x − x̄)_t| / N',
    description: 'Frequency-domain amplitude indexed across harmonics.',
    params: [],
    pythonTemplate: (c) => `np.abs(np.fft.fft(df['${c}'].interpolate() - df['${c}'].mean())) / len(df)`,
    apply: (vs) => {
      const vn = vs.map((v) => v ?? 0);
      const m = mean(validNums(vs));
      const centered = vn.map((x) => x - m);
      const n = centered.length;
      const out = new Array(n).fill(0);
      for (let k = 0; k < n; k++) {
        let re = 0, im = 0;
        for (let t = 0; t < n; t++) {
          const ang = (2 * Math.PI * k * t) / n;
          re += centered[t] * Math.cos(ang);
          im -= centered[t] * Math.sin(ang);
        }
        out[k] = Math.hypot(re, im) / n;
      }
      return wrap(out);
    },
  },
  {
    id: 'sin_val',
    name: 'Trigonometric Sine sin(x)',
    category: 'Spectral, Fourier & Wavelet',
    formula: 'sin(x_t)',
    description: 'Element-wise sinusoidal nonlinear basis.',
    params: [],
    pythonTemplate: (c) => `np.sin(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.sin(v) : null))),
  },

  // === 10. Lags, Leads & Basis (9) -> total = 99 exact! ===
  {
    id: 'lag_k',
    name: 'Lag Operator L^k',
    category: 'Lags, Leads & Basis',
    formula: 'x_{t−k}',
    description: 'Shifts series backward by k periods.',
    params: [{ key: 'k', label: 'Lag k', type: 'integer', default: 1, min: 1, max: 24, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].shift(${p.k})`,
    apply: (vs, p) => {
      const k = Math.max(1, Math.floor(Number(p.k)));
      return wrap(vs.map((_, i) => (i >= k ? vs[i - k] : null)));
    },
  },
  {
    id: 'lead_k',
    name: 'Lead Operator F^k',
    category: 'Lags, Leads & Basis',
    formula: 'x_{t+k}',
    description: 'Shifts series forward by k periods (useful for DOLS/FMOLS leads).',
    params: [{ key: 'k', label: 'Lead k', type: 'integer', default: 1, min: 1, max: 24, step: 1 }],
    pythonTemplate: (c, p) => `df['${c}'].shift(-${p.k})`,
    apply: (vs, p) => {
      const k = Math.max(1, Math.floor(Number(p.k)));
      return wrap(vs.map((_, i) => (i + k < vs.length ? vs[i + k] : null)));
    },
  },
  {
    id: 'poly2',
    name: 'Quadratic Basis (x²)',
    category: 'Lags, Leads & Basis',
    formula: 'x_t²',
    description: 'EKC / U-shape nonlinear regression term.',
    params: [],
    pythonTemplate: (c) => `df['${c}'] ** 2`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? v * v : null))),
  },
  {
    id: 'poly3',
    name: 'Cubic Basis (x³)',
    category: 'Lags, Leads & Basis',
    formula: 'x_t³',
    description: 'N-shape nonlinear polynomial term.',
    params: [],
    pythonTemplate: (c) => `df['${c}'] ** 3`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? v ** 3 : null))),
  },
  {
    id: 'exp_val',
    name: 'Exponential exp(x)',
    category: 'Lags, Leads & Basis',
    formula: 'e^{x_t}',
    description: 'Back-transforms natural-log series into levels.',
    params: [],
    pythonTemplate: (c) => `np.exp(df['${c}'].clip(upper=50))`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.exp(Math.min(50, Math.max(-50, v))) : null))),
  },
  {
    id: 'cos_val',
    name: 'Trigonometric Cosine cos(x)',
    category: 'Lags, Leads & Basis',
    formula: 'cos(x_t)',
    description: 'Element-wise cosine nonlinear transformation.',
    params: [],
    pythonTemplate: (c) => `np.cos(df['${c}'])`,
    apply: (vs) => wrap(vs.map((v) => (v !== null ? Math.cos(v) : null))),
  },
  {
    id: 'time_trend',
    name: 'Linear Time Index (t)',
    category: 'Lags, Leads & Basis',
    formula: 't = 1, 2, …, T',
    description: 'Deterministic linear time trend regressor.',
    params: [],
    pythonTemplate: () => `np.arange(1, len(df) + 1)`,
    apply: (vs) => vs.map((_, i) => i + 1),
  },
  {
    id: 'step_dummy',
    name: 'Step Break Dummy (t ≥ t₀)',
    category: 'Lags, Leads & Basis',
    formula: '1{t ≥ t₀}',
    description: 'Level-shift intervention dummy for Box-Tiao / Chow tests.',
    params: [{ key: 't0', label: 'Break index t₀', type: 'integer', default: 50, min: 1, max: 500, step: 1 }],
    pythonTemplate: (_, p) => `(np.arange(len(df)) >= ${p.t0}).astype(int)`,
    apply: (vs, p) => vs.map((_, i) => (i >= Number(p.t0) ? 1 : 0)),
  },
  {
    id: 'pulse_dummy',
    name: 'Pulse Dummy (t = t₀)',
    category: 'Lags, Leads & Basis',
    formula: '1{t = t₀}',
    description: 'Additive outlier shock dummy at exact index t₀.',
    params: [{ key: 't0', label: 'Shock index t₀', type: 'integer', default: 50, min: 1, max: 500, step: 1 }],
    pythonTemplate: (_, p) => `(np.arange(len(df)) == ${p.t0}).astype(int)`,
    apply: (vs, p) => vs.map((_, i) => (i === Number(p.t0) ? 1 : 0)),
  },
];

export const TRANSFORMS_99: TransformFormula[] = rawTransforms.map((t, idx) => ({
  ...t,
  index: idx + 1,
}));
