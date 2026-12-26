import React, { useMemo, useState } from 'react';
import { ArrowRight, Code2, Copy, Download, Play } from 'lucide-react';
import { ChartSpec, DataRow, Dataset, ResultTable as ResultTableType } from '../types';
import { ChartCard } from './Charts';
import { ResultTable } from './ResultTable';
import {
  computeACF,
  fitOLS,
  fmtNum,
  kurtosis,
  mean,
  quantile,
  skewness,
  std,
} from '../math/core';
import { downloadTextFile } from '../utils/exporters';

interface SimulationViewProps {
  onSendDataset: (ds: Dataset) => void;
  onNotify: (msg: string) => void;
}

type SimProcess =
  | 'arma'
  | 'random_walk'
  | 'arfima'
  | 'garch'
  | 'ecm'
  | 'nardl'
  | 'break'
  | 'mc_adf';

type InnovationDist = 'normal' | 'student_t' | 'skewed';

function makeRng(seed: number): () => number {
  let s = (Math.floor(seed) || 42) >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function drawNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function drawInnovation(rng: () => number, dist: InnovationDist, sigma: number): number {
  if (dist === 'student_t') {
    // Student-t with df=5 scaled to unit variance
    let chi = 0;
    for (let i = 0; i < 5; i++) {
      const z = drawNormal(rng);
      chi += z * z;
    }
    const t5 = drawNormal(rng) / Math.sqrt(Math.max(1e-6, chi / 5));
    return t5 * Math.sqrt(3 / 5) * sigma;
  }
  if (dist === 'skewed') {
    // Mildly left-skewed standardized innovation
    const z = drawNormal(rng);
    const s = z < 0 ? z * 1.25 : z * 0.8;
    return (s + 0.18) * sigma;
  }
  return drawNormal(rng) * sigma;
}

function arfimaWeights(d: number, maxK = 40): number[] {
  const w: number[] = [1];
  for (let k = 1; k <= maxK; k++) {
    w.push(w[k - 1] * ((k - 1 + d) / k));
  }
  return w;
}

function estimateGphD(y: number[]): number {
  const n = y.length;
  const m = Math.max(6, Math.min(Math.floor(n ** 0.55), Math.floor(n / 2) - 1));
  const yc = y.map((v) => v - mean(y));
  const xs: number[] = [];
  const ys: number[] = [];
  for (let j = 1; j <= m; j++) {
    const lam = (2 * Math.PI * j) / n;
    let re = 0, im = 0;
    for (let t = 0; t < n; t++) {
      re += yc[t] * Math.cos(lam * t);
      im -= yc[t] * Math.sin(lam * t);
    }
    const I = Math.max(1e-12, (re * re + im * im) / (2 * Math.PI * n));
    xs.push(-Math.log(Math.max(1e-12, 4 * Math.sin(lam / 2) ** 2)));
    ys.push(Math.log(I));
  }
  const ols = fitOLS(ys, xs.map((v) => [1, v]));
  return Math.max(-0.49, Math.min(0.49, ols.beta[1] ?? 0));
}

function quickAdfT(y: number[]): number {
  const dy = y.slice(1).map((v, i) => v - y[i]);
  const X = dy.map((_, i) => [1, y[i]]);
  const ols = fitOLS(dy, X);
  return ols.tStats[1] ?? 0;
}

const PROCESSES: { id: SimProcess; label: string; desc: string }[] = [
  { id: 'arma', label: 'ARMA(p,q)', desc: 'Stationary autoregressive moving-average process with ACF/PACF diagnostics.' },
  { id: 'random_walk', label: 'Random Walk / Unit Root', desc: 'Integrated I(1) paths with optional drift illustrating non-stationarity.' },
  { id: 'arfima', label: 'ARFIMA(0,d,0) Long Memory', desc: 'Fractionally integrated series comparing true d against GPH d̂.' },
  { id: 'garch', label: 'GARCH(1,1) Volatility', desc: 'Volatility clustering with conditional σ_t path and fat-tailed returns.' },
  { id: 'ecm', label: 'Cointegrated System (ECM)', desc: 'Two I(1) series linked by long-run slope β and adjustment speed α.' },
  { id: 'nardl', label: 'NARDL Asymmetric Pass-Through', desc: 'Separate positive (β⁺) and negative (β⁻) shock multipliers.' },
  { id: 'break', label: 'Structural Break / Step Shift', desc: 'Regime shift at τ with automatic Chow stability F-test.' },
  { id: 'mc_adf', label: 'Monte Carlo ADF Study', desc: 'Simulates R replications of AR(1) to measure empirical size & power.' },
];

export const SimulationView: React.FC<SimulationViewProps> = ({ onSendDataset, onNotify }) => {
  const [process, setProcess] = useState<SimProcess>('arma');
  const [T, setT] = useState(200);
  const [reps, setReps] = useState(200);
  const [seed, setSeed] = useState(2026);
  const [dist, setDist] = useState<InnovationDist>('normal');
  const [sigma, setSigma] = useState(1.0);
  const [phi1, setPhi1] = useState(0.65);
  const [theta1, setTheta1] = useState(0.25);
  const [drift, setDrift] = useState(0.05);
  const [fracD, setFracD] = useState(0.32);
  const [garchAlpha, setGarchAlpha] = useState(0.12);
  const [garchBeta, setGarchBeta] = useState(0.82);
  const [betaPos, setBetaPos] = useState(0.9);
  const [betaNeg, setBetaNeg] = useState(-0.35);
  const [ecmAlpha, setEcmAlpha] = useState(-0.25);
  const [breakSize, setBreakSize] = useState(3.0);
  const [mcRho, setMcRho] = useState(1.0);
  const [showPython, setShowPython] = useState(false);

  const sim = useMemo(() => {
    const rng = makeRng(seed);
    const n = Math.max(40, Math.min(600, T));
    const labels = Array.from({ length: n }, (_, i) => `t${i + 1}`);

    const makePaths = (fn: (r: () => number) => number[], count = 3) =>
      Array.from({ length: count }, () => fn(rng));

    let primary: number[] = [];
    let secondary: number[] = [];
    let tertiary: number[] = [];
    let extraLabel = 'x_sim';
    let headlineMetrics: { label: string; value: string; tone?: 'neutral' | 'pass' | 'warn' | 'fail' }[] = [];
    let charts: ChartSpec[] = [];
    let tables: ResultTableType[] = [];
    let pythonCode = '';

    if (process === 'arma') {
      const paths = makePaths((r) => {
        const y = new Array(n).fill(0);
        const e = Array.from({ length: n }, () => drawInnovation(r, dist, sigma));
        for (let t = 1; t < n; t++) y[t] = phi1 * y[t - 1] + e[t] + theta1 * e[t - 1];
        return y;
      }, 3);
      primary = paths[0];
      secondary = paths[1];
      tertiary = paths[2];
      const acf = computeACF(primary, 12);
      headlineMetrics = [
        { label: 'Sample Mean', value: fmtNum(mean(primary), 3) },
        { label: 'Sample Std Dev', value: fmtNum(std(primary), 3) },
        { label: 'Kurtosis', value: fmtNum(kurtosis(primary), 2) },
        { label: 'Lag-1 ACF', value: fmtNum(acf[0]?.acf ?? 0, 3) },
      ];
      charts = [
        {
          id: 'sim_arma_paths',
          title: `Simulated ARMA(1,1) Paths (φ=${phi1}, θ=${theta1}, T=${n})`,
          kind: 'line',
          xKey: 't',
          series: [
            { key: 'p1', label: 'Path 1 (Primary)', color: '#1e3a8a' },
            { key: 'p2', label: 'Path 2', color: '#0f766e', dashed: true },
            { key: 'p3', label: 'Path 3', color: '#b45309', dashed: true },
          ],
          data: labels.map((t, i) => ({
            t,
            p1: Number(paths[0][i].toFixed(4)),
            p2: Number(paths[1][i].toFixed(4)),
            p3: Number(paths[2][i].toFixed(4)),
          })),
        },
        {
          id: 'sim_arma_acf',
          title: 'Primary Path Sample ACF (±95% Band)',
          kind: 'bar_acf',
          xKey: 'lag',
          ciBound: 1.96 / Math.sqrt(n),
          series: [{ key: 'acf', label: 'ACF', color: '#1e3a8a', type: 'bar' }],
          data: acf.map((a) => ({ lag: a.lag, acf: Number(a.acf.toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nfrom statsmodels.tsa.arima_process import ArmaProcess\nnp.random.seed(${seed})\nproc = ArmaProcess(ar=[1, ${(-phi1).toFixed(3)}], ma=[1, ${theta1.toFixed(3)}])\ny = proc.generate_sample(nsample=${n}, scale=${sigma.toFixed(2)})`;
    } else if (process === 'random_walk') {
      const paths = makePaths((r) => {
        const y = new Array(n).fill(0);
        for (let t = 1; t < n; t++) y[t] = y[t - 1] + drift + drawInnovation(r, dist, sigma);
        return y;
      }, 3);
      primary = paths[0];
      secondary = paths[1];
      tertiary = paths[2];
      const adfT = quickAdfT(primary);
      headlineMetrics = [
        { label: 'Terminal Value', value: fmtNum(primary[n - 1], 2) },
        { label: 'Max − Min Range', value: fmtNum(Math.max(...primary) - Math.min(...primary), 2) },
        { label: 'Drift / Period', value: fmtNum(drift, 3) },
        { label: 'ADF t-stat (Path 1)', value: fmtNum(adfT, 3), tone: adfT < -2.88 ? 'pass' : 'warn' },
      ];
      charts = [
        {
          id: 'sim_rw_paths',
          title: `Simulated Random Walks With Drift=${drift} (T=${n})`,
          kind: 'line',
          xKey: 't',
          series: [
            { key: 'p1', label: 'Path 1 (Primary)', color: '#1e3a8a' },
            { key: 'p2', label: 'Path 2', color: '#0f766e' },
            { key: 'p3', label: 'Path 3', color: '#b45309' },
          ],
          data: labels.map((t, i) => ({
            t,
            p1: Number(paths[0][i].toFixed(4)),
            p2: Number(paths[1][i].toFixed(4)),
            p3: Number(paths[2][i].toFixed(4)),
          })),
        },
        {
          id: 'sim_rw_acf',
          title: 'Slowly Decaying ACF (Signature of I(1))',
          kind: 'bar_acf',
          xKey: 'lag',
          ciBound: 1.96 / Math.sqrt(n),
          series: [{ key: 'acf', label: 'ACF', color: '#b91c1c', type: 'bar' }],
          data: computeACF(primary, 12).map((a) => ({ lag: a.lag, acf: Number(a.acf.toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nnp.random.seed(${seed})\neps = np.random.normal(${drift}, ${sigma}, ${n})\ny = np.cumsum(eps)`;
    } else if (process === 'arfima') {
      const w = arfimaWeights(fracD, 45);
      const burn = 50;
      const e = Array.from({ length: n + burn }, () => drawInnovation(rng, dist, sigma));
      primary = Array.from({ length: n }, (_, t) => {
        let sum = 0;
        for (let k = 0; k < w.length; k++) sum += w[k] * e[t + burn - k];
        return sum;
      });
      const dHat = estimateGphD(primary);
      const acf = computeACF(primary, 16);
      headlineMetrics = [
        { label: 'True d', value: fmtNum(fracD, 3) },
        { label: 'Estimated GPH d̂', value: fmtNum(dHat, 3), tone: Math.abs(dHat - fracD) < 0.2 ? 'pass' : 'warn' },
        { label: 'Bias (d̂ − d)', value: fmtNum(dHat - fracD, 3) },
        { label: 'Lag-10 ACF', value: fmtNum(acf[9]?.acf ?? 0, 3) },
      ];
      charts = [
        {
          id: 'sim_arfima_y',
          title: `Simulated ARFIMA(0, d=${fracD.toFixed(2)}, 0) Long-Memory Series`,
          kind: 'line',
          xKey: 't',
          series: [{ key: 'y', label: `y_t (d=${fracD.toFixed(2)})`, color: '#1e3a8a' }],
          data: labels.map((t, i) => ({ t, y: Number(primary[i].toFixed(4)) })),
        },
        {
          id: 'sim_arfima_acf',
          title: 'Hyperbolic ACF Decay (Long Memory)',
          kind: 'bar_acf',
          xKey: 'lag',
          ciBound: 1.96 / Math.sqrt(n),
          series: [{ key: 'acf', label: 'ACF', color: '#0f766e', type: 'bar' }],
          data: acf.map((a) => ({ lag: a.lag, acf: Number(a.acf.toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nnp.random.seed(${seed})\nd = ${fracD}\nw = [1.0]\nfor k in range(1, 50): w.append(w[-1] * (k - 1 + d) / k)\ne = np.random.normal(0, ${sigma}, ${n} + 50)\ny = np.convolve(e, w, mode='valid')[:${n}]`;
    } else if (process === 'garch') {
      const omega = Math.max(0.02, (1 - Math.min(0.98, garchAlpha + garchBeta)) * sigma * sigma);
      const h = new Array(n).fill(sigma * sigma);
      const r = new Array(n).fill(0);
      for (let t = 1; t < n; t++) {
        h[t] = omega + garchAlpha * r[t - 1] * r[t - 1] + garchBeta * h[t - 1];
        r[t] = Math.sqrt(Math.max(1e-8, h[t])) * drawInnovation(rng, dist, 1);
      }
      primary = r;
      secondary = h.map(Math.sqrt);
      extraLabel = 'cond_sigma';
      headlineMetrics = [
        { label: 'Persistence (α+β)', value: fmtNum(garchAlpha + garchBeta, 3), tone: garchAlpha + garchBeta < 1 ? 'pass' : 'fail' },
        { label: 'Return Kurtosis', value: fmtNum(kurtosis(r), 2), tone: kurtosis(r) > 3.5 ? 'pass' : 'neutral' },
        { label: 'Max Conditional σ', value: fmtNum(Math.max(...secondary), 3) },
        { label: 'Skewness', value: fmtNum(skewness(r), 3) },
      ];
      charts = [
        {
          id: 'sim_garch_r',
          title: 'Simulated GARCH(1,1) Returns (Volatility Clustering)',
          kind: 'line',
          xKey: 't',
          refLineY: 0,
          series: [{ key: 'r', label: 'Return r_t', color: '#1e3a8a' }],
          data: labels.map((t, i) => ({ t, r: Number(r[i].toFixed(4)) })),
        },
        {
          id: 'sim_garch_sig',
          title: 'True Conditional Volatility σ_t',
          kind: 'line',
          xKey: 't',
          series: [{ key: 's', label: 'σ_t', color: '#b45309' }],
          data: labels.map((t, i) => ({ t, s: Number(secondary[i].toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nnp.random.seed(${seed})\nomega, alpha, beta = ${omega.toFixed(4)}, ${garchAlpha}, ${garchBeta}\nh = np.full(${n}, ${sigma ** 2})\nr = np.zeros(${n})\nfor t in range(1, ${n}):\n    h[t] = omega + alpha * r[t-1]**2 + beta * h[t-1]\n    r[t] = np.sqrt(h[t]) * np.random.normal()`;
    } else if (process === 'ecm') {
      const x = new Array(n).fill(0);
      const y = new Array(n).fill(0);
      const ect = new Array(n).fill(0);
      for (let t = 1; t < n; t++) {
        x[t] = x[t - 1] + drawInnovation(rng, dist, sigma);
        ect[t - 1] = y[t - 1] - 1.2 * x[t - 1];
        y[t] = y[t - 1] + ecmAlpha * ect[t - 1] + 0.4 * (x[t] - x[t - 1]) + drawInnovation(rng, dist, sigma * 0.6);
      }
      primary = y;
      secondary = x;
      tertiary = y.map((v, i) => v - 1.2 * x[i]);
      extraLabel = 'x_coint';
      const eq = fitOLS(y, x.map((v) => [1, v]));
      headlineMetrics = [
        { label: 'True LR β', value: '1.200' },
        { label: 'OLS Estimated β̂', value: fmtNum(eq.beta[1], 3) },
        { label: 'True Speed α', value: fmtNum(ecmAlpha, 3) },
        { label: 'Long-Run R²', value: fmtNum(eq.r2, 3), tone: 'pass' },
      ];
      charts = [
        {
          id: 'sim_ecm_xy',
          title: 'Two Cointegrated I(1) Series (y_t & x_t)',
          kind: 'line',
          xKey: 't',
          series: [
            { key: 'y', label: 'y_t', color: '#1e3a8a' },
            { key: 'x', label: 'x_t', color: '#0f766e', dashed: true },
          ],
          data: labels.map((t, i) => ({ t, y: Number(y[i].toFixed(4)), x: Number(x[i].toFixed(4)) })),
        },
        {
          id: 'sim_ecm_ect',
          title: 'Mean-Reverting Equilibrium Error (y_t − 1.2 x_t)',
          kind: 'line',
          xKey: 't',
          refLineY: 0,
          series: [{ key: 'ect', label: 'ECT_t', color: '#b45309' }],
          data: labels.map((t, i) => ({ t, ect: Number(tertiary[i].toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nnp.random.seed(${seed})\nx = np.zeros(${n}); y = np.zeros(${n})\nfor t in range(1, ${n}):\n    x[t] = x[t-1] + np.random.normal(0, ${sigma})\n    y[t] = y[t-1] + (${ecmAlpha})*(y[t-1]-1.2*x[t-1]) + 0.4*(x[t]-x[t-1]) + np.random.normal(0, ${(sigma * 0.6).toFixed(2)})`;
    } else if (process === 'nardl') {
      const x = new Array(n).fill(0);
      const xPos = new Array(n).fill(0);
      const xNeg = new Array(n).fill(0);
      const y = new Array(n).fill(0);
      for (let t = 1; t < n; t++) {
        const dx = drawInnovation(rng, dist, sigma);
        x[t] = x[t - 1] + dx;
        xPos[t] = xPos[t - 1] + Math.max(0, dx);
        xNeg[t] = xNeg[t - 1] + Math.min(0, dx);
        y[t] = 0.65 * y[t - 1] + 0.35 * (betaPos * xPos[t] + betaNeg * xNeg[t]) + drawInnovation(rng, dist, sigma * 0.4);
      }
      primary = y;
      secondary = x;
      extraLabel = 'x_asym';
      headlineMetrics = [
        { label: 'True LR β⁺', value: fmtNum(betaPos, 3) },
        { label: 'True LR β⁻', value: fmtNum(betaNeg, 3) },
        { label: 'Asymmetry Gap |β⁺−β⁻|', value: fmtNum(Math.abs(betaPos - betaNeg), 3) },
        { label: 'Final y_T', value: fmtNum(y[n - 1], 2) },
      ];
      charts = [
        {
          id: 'sim_nardl_y',
          title: `NARDL Simulated Response (β⁺=${betaPos}, β⁻=${betaNeg})`,
          kind: 'line',
          xKey: 't',
          series: [
            { key: 'y', label: 'y_t', color: '#1e3a8a' },
            { key: 'x', label: 'x_t', color: '#64748b', dashed: true },
          ],
          data: labels.map((t, i) => ({ t, y: Number(y[i].toFixed(4)), x: Number(x[i].toFixed(4)) })),
        },
        {
          id: 'sim_nardl_ps',
          title: 'Cumulative Positive (x⁺) vs Negative (x⁻) Shocks',
          kind: 'line',
          xKey: 't',
          series: [
            { key: 'xp', label: 'x⁺ (Positive)', color: '#0f766e' },
            { key: 'xn', label: 'x⁻ (Negative)', color: '#b91c1c' },
          ],
          data: labels.map((t, i) => ({ t, xp: Number(xPos[i].toFixed(4)), xn: Number(xNeg[i].toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nnp.random.seed(${seed})\ndx = np.random.normal(0, ${sigma}, ${n})\nx_pos = np.cumsum(np.maximum(dx, 0))\nx_neg = np.cumsum(np.minimum(dx, 0))`;
    } else if (process === 'break') {
      const tb = Math.floor(n * 0.55);
      primary = Array.from({ length: n }, (_, t) => (t >= tb ? breakSize : 0) + drawInnovation(rng, dist, sigma));
      const rFull = fitOLS(primary, primary.map(() => [1]));
      const r1 = fitOLS(primary.slice(0, tb), primary.slice(0, tb).map(() => [1]));
      const r2 = fitOLS(primary.slice(tb), primary.slice(tb).map(() => [1]));
      const chowF = ((rFull.rss - r1.rss - r2.rss) / 1) / ((r1.rss + r2.rss) / Math.max(1, n - 2));
      headlineMetrics = [
        { label: 'Break Location τ', value: `t = ${tb + 1}` },
        { label: 'True Shift Δμ', value: fmtNum(breakSize, 2) },
        { label: 'Est. Shift (Post−Pre)', value: fmtNum(mean(primary.slice(tb)) - mean(primary.slice(0, tb)), 3) },
        { label: 'Chow F-stat', value: fmtNum(chowF, 2), tone: chowF > 3.9 ? 'pass' : 'warn' },
      ];
      charts = [
        {
          id: 'sim_break_y',
          title: `Simulated Level Shift Δμ=${breakSize} at t=${tb + 1}`,
          kind: 'line',
          xKey: 't',
          refLineY: breakSize / 2,
          series: [{ key: 'y', label: 'y_t', color: '#1e3a8a' }],
          data: labels.map((t, i) => ({ t, y: Number(primary[i].toFixed(4)) })),
        },
      ];
      pythonCode = `import numpy as np\nnp.random.seed(${seed})\ny = np.random.normal(0, ${sigma}, ${n})\ny[${tb}:] += ${breakSize}`;
    } else {
      // Monte Carlo ADF Size / Power Study
      const R = Math.max(50, Math.min(500, reps));
      const tStats: number[] = [];
      for (let r = 0; r < R; r++) {
        const y = new Array(n).fill(0);
        for (let t = 1; t < n; t++) y[t] = mcRho * y[t - 1] + drawInnovation(rng, dist, sigma);
        tStats.push(quickAdfT(y));
      }
      primary = tStats;
      const rej1 = (100 * tStats.filter((v) => v < -3.48).length) / R;
      const rej5 = (100 * tStats.filter((v) => v < -2.88).length) / R;
      const rej10 = (100 * tStats.filter((v) => v < -2.58).length) / R;
      const mn = Math.min(...tStats), mx = Math.max(...tStats);
      const bins = 16;
      const bw = (mx - mn || 1) / bins;
      const hist = Array.from({ length: bins }, (_, b) => {
        const lo = mn + b * bw, hi = lo + bw;
        return { bin: lo.toFixed(2), count: tStats.filter((v) => (b === bins - 1 ? v >= lo && v <= hi : v >= lo && v < hi)).length };
      });
      headlineMetrics = [
        { label: `Rej. Rate (1%)`, value: `${fmtNum(rej1, 1)}%` },
        { label: `Rej. Rate (5%)`, value: `${fmtNum(rej5, 1)}%`, tone: mcRho >= 0.999 ? (rej5 <= 8 ? 'pass' : 'warn') : rej5 >= 50 ? 'pass' : 'warn' },
        { label: `Rej. Rate (10%)`, value: `${fmtNum(rej10, 1)}%` },
        { label: 'Replications (R)', value: String(R) },
      ];
      charts = [
        {
          id: 'sim_mc_hist',
          title: `Monte Carlo Distribution of ADF t-Statistics (ρ=${mcRho}, R=${R}, T=${n})`,
          kind: 'histogram',
          xKey: 'bin',
          series: [{ key: 'count', label: 'Replications', color: '#1e3a8a', type: 'bar' }],
          data: hist,
        },
      ];
      pythonCode = `import numpy as np\nfrom statsmodels.tsa.stattools import adfuller\nnp.random.seed(${seed})\nstats = []\nfor _ in range(${R}):\n    y = np.zeros(${n})\n    for t in range(1, ${n}): y[t] = ${mcRho}*y[t-1] + np.random.normal(0, ${sigma})\n    stats.append(adfuller(y, maxlag=0)[0])\nprint('5% rejection rate:', np.mean(np.array(stats) < -2.88))`;
    }

    const qRows = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99].map((q) => ({
      stat: `${Math.round(q * 100)}th Percentile`,
      val: quantile(primary, q),
    }));
    tables = [
      {
        id: 'sim_summary_tbl',
        title: process === 'mc_adf' ? 'Empirical Distribution of Simulated ADF t-Statistics' : 'Simulated Primary Series Summary & Quantiles',
        columns: [
          { key: 'stat', label: 'Statistic', align: 'left' },
          { key: 'val', label: 'Value', align: 'right', decimals: 4 },
        ],
        rows: [
          { stat: 'Observations / Replications', val: primary.length },
          { stat: 'Mean', val: mean(primary) },
          { stat: 'Std. Deviation', val: std(primary) },
          { stat: 'Skewness', val: skewness(primary) },
          { stat: 'Kurtosis', val: kurtosis(primary) },
          ...qRows,
        ],
      },
    ];

    return { primary, secondary, tertiary, extraLabel, labels, headlineMetrics, charts, tables, pythonCode };
  }, [process, T, reps, seed, dist, sigma, phi1, theta1, drift, fracD, garchAlpha, garchBeta, betaPos, betaNeg, ecmAlpha, breakSize, mcRho]);

  const handleSendToWorkbench = () => {
    const hasSecond = sim.secondary.length === sim.primary.length && process !== 'mc_adf';
    const cols = hasSecond ? ['date', 'y_sim', sim.extraLabel] : ['date', 'y_sim'];
    const numCols = hasSecond ? ['y_sim', sim.extraLabel] : ['y_sim'];
    const rows: DataRow[] = sim.primary.map((v, i) => {
      const r: DataRow = { date: `t${i + 1}`, y_sim: Number(v.toFixed(6)) };
      if (hasSecond) r[sim.extraLabel] = Number(sim.secondary[i].toFixed(6));
      return r;
    });
    const ds: Dataset = {
      id: `sim_${process}_${seed}_${Date.now()}`,
      name: `Simulated ${PROCESSES.find((p) => p.id === process)?.label ?? process} (T=${sim.primary.length})`,
      description: `Generated in Simulation Lab (seed=${seed}, dist=${dist}).`,
      sourceLabel: 'Simulation Lab',
      frequency: 'Index',
      dateColumn: 'date',
      columns: cols,
      numericColumns: numCols,
      rows,
    };
    onSendDataset(ds);
    onNotify(`Loaded "${ds.name}" into Workbench.`);
  };

  const handleExportCsv = () => {
    const header = sim.secondary.length === sim.primary.length && process !== 'mc_adf' ? `date,y_sim,${sim.extraLabel}` : 'date,y_sim';
    const lines = sim.primary.map((v, i) =>
      header.includes(sim.extraLabel) ? `t${i + 1},${v.toFixed(6)},${sim.secondary[i].toFixed(6)}` : `t${i + 1},${v.toFixed(6)}`
    );
    downloadTextFile(`simulation_${process}_seed${seed}.csv`, [header, ...lines].join('\n'), 'text/csv;charset=utf-8');
    onNotify('Simulated CSV downloaded.');
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-6 py-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="font-mono text-xs text-slate-500">SIMULATION LAB · MONTE CARLO &amp; DGP GENERATOR</div>
          <h1 className="mt-1 font-display text-2xl font-bold text-slate-900">Time Series Simulation Studio</h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-600">
            Generate reproducible stochastic processes, test estimator bias and ADF size/power via Monte Carlo, and send simulated data straight into the 132-page workbench.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </button>
          <button
            type="button"
            onClick={handleSendToWorkbench}
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800"
          >
            Use in Workbench
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Process selector */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {PROCESSES.map((p) => {
          const active = process === p.id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => setProcess(p.id)}
              className={`rounded-lg border p-3 text-left transition-colors ${
                active ? 'border-blue-900 bg-blue-50/60 text-slate-900' : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              <div className={`text-xs font-semibold ${active ? 'text-blue-900' : 'text-slate-900'}`}>{p.label}</div>
              <div className="mt-1 line-clamp-2 text-[11px] text-slate-500">{p.desc}</div>
            </button>
          );
        })}
      </div>

      {/* Parameter panel */}
      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Sample Size (T)</span>
            <input type="number" min={40} max={600} step={20} value={T} onChange={(e) => setT(Number(e.target.value) || 200)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
          </label>
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Innovation Dist.</span>
            <select value={dist} onChange={(e) => setDist(e.target.value as InnovationDist)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
              <option value="normal">Gaussian N(0,σ²)</option>
              <option value="student_t">Fat-Tailed t(5)</option>
              <option value="skewed">Skewed Shocks</option>
            </select>
          </label>
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Noise Scale (σ)</span>
            <input type="number" min={0.1} max={10} step={0.1} value={sigma} onChange={(e) => setSigma(Math.max(0.1, Number(e.target.value) || 1))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
          </label>
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Random Seed</span>
            <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 1)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
          </label>

          {process === 'arma' && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">AR(1) φ₁</span>
                <input type="number" min={-0.95} max={0.95} step={0.05} value={phi1} onChange={(e) => setPhi1(Math.max(-0.95, Math.min(0.95, Number(e.target.value) || 0)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">MA(1) θ₁</span>
                <input type="number" min={-0.95} max={0.95} step={0.05} value={theta1} onChange={(e) => setTheta1(Math.max(-0.95, Math.min(0.95, Number(e.target.value) || 0)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
            </>
          )}
          {process === 'random_walk' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Drift (μ)</span>
              <input type="number" min={-2} max={2} step={0.05} value={drift} onChange={(e) => setDrift(Number(e.target.value) || 0)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
            </label>
          )}
          {process === 'arfima' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Fractional d</span>
              <input type="number" min={-0.45} max={0.45} step={0.05} value={fracD} onChange={(e) => setFracD(Math.max(-0.45, Math.min(0.45, Number(e.target.value) || 0)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
            </label>
          )}
          {process === 'garch' && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">ARCH α</span>
                <input type="number" min={0.01} max={0.45} step={0.02} value={garchAlpha} onChange={(e) => setGarchAlpha(Math.max(0.01, Math.min(0.45, Number(e.target.value) || 0.1)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">GARCH β</span>
                <input type="number" min={0.1} max={0.95} step={0.02} value={garchBeta} onChange={(e) => setGarchBeta(Math.max(0.1, Math.min(0.95, Number(e.target.value) || 0.8)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
            </>
          )}
          {process === 'ecm' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Speed α (&lt;0)</span>
              <input type="number" min={-0.9} max={-0.02} step={0.05} value={ecmAlpha} onChange={(e) => setEcmAlpha(Math.max(-0.9, Math.min(-0.02, Number(e.target.value) || -0.25)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
            </label>
          )}
          {process === 'nardl' && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">β⁺ (Positive)</span>
                <input type="number" step={0.1} value={betaPos} onChange={(e) => setBetaPos(Number(e.target.value) || 0)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">β⁻ (Negative)</span>
                <input type="number" step={0.1} value={betaNeg} onChange={(e) => setBetaNeg(Number(e.target.value) || 0)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
            </>
          )}
          {process === 'break' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Level Shift (Δμ)</span>
              <input type="number" step={0.5} value={breakSize} onChange={(e) => setBreakSize(Number(e.target.value) || 0)} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
            </label>
          )}
          {process === 'mc_adf' && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">True AR(1) ρ</span>
                <input type="number" min={0.5} max={1.0} step={0.05} value={mcRho} onChange={(e) => setMcRho(Math.max(0.5, Math.min(1.0, Number(e.target.value) || 1)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Replications (R)</span>
                <input type="number" min={50} max={500} step={50} value={reps} onChange={(e) => setReps(Math.max(50, Math.min(500, Number(e.target.value) || 200)))} className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs" />
              </label>
            </>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 pt-3">
          <button
            type="button"
            onClick={() => setShowPython((v) => !v)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-blue-900"
          >
            <Code2 className="h-3.5 w-3.5" />
            {showPython ? 'Hide Python Code' : 'Show Python Code'}
          </button>
          <button
            type="button"
            onClick={() => setSeed((s) => s + 1)}
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-900 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-800"
          >
            <Play className="h-3.5 w-3.5" />
            Resimulate (New Seed)
          </button>
        </div>
      </div>

      {/* Headline metrics */}
      <div className="grid grid-cols-2 gap-4 border-y border-slate-200 py-4 lg:grid-cols-4">
        {sim.headlineMetrics.map((m) => (
          <div key={m.label}>
            <div className="text-[11px] font-medium text-slate-500">{m.label}</div>
            <div
              className={`mt-1 font-mono text-lg font-semibold tabular-nums ${
                m.tone === 'pass'
                  ? 'text-emerald-700'
                  : m.tone === 'warn'
                  ? 'text-amber-700'
                  : m.tone === 'fail'
                  ? 'text-red-700'
                  : 'text-slate-900'
              }`}
            >
              {m.value}
            </div>
          </div>
        ))}
      </div>

      {showPython && (
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-800">Python / NumPy Simulation Code</span>
            <button
              type="button"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(sim.pythonCode);
                  onNotify('Simulation code copied.');
                } catch {
                  onNotify('Select code manually to copy.');
                }
              }}
              className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-100"
            >
              <Copy className="h-3 w-3" />
              Copy
            </button>
          </div>
          <pre className="overflow-x-auto rounded border border-slate-200 bg-white p-3 font-mono text-xs text-slate-800">
            {sim.pythonCode}
          </pre>
        </div>
      )}

      {/* Charts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {sim.charts.map((c) => (
          <ChartCard key={`${process}:${seed}:${c.id}`} chart={c} onNotify={onNotify} />
        ))}
      </div>

      {/* Summary table */}
      {sim.tables.map((t) => (
        <ResultTable key={`${process}:${seed}:${t.id}`} table={t} onNotify={onNotify} />
      ))}
    </div>
  );
};
