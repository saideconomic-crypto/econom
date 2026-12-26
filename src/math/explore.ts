import { AnalysisOutput, CatalogPage, Dataset, ModelParams } from '../types';
import { getNumericSeries } from '../utils/fileParsers';
import {
  chi2PValue,
  cleanSeries,
  computeACF,
  computePeriodogram,
  correlation,
  fitOLS,
  fmtNum,
  fmtP,
  fPValue,
  kurtosis,
  mean,
  median,
  normalCdf,
  quantile,
  skewness,
  stars,
  std,
} from './core';

function hpFilterVec(y: number[], lambda: number): { trend: number[]; cycle: number[] } {
  const n = y.length;
  if (n < 5) return { trend: [...y], cycle: y.map(() => 0) };
  const a: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) a[i][i] = 1;
  for (let i = 0; i < n - 2; i++) {
    const idx = [i, i + 1, i + 2];
    const coef = [1, -2, 1];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) a[idx[r]][idx[c]] += lambda * coef[r] * coef[c];
    }
  }
  const b = [...y];
  for (let i = 0; i < n; i++) {
    const piv = a[i][i] || 1e-12;
    const end = Math.min(n, i + 3);
    for (let j = i + 1; j < end; j++) {
      const f = a[j][i] / piv;
      for (let k = i; k < end; k++) a[j][k] -= f * a[i][k];
      b[j] -= f * b[i];
    }
  }
  const g = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < Math.min(n, i + 3); k++) s -= a[i][k] * g[k];
    g[i] = s / (a[i][i] || 1e-12);
  }
  return { trend: g, cycle: y.map((v, i) => v - g[i]) };
}

function subKey(subOptionId: string): string {
  const idx = subOptionId.indexOf('__');
  return idx >= 0 ? subOptionId.slice(idx + 2) : subOptionId;
}

export function runExploreEngine(
  page: CatalogPage,
  subOptionId: string,
  dataset: Dataset,
  params: ModelParams
): AnalysisOutput {
  const yCol = params.yCol || dataset.numericColumns[0];
  const rawY = getNumericSeries(dataset, yCol);
  const y = cleanSeries(rawY);
  const dates = dataset.rows.map((r) => String(r[dataset.dateColumn] ?? ''));
  const sub = page.subOptions.find((o) => o.id === subOptionId) ?? page.subOptions[0];
  const sk = subKey(sub.id);
  const ts = new Date().toISOString();

  const base = {
    pageId: page.id,
    pageTitle: page.title,
    subOptionId: sub.id,
    subOptionLabel: sub.label,
    mode: 'live' as const,
    timestamp: ts,
    variablesUsed: { y: yCol, exog: params.exogCols, dateCol: dataset.dateColumn },
    parameters: { maxLag: params.maxLag, frequency: dataset.frequency },
  };

  if (page.liveEngine === 'explore_series' || page.liveEngine === 'explore_transforms') {
    const m = mean(y);
    const s = std(y);
    const skw = skewness(y);
    const ku = kurtosis(y);
    const jb = (y.length / 6) * (skw * skw + ((ku - 3) ** 2) / 4);
    const jbP = chi2PValue(jb, 2);
    const min = Math.min(...y);
    const max = Math.max(...y);
    const med = median(y);
    const q1 = quantile(y, 0.25);
    const q3 = quantile(y, 0.75);
    const missCount = rawY.filter((v) => v === null).length;

    const bins = 14;
    const width = (max - min || 1) / bins;
    const histData = Array.from({ length: bins }, (_, b) => {
      const lo = min + b * width;
      const hi = lo + width;
      const count = y.filter((v) => (b === bins - 1 ? v >= lo && v <= hi : v >= lo && v < hi)).length;
      return { bin: `${lo.toFixed(1)}`, count };
    });

    const periodogramRaw = computePeriodogram(y);
    const periodogram = periodogramRaw.slice(0, 40).map((p) => ({
      freq: Number(p.freq.toFixed(3)),
      power: Number(p.power.toFixed(4)),
    }));
    const peakSpec = [...periodogramRaw].sort((a, b) => b.power - a.power)[0];

    const win = Math.max(6, Math.min(24, Math.floor(y.length / 8)));
    const rollingData = y.slice(win - 1).map((_, idx) => {
      const seg = y.slice(idx, idx + win);
      return { date: dates[idx + win - 1] ?? String(idx), mean: Number(mean(seg).toFixed(4)), sd: Number(std(seg).toFixed(4)) };
    });

    const levelChart = {
      id: `level_plot_${sk}`,
      title: `${yCol} — Time Series Path`,
      kind: 'line' as const,
      xKey: 'date',
      series: [{ key: 'y', label: yCol, color: '#1e3a8a' }],
      data: y.map((val, i) => ({ date: dates[i], y: val })),
      yLabel: yCol,
    };
    const histChart = {
      id: `hist_plot_${sk}`,
      title: `${yCol} — Empirical Distribution`,
      kind: 'histogram' as const,
      xKey: 'bin',
      series: [{ key: 'count', label: 'Frequency', color: '#0f766e', type: 'bar' as const }],
      data: histData,
    };
    const specChart = {
      id: `spec_plot_${sk}`,
      title: `${yCol} — Sample Periodogram (Spectral Density)`,
      kind: 'line' as const,
      xKey: 'freq',
      series: [{ key: 'power', label: 'Power', color: '#b45309' }],
      data: periodogram,
      xLabel: 'Angular frequency ω',
    };
    const rollChart = {
      id: `roll_plot_${sk}`,
      title: `${yCol} — Moving Mean & SD (Window w=${win})`,
      kind: 'line' as const,
      xKey: 'date',
      series: [
        { key: 'mean', label: 'Rolling Mean', color: '#1e3a8a' },
        { key: 'sd', label: 'Rolling SD', color: '#b91c1c', dashed: true },
      ],
      data: rollingData,
    };

    const descTable = {
      id: `desc_stats_${sk}`,
      title: `Descriptive Statistics — ${yCol}`,
      columns: [
        { key: 'stat', label: 'Statistic', align: 'left' as const },
        { key: 'val', label: 'Value', align: 'right' as const, decimals: 4 },
        { key: 'note', label: 'Interpretation', align: 'left' as const },
      ],
      rows: [
        { stat: 'Mean', val: m, note: 'Sample average' },
        { stat: 'Median (Q50)', val: med, note: '50th percentile' },
        { stat: 'Std. Deviation', val: s, note: 'Sample dispersion' },
        { stat: 'Minimum', val: min, note: dates[y.indexOf(min)] ?? '' },
        { stat: 'Q25 / 1st Quartile', val: q1, note: '25th percentile' },
        { stat: 'Q75 / 3rd Quartile', val: q3, note: '75th percentile' },
        { stat: 'Maximum', val: max, note: dates[y.indexOf(max)] ?? '' },
        { stat: 'Skewness', val: skw, note: skw > 0.2 ? 'Right-skewed' : skw < -0.2 ? 'Left-skewed' : 'Near symmetric' },
        { stat: 'Kurtosis', val: ku, note: ku > 3.5 ? 'Leptokurtic (fat tails)' : 'Near mesokurtic' },
        { stat: 'Jarque-Bera', val: jb, note: `p = ${fmtP(jbP)} ${stars(jbP)}` },
      ],
      footnote: 'Significance: * p<0.10, ** p<0.05, *** p<0.01.',
    };

    const quantTable = {
      id: `quant_tbl_${sk}`,
      title: `Distribution & Tail Quantiles — ${yCol}`,
      columns: [
        { key: 'pct', label: 'Quantile', align: 'left' as const },
        { key: 'val', label: 'Value', align: 'right' as const, decimals: 4 },
      ],
      rows: [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99].map((q) => ({
        pct: `P${Math.round(q * 100)} (q=${q.toFixed(2)})`,
        val: quantile(y, q),
      })),
    };

    const specTable = {
      id: `spec_tbl_${sk}`,
      title: `Dominant Spectral Frequencies — ${yCol}`,
      columns: [
        { key: 'freq', label: 'Frequency ω', align: 'right' as const, decimals: 4 },
        { key: 'period', label: 'Implied Period', align: 'right' as const, decimals: 1 },
        { key: 'power', label: 'Spectral Power', align: 'right' as const, decimals: 4 },
      ],
      rows: [...periodogramRaw]
        .sort((a, b) => b.power - a.power)
        .slice(0, 8)
        .map((p) => ({ freq: p.freq, period: p.freq > 1e-4 ? (2 * Math.PI) / p.freq : 0, power: p.power })),
    };

    const charts =
      page.liveEngine === 'explore_series' && sk === 'opt_2'
        ? [histChart, levelChart]
        : page.liveEngine === 'explore_series' && sk === 'opt_3'
        ? [specChart, levelChart]
        : page.liveEngine === 'explore_series' && sk === 'opt_4'
        ? [rollChart, levelChart]
        : [levelChart, histChart, specChart];

    const tables =
      page.liveEngine === 'explore_series' && sk === 'opt_2'
        ? [quantTable, descTable]
        : page.liveEngine === 'explore_series' && sk === 'opt_3'
        ? [specTable]
        : [descTable];

    return {
      ...base,
      headlineMetrics:
        page.liveEngine === 'explore_series' && sk === 'opt_3'
          ? [
              { label: 'Dominant ω', value: fmtNum(peakSpec?.freq, 3) },
              { label: 'Implied Period', value: peakSpec && peakSpec.freq > 1e-4 ? `${fmtNum((2 * Math.PI) / peakSpec.freq, 1)} p` : '—' },
              { label: 'Peak Power', value: fmtNum(peakSpec?.power, 3) },
              { label: 'Observations', value: String(y.length) },
            ]
          : [
              { label: 'Observations', value: String(y.length), detail: `${missCount} missing` },
              { label: 'Mean / Median', value: `${fmtNum(m, 3)} / ${fmtNum(med, 3)}` },
              { label: 'Std. Dev.', value: fmtNum(s, 3), detail: `IQR ${fmtNum(q3 - q1, 3)}` },
              { label: 'Jarque-Bera', value: `${fmtNum(jb, 2)} (p=${fmtP(jbP)})`, tone: jbP < 0.05 ? 'warn' : 'pass', detail: jbP < 0.05 ? 'Non-normal' : 'Normal' },
            ],
      verdict: {
        label: jbP < 0.05 ? 'Non-Gaussian Distribution · Reject JB H₀' : 'Consistent with Normality · Fail to Reject H₀',
        detail: `${sub.label} · Skewness = ${fmtNum(skw, 3)}, Kurtosis = ${fmtNum(ku, 3)}.`,
        tone: jbP < 0.05 ? 'warn' : 'pass',
      },
      tables,
      charts,
      notes: [
        page.liveEngine === 'explore_transforms'
          ? 'Open the 99-Formula Studio button above to create and persist transformed columns directly inside your active dataset.'
          : `Active view: ${sub.label}.`,
      ],
      pythonCode: `import pandas as pd, numpy as np\nfrom scipy import stats\n\ns = df['${yCol}'].dropna()\nprint(s.describe())\njb, p = stats.jarque_bera(s)\nprint(f'Skew={stats.skew(s):.4f}, Kurt={stats.kurtosis(s, fisher=False):.4f}, JB={jb:.3f} (p={p:.4f})')`,
    };
  }

  if (page.liveEngine === 'explore_autocorr') {
    const maxLag = Math.min(params.maxLag, Math.floor(y.length / 2) - 2);
    const acfRows = computeACF(y, maxLag);
    const ci = 1.96 / Math.sqrt(y.length);
    const lastQ = acfRows[acfRows.length - 1];
    const xCol = params.exogCols[0] && params.exogCols[0] !== yCol ? params.exogCols[0] : dataset.numericColumns.find((c) => c !== yCol);
    const x = xCol ? cleanSeries(getNumericSeries(dataset, xCol)) : null;

    const ccfData = x
      ? Array.from({ length: 13 }, (_, idx) => {
          const k = idx - 6;
          let num = 0, dx = 0, dy = 0;
          const my = mean(y), mx = mean(x);
          for (let t = Math.max(0, k); t < Math.min(y.length, y.length + k); t++) {
            num += (y[t] - my) * (x[t - k] - mx);
            dy += (y[t] - my) ** 2;
            dx += (x[t - k] - mx) ** 2;
          }
          return { lag: k, corr: Number((num / (Math.sqrt(dx * dy) || 1)).toFixed(4)) };
        })
      : [];

    const q1 = quantile(y, 0.05);
    const q9 = quantile(y, 0.95);
    const yRob = y.map((v) => Math.max(q1, Math.min(q9, v)));
    const robAcf = computeACF(yRob, maxLag);
    const sqAcf = computeACF(y.map((v) => (v - mean(y)) ** 2), maxLag);

    const acfChart = {
      id: `acf_chart_${sk}`,
      title: `${yCol} — ACF Correlogram (±95% Bartlett Band)`,
      kind: 'bar_acf' as const,
      xKey: 'lag',
      ciBound: ci,
      series: [{ key: 'acf', label: 'ACF', color: '#1e3a8a', type: 'bar' as const }],
      data: acfRows.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
    };
    const robChart = {
      id: `rob_acf_chart_${sk}`,
      title: `${yCol} — Outlier-Robust ACF (5% Winsorized)`,
      kind: 'bar_acf' as const,
      xKey: 'lag',
      ciBound: ci,
      series: [{ key: 'acf', label: 'Robust ACF', color: '#b45309', type: 'bar' as const }],
      data: robAcf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
    };
    const pacfChart = {
      id: `pacf_chart_${sk}`,
      title: `${yCol} — PACF Correlogram (±95% Band)`,
      kind: 'bar_acf' as const,
      xKey: 'lag',
      ciBound: ci,
      series: [{ key: 'pacf', label: 'PACF', color: '#0f766e', type: 'bar' as const }],
      data: acfRows.map((r) => ({ lag: r.lag, pacf: Number(r.pacf.toFixed(4)) })),
    };
    const q2Chart = {
      id: `q2_acf_chart_${sk}`,
      title: `${yCol} — Squared Deviations ACF (Heteroskedasticity Check)`,
      kind: 'bar_acf' as const,
      xKey: 'lag',
      ciBound: ci,
      series: [{ key: 'acf', label: 'ACF(y²)', color: '#b91c1c', type: 'bar' as const }],
      data: sqAcf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
    };
    const ccfChart = {
      id: `ccf_chart_${sk}`,
      title: `Cross-Correlation — ${yCol}(t) vs ${xCol}(t−k)`,
      kind: 'bar_acf' as const,
      xKey: 'lag',
      ciBound: ci,
      series: [{ key: 'corr', label: 'CCF', color: '#b45309', type: 'bar' as const }],
      data: ccfData,
    };

    const charts: AnalysisOutput['charts'] =
      sk === 'opt_2'
        ? [robChart, acfChart]
        : sk === 'opt_3'
        ? [q2Chart, acfChart]
        : sk === 'opt_4' && xCol
        ? [ccfChart]
        : [acfChart, pacfChart];

    const tables =
      sk === 'opt_4' && xCol
        ? [
            {
              id: 'ccf_tbl',
              title: `Lead-Lag Cross-Correlation: ${yCol}(t) vs ${xCol}(t−k)`,
              columns: [
                { key: 'lag', label: 'Lag k', align: 'center' as const, decimals: 0 },
                { key: 'corr', label: 'Cross-Corr r(k)', align: 'right' as const, decimals: 4 },
              ],
              rows: ccfData,
            },
          ]
        : [
            {
              id: `acf_table_${sk}`,
              title: `${sub.label} — ${yCol}`,
              columns: [
                { key: 'lag', label: 'Lag', align: 'center' as const, decimals: 0 },
                { key: 'acf', label: 'ACF', align: 'right' as const, decimals: 4 },
                { key: 'robAcf', label: 'Robust ACF', align: 'right' as const, decimals: 4 },
                { key: 'pacf', label: 'PACF', align: 'right' as const, decimals: 4 },
                { key: 'q', label: 'Q-Stat', align: 'right' as const, decimals: 3 },
                { key: 'p', label: 'Prob.', align: 'right' as const, isPValue: true },
              ],
              rows: acfRows.map((r, i) => ({
                lag: r.lag,
                acf: r.acf,
                robAcf: robAcf[i]?.acf ?? r.acf,
                pacf: r.pacf,
                q: r.qStat,
                p: r.qPVal,
              })),
            },
          ];

    return {
      ...base,
      headlineMetrics: [
        { label: sk === 'opt_2' ? 'Lag-1 Robust ACF' : 'Lag-1 ACF', value: fmtNum(sk === 'opt_2' ? robAcf[0]?.acf : acfRows[0]?.acf, 4) },
        { label: sk === 'opt_3' ? 'Lag-1 ACF(y²)' : 'Lag-1 PACF', value: fmtNum(sk === 'opt_3' ? sqAcf[0]?.acf : acfRows[0]?.pacf, 4) },
        { label: `Ljung-Box Q(${maxLag})`, value: fmtNum(lastQ?.qStat, 2), detail: `p=${fmtP(lastQ?.qPVal)}`, tone: (lastQ?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass' },
        { label: '95% Band', value: `±${fmtNum(ci, 3)}` },
      ],
      verdict: {
        label: (lastQ?.qPVal ?? 1) < 0.05 ? 'Significant Serial Correlation · Reject H₀' : 'White-Noise Consistent · Fail to Reject H₀',
        detail: `${sub.label} · Portmanteau Q(${maxLag}) = ${fmtNum(lastQ?.qStat, 3)}, p = ${fmtP(lastQ?.qPVal)}.`,
        tone: (lastQ?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass',
      },
      tables,
      charts,
      notes: ['Slow hyperbolic decay in ACF coupled with rapid PACF drop often indicates fractional integration (consider ARFIMA / ARFIMAX).'],
      pythonCode: `from statsmodels.tsa.stattools import acf, pacf\nfrom statsmodels.stats.diagnostic import acorr_ljungbox\n\ns = df['${yCol}'].dropna()\nprint('ACF:', acf(s, nlags=${maxLag}))\nprint('PACF:', pacf(s, nlags=${maxLag}))\nprint(acorr_ljungbox(s, lags=range(1, ${maxLag + 1}), return_df=True))`,
    };
  }

  if (page.liveEngine === 'explore_missing') {
    const gapIdx = rawY.map((v, i) => (v === null ? i : -1)).filter((i) => i >= 0);
    const obsIdx = rawY.map((v, i) => (v !== null ? i : -1)).filter((i) => i > 1 && i < rawY.length - 2);
    const maskStep = Math.max(4, Math.floor(obsIdx.length / Math.max(6, Math.floor(obsIdx.length * 0.12))));
    const masked = obsIdx.filter((_, k) => k % maskStep === 0);
    const maskedSet = new Set(masked);
    const baseArr = rawY.map((v, i) => (maskedSet.has(i) ? null : v));

    const fillMean = mean(y);
    const fillMed = median(y);
    const methods: { name: string; fn: (a: (number | null)[]) => number[] }[] = [
      {
        name: 'Linear Interpolation',
        fn: (a) => {
          const out = [...a];
          for (let i = 0; i < out.length; i++) {
            if (out[i] === null) {
              let l = i - 1; while (l >= 0 && out[l] === null) l--;
              let r = i + 1; while (r < out.length && out[r] === null) r++;
              if (l >= 0 && r < out.length) out[i] = out[l]! + ((out[r]! - out[l]!) * (i - l)) / (r - l);
              else out[i] = l >= 0 ? out[l]! : r < out.length ? out[r]! : fillMean;
            }
          }
          return out as number[];
        },
      },
      { name: 'Forward Fill (LOCF)', fn: (a) => { let last = fillMean; return a.map((v) => (v === null ? last : (last = v))); } },
      {
        name: 'Backward Fill (NOCB)',
        fn: (a) => {
          const out = new Array(a.length).fill(fillMean);
          let next = fillMean;
          for (let i = a.length - 1; i >= 0; i--) out[i] = a[i] === null ? next : (next = a[i]!);
          return out;
        },
      },
      {
        name: 'Local Moving-Mean (k=3)',
        fn: (a) => a.map((v, i) => {
          if (v !== null) return v;
          const win = a.slice(Math.max(0, i - 3), Math.min(a.length, i + 4)).filter((x): x is number => x !== null);
          return win.length ? mean(win) : fillMean;
        }),
      },
      { name: 'Global Mean', fn: (a) => a.map((v) => (v === null ? fillMean : v)) },
      { name: 'Global Median', fn: (a) => a.map((v) => (v === null ? fillMed : v)) },
    ];

    const bench = methods
      .map((meth) => {
        const rec = meth.fn(baseArr);
        const errs = masked.map((i) => (rawY[i] as number) - rec[i]);
        return { method: meth.name, rmse: Math.sqrt(mean(errs.map((e) => e * e))), mae: mean(errs.map(Math.abs)), maskedN: masked.length };
      })
      .sort((a, b) => a.rmse - b.rmse);

    const filteredBench =
      sk === 'opt_3' ? bench.filter((b) => b.method.includes('Linear') || b.method.includes('Moving'))
      : sk === 'opt_4' ? bench.filter((b) => b.method.includes('Forward') || b.method.includes('Backward') || b.method.includes('Median'))
      : bench;

    return {
      ...base,
      headlineMetrics: [
        { label: 'Total Obs.', value: String(rawY.length) },
        { label: 'Missing Gaps', value: String(gapIdx.length), detail: `${((gapIdx.length / rawY.length) * 100).toFixed(1)}%`, tone: gapIdx.length ? 'warn' : 'pass' },
        { label: 'Best Imputer', value: bench[0].method.split(' ')[0], detail: `RMSE ${fmtNum(bench[0].rmse, 3)}` },
        { label: 'Holdout Tested', value: String(masked.length), detail: 'masked points' },
      ],
      verdict: {
        label: `Recommended Imputation: ${bench[0].method}`,
        detail: `${sub.label} · Lowest masked-holdout RMSE (${fmtNum(bench[0].rmse, 4)}).`,
        tone: 'pass',
      },
      tables: [
        {
          id: `missing_bench_${sk}`,
          title: `${sub.label} — ${yCol}`,
          columns: [
            { key: 'method', label: 'Method', align: 'left' },
            { key: 'rmse', label: 'RMSE', align: 'right', decimals: 4 },
            { key: 'mae', label: 'MAE', align: 'right', decimals: 4 },
            { key: 'maskedN', label: 'Holdout N', align: 'center', decimals: 0 },
          ],
          rows: filteredBench,
          footnote: 'Evaluated by masking observed points and comparing recovered values against true observations.',
        },
      ],
      charts: [
        sk === 'opt_2'
          ? {
              id: 'miss_rmse_bar',
              title: 'Imputation RMSE Shootout (Lower = Better)',
              kind: 'bar_acf',
              xKey: 'method',
              series: [{ key: 'rmse', label: 'RMSE', color: '#0f766e', type: 'bar' }],
              data: bench.map((b) => ({ method: b.method.split(' ')[0], rmse: Number(b.rmse.toFixed(4)) })),
            }
          : {
              id: `gap_plot_${sk}`,
              title: `${yCol} — Series Observation Coverage`,
              kind: 'line',
              xKey: 'date',
              series: [{ key: 'y', label: 'Observed', color: '#1e3a8a' }],
              data: rawY.map((v, i) => ({ date: dates[i], y: v })),
            },
      ],
      notes: [
        gapIdx.length === 0
          ? 'No gaps found in this series; the holdout benchmark evaluates which method recovers masked observations most accurately.'
          : `Detected ${gapIdx.length} missing observations at indices: ${gapIdx.slice(0, 10).join(', ')}${gapIdx.length > 10 ? '…' : ''}.`,
      ],
      pythonCode: `s = df['${yCol}']\nprint('Missing count:', s.isna().sum())\nlinear = s.interpolate('linear')\nspline = s.interpolate('cubic')\nffill = s.ffill().bfill()\nbfill = s.bfill().ffill()`,
    };
  }

  if (page.liveEngine === 'explore_outliers') {
    const med = median(y);
    const mad = 1.4826 * median(y.map((v) => Math.abs(v - med))) || std(y) || 1;
    const hampel: number[] = [];
    const flags: { date: string; index: number; value: number; zScore: number; type: string; adjusted: number }[] = [];

    for (let i = 0; i < y.length; i++) {
      const win = y.slice(Math.max(0, i - 3), Math.min(y.length, i + 4));
      const wMed = median(win);
      const wMad = 1.4826 * median(win.map((x) => Math.abs(x - wMed))) || mad;
      const zLocal = (y[i] - wMed) / wMad;
      const zGlobal = (y[i] - med) / mad;
      const adj = Math.abs(zLocal) > 3 ? wMed : y[i];
      hampel.push(adj);

      if (Math.abs(zLocal) > 3 || Math.abs(zGlobal) > 3.2) {
        const postMean = mean(y.slice(i, Math.min(y.length, i + 5)));
        const preMean = mean(y.slice(Math.max(0, i - 5), i));
        const isLS = i > 4 && i < y.length - 5 && Math.abs(postMean - preMean) > 2.2 * wMad;
        flags.push({
          date: dates[i],
          index: i + 1,
          value: y[i],
          zScore: Math.abs(zLocal) > Math.abs(zGlobal) ? zLocal : zGlobal,
          type: isLS ? 'Level Shift (LS)' : 'Additive Outlier (AO)',
          adjusted: adj,
        });
      }
    }

    const shownFlags =
      sk === 'opt_3' ? [...flags].sort((a, b) => Math.abs(b.zScore) - Math.abs(a.zScore))
      : sk === 'opt_4' ? flags.filter((f) => f.adjusted !== f.value)
      : flags;

    return {
      ...base,
      headlineMetrics: [
        { label: 'Detected Points', value: String(flags.length), tone: flags.length > 0 ? 'warn' : 'pass' },
        { label: 'Level Shifts (LS)', value: String(flags.filter((f) => f.type.includes('LS')).length) },
        { label: 'Additive (AO)', value: String(flags.filter((f) => f.type.includes('AO')).length) },
        { label: 'Robust MAD Scale', value: fmtNum(mad, 3) },
      ],
      verdict: {
        label: flags.length ? `${flags.length} Potential Outliers / Shifts Flagged` : 'No Severe Outliers Detected',
        detail: `${sub.label} · Robust MAD scale = ${fmtNum(mad, 3)}.`,
        tone: flags.length ? 'warn' : 'pass',
      },
      tables: [
        {
          id: `outlier_tbl_${sk}`,
          title: `${sub.label} — ${yCol}`,
          columns: [
            { key: 'date', label: 'Date', align: 'left' },
            { key: 'index', label: 'Obs #', align: 'center', decimals: 0 },
            { key: 'type', label: 'Type', align: 'left' },
            { key: 'value', label: 'Raw Value', align: 'right', decimals: 3 },
            { key: 'zScore', label: 'Robust z', align: 'right', decimals: 2 },
            { key: 'adjusted', label: 'Hampel Adj.', align: 'right', decimals: 3 },
          ],
          rows: shownFlags.length
            ? shownFlags.slice(0, 25)
            : [{ date: '—', index: 0, type: 'None above threshold', value: null, zScore: null, adjusted: null }],
        },
      ],
      charts: [
        {
          id: `outlier_chart_${sk}`,
          title: sk === 'opt_2' ? `${yCol} — Hampel Filtered Path (w=3)` : `${yCol} — Raw vs Hampel-Adjusted Series`,
          kind: 'line',
          xKey: 'date',
          series: [
            { key: 'raw', label: 'Raw', color: '#94a3b8' },
            { key: 'adj', label: 'Adjusted', color: sk === 'opt_2' ? '#0f766e' : '#1e3a8a' },
          ],
          data: y.map((v, i) => ({ date: dates[i], raw: v, adj: Number(hampel[i].toFixed(4)) })),
        },
      ],
      notes: ['You can also create an outlier-cleaned column persistently using the Hampel Filter or Winsorize transform in the Transforms tab.'],
      pythonCode: `import numpy as np\ns = df['${yCol}'].dropna()\nmed = s.median()\nmad = 1.4826 * (s - med).abs().median()\nz = (s - med) / mad\noutliers = s[z.abs() > 3.2]\nprint(outliers)`,
    };
  }

  if (page.liveEngine === 'explore_turning') {
    const turns: { date: string; obs: number; kind: string; value: number }[] = [];
    for (let i = 2; i < y.length - 2; i++) {
      const localMax = y[i] >= y[i - 1] && y[i] >= y[i - 2] && y[i] >= y[i + 1] && y[i] >= y[i + 2];
      const localMin = y[i] <= y[i - 1] && y[i] <= y[i - 2] && y[i] <= y[i + 1] && y[i] <= y[i + 2];
      if (localMax && y[i] > y[i - 1]) turns.push({ date: dates[i], obs: i + 1, kind: 'Peak', value: y[i] });
      else if (localMin && y[i] < y[i - 1]) turns.push({ date: dates[i], obs: i + 1, kind: 'Trough', value: y[i] });
    }
    const cap = Math.min(y.length, 150);
    const subY = y.slice(0, cap);
    let S = 0;
    const slopes: number[] = [];
    for (let i = 0; i < subY.length; i++) {
      for (let j = i + 1; j < subY.length; j++) {
        S += Math.sign(subY[j] - subY[i]);
        slopes.push((subY[j] - subY[i]) / (j - i));
      }
    }
    const varS = (cap * (cap - 1) * (2 * cap + 5)) / 18;
    const zMK = S > 0 ? (S - 1) / Math.sqrt(varS) : S < 0 ? (S + 1) / Math.sqrt(varS) : 0;
    const pMK = 2 * (1 - normalCdf(Math.abs(zMK)));
    const senSlope = median(slopes);
    const intercept = median(y) - senSlope * (y.length / 2);

    const senLine = y.map((v, i) => ({ date: dates[i], y: v, trend: Number((intercept + senSlope * i).toFixed(4)) }));
    const inflections = y.slice(2).map((v, i) => ({
      date: dates[i + 2],
      accel: Math.abs(v - 2 * y[i + 1] + y[i]),
      obs: i + 3,
    })).sort((a, b) => b.accel - a.accel).slice(0, 12);

    return {
      ...base,
      headlineMetrics: [
        { label: 'Peaks Found', value: String(turns.filter((t) => t.kind === 'Peak').length) },
        { label: 'Troughs Found', value: String(turns.filter((t) => t.kind === 'Trough').length) },
        { label: 'Mann-Kendall z', value: fmtNum(zMK, 3), detail: `p=${fmtP(pMK)}`, tone: pMK < 0.05 ? 'warn' : 'pass' },
        { label: "Sen's Slope", value: fmtNum(senSlope, 4), detail: 'per period' },
      ],
      verdict: {
        label: pMK < 0.05 ? `${zMK > 0 ? 'Upward' : 'Downward'} Monotonic Trend Detected` : 'No Significant Monotonic Trend',
        detail: `${sub.label} · Mann-Kendall S = ${S}, z = ${fmtNum(zMK, 3)} (p = ${fmtP(pMK)}).`,
        tone: pMK < 0.05 ? 'warn' : 'pass',
      },
      tables: [
        sk === 'opt_2'
          ? {
              id: 'inflect_tbl',
              title: `Top Curvature / Inflection Points (|Δ²y|) — ${yCol}`,
              columns: [
                { key: 'date', label: 'Date', align: 'left' },
                { key: 'obs', label: 'Obs #', align: 'center', decimals: 0 },
                { key: 'accel', label: '|Δ²y|', align: 'right', decimals: 4 },
              ],
              rows: inflections,
            }
          : sk === 'opt_3' || sk === 'opt_4'
          ? {
              id: 'mk_tbl',
              title: `Mann-Kendall & Sen Slope Summary — ${yCol}`,
              columns: [
                { key: 'metric', label: 'Statistic', align: 'left' },
                { key: 'val', label: 'Value', align: 'right', decimals: 4 },
              ],
              rows: [
                { metric: 'Kendall S', val: S },
                { metric: 'z-statistic', val: zMK },
                { metric: 'Two-sided p-value', val: pMK },
                { metric: "Sen's Slope (median Δy/Δt)", val: senSlope },
              ],
            }
          : {
              id: 'turns_tbl',
              title: `Identified Turning Points (Peaks & Troughs) — ${yCol}`,
              columns: [
                { key: 'date', label: 'Date', align: 'left' },
                { key: 'obs', label: 'Obs #', align: 'center', decimals: 0 },
                { key: 'kind', label: 'Phase Turn', align: 'left' },
                { key: 'value', label: 'Level', align: 'right', decimals: 3 },
              ],
              rows: turns.slice(0, 24),
            },
      ],
      charts: [
        {
          id: `turns_chart_${sk}`,
          title: sk === 'opt_4' ? `${yCol} with Robust Sen's Trend Line` : `${yCol} — Series Trajectory`,
          kind: 'line',
          xKey: 'date',
          series: sk === 'opt_4'
            ? [{ key: 'y', label: yCol, color: '#94a3b8' }, { key: 'trend', label: "Sen's Trend", color: '#1e3a8a' }]
            : [{ key: 'y', label: yCol, color: '#1e3a8a' }],
          data: sk === 'opt_4' ? senLine : y.map((v, i) => ({ date: dates[i], y: v })),
        },
      ],
      notes: ["Sen's slope is the median of all pairwise slopes and is robust to outliers."],
      pythonCode: `from scipy.stats import kendalltau\ns = df['${yCol}'].dropna()\ntau, p = kendalltau(np.arange(len(s)), s)\nprint(f'Kendall tau={tau:.4f}, p={p:.4f}')`,
    };
  }

  if (page.liveEngine === 'explore_trend_cycle') {
    const lam = dataset.frequency === 'Annual' ? 100 : dataset.frequency === 'Quarterly' ? 1600 : dataset.frequency === 'Monthly' ? 14400 : 1600;
    const { trend, cycle } = hpFilterVec(y, lam);
    const h = Math.min(8, Math.max(2, Math.floor(y.length / 10)));
    const hamCycle: (number | null)[] = y.map((v, t) => (t >= h ? v - y[t - h] : null));
    // Bandpass approximation: difference between short HP (lam=16) and long HP (lam)
    const { trend: shortT } = hpFilterVec(y, Math.max(6, Math.floor(lam / 100)));
    const bpCycle = shortT.map((st, i) => st - trend[i]);
    const varY = std(y) ** 2;
    const varC = std(cycle) ** 2;
    const varT = std(trend) ** 2;

    const cycleChart = {
      id: `tc_cycle_${sk}`,
      title: sk === 'opt_2'
        ? `${yCol} — Hamilton Regression Cycle (h=${h})`
        : sk === 'opt_3'
        ? `${yCol} — Bandpass Proxy Cycle (Short−Long)`
        : `${yCol} — HP Cyclical Component`,
      kind: 'line' as const,
      xKey: 'date',
      refLineY: 0,
      series: sk === 'opt_2'
        ? [{ key: 'ham', label: `Hamilton (h=${h})`, color: '#b45309' }]
        : sk === 'opt_3'
        ? [{ key: 'bp', label: 'Bandpass Cycle', color: '#0f766e' }]
        : [
            { key: 'hp', label: 'HP Cycle', color: '#0f766e' },
            { key: 'ham', label: `Hamilton (h=${h})`, color: '#b45309', dashed: true },
          ],
      data: y.map((_, i) => ({
        date: dates[i],
        hp: Number(cycle[i].toFixed(4)),
        bp: Number(bpCycle[i].toFixed(4)),
        ham: hamCycle[i] === null ? null : Number(hamCycle[i]!.toFixed(4)),
      })),
    };

    const trendChart = {
      id: `tc_trend_${sk}`,
      title: `${yCol} — Observed vs HP Trend (λ=${lam})`,
      kind: 'line' as const,
      xKey: 'date',
      series: [
        { key: 'y', label: 'Observed', color: '#94a3b8' },
        { key: 'trend', label: sk === 'opt_4' ? 'Smooth Trend' : 'HP Trend', color: '#1e3a8a' },
      ],
      data: y.map((v, i) => ({ date: dates[i], y: v, trend: Number(trend[i].toFixed(4)) })),
    };

    return {
      ...base,
      headlineMetrics: [
        { label: 'HP Lambda λ', value: String(lam), detail: dataset.frequency },
        { label: 'Trend Std. Dev.', value: fmtNum(std(trend), 3) },
        { label: 'Cycle Std. Dev.', value: fmtNum(std(sk === 'opt_3' ? bpCycle : cycle), 3) },
        { label: 'Cycle / Total Var', value: `${((varC / (varY || 1)) * 100).toFixed(1)}%` },
      ],
      verdict: {
        label: `${sub.label} — Decomposition Complete`,
        detail: `HP filter (λ=${lam}) separates ${((varT / (varY || 1)) * 100).toFixed(1)}% trend variation from cyclical fluctuations.`,
        tone: 'neutral',
      },
      tables: [
        {
          id: `tc_tbl_${sk}`,
          title: `Decomposition Summary — ${yCol}`,
          columns: [
            { key: 'comp', label: 'Component', align: 'left' },
            { key: 'mean', label: 'Mean', align: 'right', decimals: 4 },
            { key: 'sd', label: 'Std. Dev.', align: 'right', decimals: 4 },
            { key: 'min', label: 'Min', align: 'right', decimals: 4 },
            { key: 'max', label: 'Max', align: 'right', decimals: 4 },
          ],
          rows: [
            { comp: 'Observed y_t', mean: mean(y), sd: std(y), min: Math.min(...y), max: Math.max(...y) },
            { comp: 'HP Trend τ_t', mean: mean(trend), sd: std(trend), min: Math.min(...trend), max: Math.max(...trend) },
            { comp: 'HP Cycle c_t', mean: mean(cycle), sd: std(cycle), min: Math.min(...cycle), max: Math.max(...cycle) },
            { comp: 'Bandpass Proxy Cycle', mean: mean(bpCycle), sd: std(bpCycle), min: Math.min(...bpCycle), max: Math.max(...bpCycle) },
            {
              comp: `Hamilton Diff (h=${h})`,
              mean: mean(hamCycle.filter((x): x is number => x !== null)),
              sd: std(hamCycle.filter((x): x is number => x !== null)),
              min: Math.min(...hamCycle.filter((x): x is number => x !== null)),
              max: Math.max(...hamCycle.filter((x): x is number => x !== null)),
            },
          ],
        },
      ],
      charts: sk === 'opt_2' || sk === 'opt_3' ? [cycleChart, trendChart] : [trendChart, cycleChart],
      notes: ['Hamilton (2018) provides a regression-based cycle that avoids spurious end-of-sample smoothing artifacts in HP filters.'],
      pythonCode: `import statsmodels.api as sm\ncycle, trend = sm.tsa.filters.hpfilter(df['${yCol}'].interpolate(), lamb=${lam})`,
    };
  }

  // explore_linearity: Levels vs logs, Keenan, Tsay, Terasvirta, BDS-style nonlinearity check
  const p = Math.min(4, Math.max(1, params.p));
  const yDep: number[] = [];
  const XLin: number[][] = [];
  const XQuad: number[][] = [];
  for (let t = p; t < y.length; t++) {
    yDep.push(y[t]);
    const lags = Array.from({ length: p }, (_, i) => y[t - i - 1]);
    XLin.push([1, ...lags]);
    const quads: number[] = [];
    for (let i = 0; i < p; i++) {
      for (let j = i; j < p; j++) quads.push(lags[i] * lags[j]);
    }
    XQuad.push([1, ...lags, ...quads]);
  }
  const resLin = fitOLS(yDep, XLin);
  const resQuad = fitOLS(yDep, XQuad);
  const df1 = Math.max(1, XQuad[0].length - XLin[0].length);
  const df2 = Math.max(1, yDep.length - XQuad[0].length);
  const tsayF = ((resLin.rss - resQuad.rss) / df1) / (resQuad.rss / df2);
  const tsayP = fPValue(tsayF, df1, df2);

  const XKeen = XLin.map((row, i) => [...row, resLin.fitted[i] ** 2]);
  const resKeen = fitOLS(yDep, XKeen);
  const keenF = ((resLin.rss - resKeen.rss) / 1) / (resKeen.rss / Math.max(1, yDep.length - XKeen[0].length));
  const keenP = fPValue(keenF, 1, Math.max(1, yDep.length - XKeen[0].length));

  const XTer = XLin.map((row, i) => [...row, resLin.fitted[i] ** 2, resLin.fitted[i] ** 3]);
  const resTer = fitOLS(yDep, XTer);
  const terF = ((resLin.rss - resTer.rss) / 2) / (resTer.rss / Math.max(1, yDep.length - XTer[0].length));
  const terP = fPValue(terF, 2, Math.max(1, yDep.length - XTer[0].length));

  const allPos = y.every((v) => v > 0);
  const jbLvl = (y.length / 6) * (skewness(y) ** 2 + ((kurtosis(y) - 3) ** 2) / 4);
  const logY = allPos ? y.map(Math.log) : null;
  const jbLog = logY ? (logY.length / 6) * (skewness(logY) ** 2 + ((kurtosis(logY) - 3) ** 2) / 4) : null;
  const preferLog = jbLog !== null && jbLog < jbLvl * 0.85;

  const sq = resLin.residuals.map((e) => e * e);
  const sqAcf = computeACF(sq, 6);
  const sqQ = sqAcf[sqAcf.length - 1];

  const allLinRows = [
    { test: 'Tsay Quadratic Nonlinearity (F)', stat: tsayF, p: tsayP, decision: tsayP < 0.05 ? 'Reject H₀ (Nonlinear)' : 'Fail to Reject' },
    { test: 'Keenan Nonlinearity (F)', stat: keenF, p: keenP, decision: keenP < 0.05 ? 'Reject H₀ (Nonlinear)' : 'Fail to Reject' },
    { test: 'Teräsvirta Neural/STAR (F)', stat: terF, p: terP, decision: terP < 0.05 ? 'Reject H₀ (Nonlinear)' : 'Fail to Reject' },
    { test: 'McLeod-Li Q²(6) (BDS Proxy)', stat: sqQ?.qStat ?? 0, p: sqQ?.qPVal ?? 1, decision: (sqQ?.qPVal ?? 1) < 0.05 ? 'Reject H₀ (Dependence)' : 'Fail to Reject' },
    { test: 'JB Normality (Level)', stat: jbLvl, p: chi2PValue(jbLvl, 2), decision: preferLog ? 'Consider ln(y)' : 'Acceptable' },
    ...(jbLog !== null ? [{ test: 'JB Normality (ln y)', stat: jbLog, p: chi2PValue(jbLog, 2), decision: preferLog ? 'Lower JB (Preferred)' : 'Higher JB' }] : []),
  ];

  const shownLinRows =
    sk === 'opt_1' ? allLinRows.filter((r) => r.test.includes('JB'))
    : sk === 'opt_2' ? allLinRows.filter((r) => r.test.includes('Tsay') || r.test.includes('Keenan'))
    : sk === 'opt_3' ? allLinRows.filter((r) => r.test.includes('Teräsvirta'))
    : sk === 'opt_4' ? allLinRows.filter((r) => r.test.includes('McLeod'))
    : allLinRows;

  return {
    ...base,
    headlineMetrics: [
      { label: 'Tsay F-Test', value: `${fmtNum(tsayF, 2)} (p=${fmtP(tsayP)})`, tone: tsayP < 0.05 ? 'warn' : 'pass' },
      { label: 'Keenan F-Test', value: `${fmtNum(keenF, 2)} (p=${fmtP(keenP)})`, tone: keenP < 0.05 ? 'warn' : 'pass' },
      { label: 'Teräsvirta F', value: `${fmtNum(terF, 2)} (p=${fmtP(terP)})`, tone: terP < 0.05 ? 'warn' : 'pass' },
      { label: 'Scale Choice', value: preferLog ? 'Log Preferred' : 'Level OK', detail: allPos ? `JB ${jbLvl.toFixed(1)} vs ${jbLog!.toFixed(1)}` : 'Has ≤ 0 values' },
    ],
    verdict: {
      label: tsayP < 0.05 || terP < 0.05 ? 'Evidence of Nonlinearity · Consider NARDL / STAR / QR' : 'Consistent with Linearity · Fail to Reject H₀',
      detail: `${sub.label} · Tsay p=${fmtP(tsayP)}, Keenan p=${fmtP(keenP)}, Teräsvirta p=${fmtP(terP)}.`,
      tone: tsayP < 0.05 || terP < 0.05 ? 'warn' : 'pass',
    },
    tables: [
      {
        id: `lin_tbl_${sk}`,
        title: `${sub.label} — ${yCol} (AR(${p}))`,
        columns: [
          { key: 'test', label: 'Test', align: 'left' },
          { key: 'stat', label: 'Statistic', align: 'right', decimals: 4 },
          { key: 'p', label: 'p-value', align: 'right', isPValue: true },
          { key: 'decision', label: 'Decision (5%)', align: 'left' },
        ],
        rows: shownLinRows.length ? shownLinRows : allLinRows,
      },
    ],
    charts: [
      sk === 'opt_4'
        ? {
            id: 'bds_sq_acf',
            title: 'Squared AR(p) Residual ACF (BDS Dependence Proxy)',
            kind: 'bar_acf',
            xKey: 'lag',
            ciBound: 1.96 / Math.sqrt(sq.length),
            series: [{ key: 'acf', label: 'ACF(ε²)', color: '#b91c1c', type: 'bar' }],
            data: sqAcf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
          }
        : {
            id: `lin_resid_${sk}`,
            title: 'AR(p) Residuals vs Fitted Values',
            kind: 'scatter',
            xKey: 'fitted',
            series: [{ key: 'resid', label: 'Residual', color: '#1e3a8a' }],
            data: resLin.fitted.map((f, i) => ({ fitted: Number(f.toFixed(4)), resid: Number(resLin.residuals[i].toFixed(4)) })),
          },
    ],
    notes: [
      'When Tsay or Teräsvirta reject linearity, consider NARDL, Quantile Regression, TAR/SETAR, or LSTAR/ESTAR models.',
      `Pearson r(y, y²) = ${fmtNum(correlation(y, y.map((v) => v * v)), 3)}.`,
    ],
    pythonCode: `import statsmodels.api as sm\nfrom statsmodels.tsa.stattools import bds\ns = df['${yCol}'].dropna()\nprint('BDS:', bds(s, max_dim=3))`,
  };
}
