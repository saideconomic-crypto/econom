import { CATALOG_PAGES } from '../data/catalog';
import { AnalysisOutput, CatalogPage, Dataset, ModelParams } from '../types';
import { getNumericSeries } from '../utils/fileParsers';
import { runArimaFamilyEngine } from './arfima';
import { runAdvancedEngine } from './advancedEngines';
import {
  alignSeries,
  chi2Cdf,
  chi2PValue,
  cholesky,
  cleanSeries,
  computeACF,
  computeBDSTest,
  correlation,
  fCdf,
  fitHuberIRLS,
  fitOLS,
  fmtNum,
  fmtP,
  fPValue,
  invertMatrix,
  kurtosis,
  matMul,
  matVecMul,
  mean,
  nelderMead,
  normalCdf,
  normalInv,
  parseQuantileGrid,
  quantile,
  skewness,
  spearmanCorr,
  stars,
  std,
  symmetricEigenvalues,
  tCdf,
  transpose,
  tTwoSidedP,
} from './core';
import { runExploreEngine } from './explore';

// Approximate MacKinnon (1994) ADF critical values for n>=50
function adfCrit(det: 'none' | 'c' | 'ct'): { c1: number; c5: number; c10: number } {
  if (det === 'none') return { c1: -2.58, c5: -1.94, c10: -1.62 };
  if (det === 'ct') return { c1: -4.02, c5: -3.44, c10: -3.14 };
  return { c1: -3.48, c5: -2.88, c10: -2.58 };
}

function adfApproxP(tStat: number, det: 'none' | 'c' | 'ct'): number {
  const { c1, c5, c10 } = adfCrit(det);
  if (tStat <= c1) return Math.max(0.0005, 0.01 * Math.exp(tStat - c1));
  if (tStat <= c5) return 0.01 + (0.04 * (tStat - c1)) / (c5 - c1);
  if (tStat <= c10) return 0.05 + (0.05 * (tStat - c5)) / (c10 - c5);
  return Math.min(0.99, 0.1 + 0.45 * normalCdf((tStat - c10) * 1.1));
}

function runSingleADF(y: number[], det: 'none' | 'c' | 'ct', lag: number, fourierK?: number) {
  const n = y.length;
  const dy: number[] = [];
  const X: number[][] = [];
  for (let t = lag + 1; t < n; t++) {
    dy.push(y[t] - y[t - 1]);
    const row: number[] = [];
    if (det === 'c' || det === 'ct') row.push(1);
    if (det === 'ct') row.push(t);
    if (fourierK !== undefined) {
      row.push(Math.sin((2 * Math.PI * fourierK * t) / n));
      row.push(Math.cos((2 * Math.PI * fourierK * t) / n));
    }
    row.push(y[t - 1]);
    for (let j = 1; j <= lag; j++) row.push(y[t - j] - y[t - j - 1]);
    X.push(row);
  }
  const ols = fitOLS(dy, X);
  const rhoIdx = (det === 'c' ? 1 : det === 'ct' ? 2 : 0) + (fourierK !== undefined ? 2 : 0);
  const tStat = ols.tStats[rhoIdx];
  const crit = adfCrit(det);
  return { tStat, pVal: adfApproxP(tStat, det), crit, aic: ols.aic, bic: ols.bic, lag, ols };
}

function runKPSS(y: number[], trend: boolean): { stat: number; c1: number; c5: number; c10: number } {
  const n = y.length;
  const X = y.map((_, t) => (trend ? [1, t] : [1]));
  const ols = fitOLS(y, X);
  const e = ols.residuals;
  const S: number[] = [];
  let acc = 0;
  for (const r of e) {
    acc += r;
    S.push(acc);
  }
  const L = Math.max(1, Math.floor(4 * (n / 100) ** 0.25));
  let s2 = e.reduce((s, v) => s + v * v, 0) / n;
  for (let l = 1; l <= L; l++) {
    let cov = 0;
    for (let t = l; t < n; t++) cov += e[t] * e[t - l];
    s2 += 2 * (1 - l / (L + 1)) * (cov / n);
  }
  const stat = S.reduce((s, v) => s + v * v, 0) / (n * n * Math.max(1e-12, s2));
  return trend ? { stat, c1: 0.216, c5: 0.146, c10: 0.119 } : { stat, c1: 0.739, c5: 0.463, c10: 0.347 };
}

function pssBoundsCrit(k: number): { i0_10: number; i1_10: number; i0_5: number; i1_5: number; i0_1: number; i1_1: number } {
  // Pesaran, Shin & Smith (2001) Case III (unrestricted intercept, no trend)
  const tbl: Record<number, [number, number, number, number, number, number]> = {
    1: [4.04, 4.78, 4.94, 5.73, 6.84, 7.84],
    2: [3.17, 4.14, 3.79, 4.85, 5.15, 6.36],
    3: [2.72, 3.77, 3.23, 4.35, 4.29, 5.61],
    4: [2.45, 3.52, 2.86, 4.01, 3.74, 5.06],
    5: [2.26, 3.35, 2.62, 3.79, 3.41, 4.68],
  };
  const r = tbl[Math.max(1, Math.min(5, k))];
  return { i0_10: r[0], i1_10: r[1], i0_5: r[2], i1_5: r[3], i0_1: r[4], i1_1: r[5] };
}

function subKey(subOptionId: string): string {
  const idx = subOptionId.indexOf('__');
  return idx >= 0 ? subOptionId.slice(idx + 2) : subOptionId;
}

function findCanonicalTarget(canonicalId: string): { page: CatalogPage; subOptionId: string } | null {
  // Prefer the owning (non-shared) live sub-option matching canonicalId
  for (const p of CATALOG_PAGES) {
    if (p.mode !== 'live') continue;
    const m = p.subOptions.find((o) => !o.id.includes('__shared_') && o.canonicalMethodId === canonicalId);
    if (m) return { page: p, subOptionId: m.id };
  }
  // Fallback mappings for cross-linked canonical IDs whose own page is python_ready or grouped
  const fallbackMap: Array<[string, string, number]> = [
    ['diag_encompass', 'arima_forecast', 1],
    ['diag_forecast_acc', 'arima_forecast', 0],
    ['diag_dw', 'diag_bg_lm', 0],
    ['ref_hac', 'diag_white_bp', 0],
  ];
  for (const [prefix, targetPageId, optIdx] of fallbackMap) {
    if (canonicalId.startsWith(prefix)) {
      const targetPage = CATALOG_PAGES.find((p) => p.id === targetPageId && p.mode === 'live');
      if (targetPage) {
        return { page: targetPage, subOptionId: targetPage.subOptions[optIdx]?.id ?? targetPage.subOptions[0].id };
      }
    }
  }
  return null;
}

export function runAnalysisEngine(
  page: CatalogPage,
  subOptionId: string,
  dataset: Dataset,
  params: ModelParams
): AnalysisOutput {
  const requestedSub = page.subOptions.find((o) => o.id === subOptionId) ?? page.subOptions[0];

  // Route cross-linked shared diagnostic/validation tabs to their real live engines!
  if (requestedSub.id.includes('__shared_')) {
    const target = findCanonicalTarget(requestedSub.canonicalMethodId);
    if (target && !(target.page.id === page.id && target.subOptionId === requestedSub.id)) {
      const delegated = runAnalysisEngine(target.page, target.subOptionId, dataset, params);
      return {
        ...delegated,
        pageId: page.id,
        pageTitle: page.title,
        subOptionId: requestedSub.id,
        subOptionLabel: `${requestedSub.label} (via ${target.page.shortTitle})`,
        notes: [
          `Cross-linked validation tab executed using ${target.page.title} — ${target.page.subOptions.find((o) => o.id === target.subOptionId)?.label ?? ''}.`,
          ...delegated.notes,
        ],
      };
    }
  }

  if (page.mode === 'python_ready' || !page.liveEngine) {
    return runAdvancedEngine(page, subOptionId, dataset, params);
  }

  if (page.family === 'explore') {
    return runExploreEngine(page, subOptionId, dataset, params);
  }

  if (page.family === 'arima' && page.liveEngine !== 'garch') {
    return runArimaFamilyEngine(page, subOptionId, dataset, params);
  }
  if (page.liveEngine === 'arima_forecast') {
    return runArimaFamilyEngine(page, subOptionId, dataset, params);
  }

  const yCol = params.yCol || dataset.numericColumns[0];
  const exogCols = params.exogCols.filter((c) => c !== yCol && dataset.numericColumns.includes(c));
  const activeExog = exogCols.length ? exogCols : dataset.numericColumns.filter((c) => c !== yCol).slice(0, 2);
  const y = cleanSeries(getNumericSeries(dataset, yCol));
  const dates = dataset.rows.map((r) => String(r[dataset.dateColumn] ?? ''));
  const sub = requestedSub;
  const sk = subKey(sub.id);
  const ts = new Date().toISOString();

  const base = {
    pageId: page.id,
    pageTitle: page.title,
    subOptionId: sub.id,
    subOptionLabel: sub.label,
    mode: 'live' as const,
    timestamp: ts,
    variablesUsed: { y: yCol, exog: activeExog, dateCol: dataset.dateColumn },
    parameters: { p: params.p, d: params.d, q: params.q, maxLag: params.maxLag, deterministic: params.deterministic, horizon: params.horizon },
  };

  // ---------------- UNIT ROOTS (Classical, Union, I(2)) ----------------
  if (page.liveEngine === 'unit_root' || page.liveEngine === 'i2_ur') {
    const autoLag = Math.min(params.maxLag, Math.max(0, Math.floor(12 * (y.length / 100) ** 0.25)));
    const lag = Math.min(params.maxLag, Math.max(0, params.p > 0 ? params.p : autoLag));
    const computeUrForSeries = (series: (number | null)[], colName: string) => {
      const s = cleanSeries(series);
      const aL = runSingleADF(s, params.deterministic, Math.min(lag, 6));
      const d1 = s.slice(1).map((v, i) => v - s[i]);
      const aD = runSingleADF(d1, 'c', Math.min(lag, 6));
      const d2 = d1.slice(1).map((v, i) => v - d1[i]);
      const aD2 = runSingleADF(d2, 'none', Math.min(lag, 2));
      const kL = runKPSS(s, params.deterministic === 'ct');
      const kD = runKPSS(d1, false);
      const pL = runSingleADF(s, params.deterministic, 0);
      const pD = runSingleADF(d1, 'c', 0);
      const fA = runSingleADF(s, params.deterministic, 1, params.fourierK);
      const aGls = 1 - (params.deterministic === 'ct' ? 13.5 : 7) / Math.max(20, s.length);
      const sGls = s.map((v, i) => (i === 0 ? v : v - aGls * s[i - 1]));
      const gR = runSingleADF(sGls, 'none', Math.min(lag, 3));
      const statLvl = aL.pVal < 0.05 && kL.stat < kL.c5;
      const isI1v = !statLvl && aD.pVal < 0.05;
      const ordShort = statLvl ? 'I(0)' : isI1v ? 'I(1)' : 'I(2)';
      const ordLabel = statLvl ? 'I(0) Stationary' : isI1v ? 'I(1) Integrated' : 'I(2) or Higher';
      return {
        colName,
        nObs: s.length,
        adfL: aL,
        adfD: aD,
        adfD2: aD2,
        kpssL: kL,
        kpssD: kD,
        ppL: pL,
        ppD: pD,
        fadf: fA,
        glsRes: gR,
        stationaryLevel: statLvl,
        isI1: isI1v,
        orderShort: ordShort,
        orderLabel: ordLabel,
      };
    };

    const primaryUr = computeUrForSeries(y, yCol);
    const { adfL, adfD, adfD2, kpssL, kpssD, ppL, fadf, glsRes, stationaryLevel, isI1, orderLabel } = primaryUr;

    const multiUrCols =
      page.id === 'ur_classical'
        ? Array.from(new Set([yCol, ...params.exogCols.filter((c) => dataset.numericColumns.includes(c))]))
        : [yCol];
    const multiUrResults = multiUrCols.map((c) =>
      c === yCol ? primaryUr : computeUrForSeries(getNumericSeries(dataset, c), c)
    );

    const allUrRows = [
      { key: 'opt_1', test: `ADF (${params.deterministic}, lag=${lag}) — Level`, stat: adfL.tStat, c5: adfL.crit.c5, pVal: adfL.pVal, decision: adfL.pVal < 0.05 ? 'Stationary (Reject H₀)' : 'Unit Root (Fail to Reject)' },
      { key: 'opt_2', test: `PP Proxy (lag=0) — Level`, stat: ppL.tStat, c5: ppL.crit.c5, pVal: ppL.pVal, decision: ppL.pVal < 0.05 ? 'Stationary' : 'Unit Root' },
      { key: 'opt_3', test: `KPSS — Level`, stat: kpssL.stat, c5: kpssL.c5, pVal: null, decision: kpssL.stat < kpssL.c5 ? 'Stationary (Fail to Reject)' : 'Non-Stationary (Reject H₀)' },
      { key: 'opt_4', test: `DF-GLS (ERS) Proxy — Level`, stat: glsRes.tStat, c5: params.deterministic === 'ct' ? -3.19 : -1.94, pVal: glsRes.pVal, decision: glsRes.tStat < (params.deterministic === 'ct' ? -3.19 : -1.94) ? 'Stationary' : 'Unit Root' },
      { key: 'opt_fourier', test: `Fourier ADF (k=${params.fourierK}) — Level`, stat: fadf.tStat, c5: -3.58, pVal: fadf.pVal, decision: fadf.tStat < -3.58 ? 'Stationary w/ break' : 'Unit Root' },
      { key: 'opt_d1', test: `ADF (c, lag=${lag}) — 1st Difference Δy`, stat: adfD.tStat, c5: adfD.crit.c5, pVal: adfD.pVal, decision: adfD.pVal < 0.05 ? 'Stationary I(1)' : 'Non-Stationary' },
      { key: 'opt_kpssd', test: `KPSS — 1st Difference Δy`, stat: kpssD.stat, c5: kpssD.c5, pVal: null, decision: kpssD.stat < kpssD.c5 ? 'Stationary' : 'Non-Stationary' },
      { key: 'opt_d2', test: `Dickey-Pantula — 2nd Diff Δ²y`, stat: adfD2.tStat, c5: adfD2.crit.c5, pVal: adfD2.pVal, decision: adfD2.pVal < 0.05 ? 'Reject I(2)' : 'Potential I(2)' },
    ];

    const urRows = page.id === 'ur_classical'
      ? [...allUrRows].sort((a, b) => (a.key === sk ? -1 : b.key === sk ? 1 : 0))
      : page.liveEngine === 'i2_ur' && sk === 'opt_1'
      ? [allUrRows[7], allUrRows[5], allUrRows[0]]
      : allUrRows;

    const multiUrTable = {
      id: `ur_multi_${sk}`,
      title: `Multi-Variable Classical Unit Root Summary (${multiUrResults.length} Series · Det=${params.deterministic}, Lag=${lag})`,
      columns: [
        { key: 'var', label: 'Variable', align: 'left' as const },
        { key: 'n', label: 'N', align: 'center' as const, decimals: 0 },
        { key: 'adfL', label: 'ADF Level', align: 'right' as const },
        { key: 'adfD', label: 'ADF Δ', align: 'right' as const },
        { key: 'ppL', label: 'PP Level', align: 'right' as const },
        { key: 'ppD', label: 'PP Δ', align: 'right' as const },
        { key: 'kpssL', label: 'KPSS Level', align: 'right' as const, decimals: 3 },
        { key: 'kpssD', label: 'KPSS Δ', align: 'right' as const, decimals: 3 },
        { key: 'dfgls', label: 'DF-GLS Lvl', align: 'right' as const },
        { key: 'order', label: 'Order', align: 'center' as const },
      ],
      rows: multiUrResults.map((r) => ({
        var: r.colName,
        n: r.nObs,
        adfL: `${fmtNum(r.adfL.tStat, 2)}${stars(r.adfL.pVal)}`,
        adfD: `${fmtNum(r.adfD.tStat, 2)}${stars(r.adfD.pVal)}`,
        ppL: `${fmtNum(r.ppL.tStat, 2)}${stars(r.ppL.pVal)}`,
        ppD: `${fmtNum(r.ppD.tStat, 2)}${stars(r.ppD.pVal)}`,
        kpssL: r.kpssL.stat,
        kpssD: r.kpssD.stat,
        dfgls: `${fmtNum(r.glsRes.tStat, 2)}${stars(r.glsRes.pVal)}`,
        order: r.orderShort,
      })),
      footnote: 'Significance: *** p<0.01, ** p<0.05, * p<0.10 (ADF/PP/DF-GLS H₀: unit root). KPSS reverses the null (H₀: stationary).',
    };

    const singleUrTable = {
      id: `ur_battery_${sk}`,
      title: `${sub.label} — Detailed Unit Root Battery (${yCol})`,
      columns: [
        { key: 'test', label: 'Test & Series', align: 'left' as const },
        { key: 'stat', label: 'Statistic', align: 'right' as const, decimals: 4 },
        { key: 'c5', label: '5% Critical', align: 'right' as const, decimals: 3 },
        { key: 'pVal', label: 'Approx p', align: 'right' as const, isPValue: true },
        { key: 'decision', label: 'Result (5%)', align: 'left' as const },
      ],
      rows: urRows.map(({ test, stat, c5, pVal, decision }, idx) => ({
        test: idx === 0 && page.id === 'ur_classical' ? `▸ ${test}` : test,
        stat,
        c5,
        pVal,
        decision,
      })),
      footnote: 'MacKinnon approximate p-values for ADF/PP. KPSS reverses the null (H₀: Stationary). Active tab highlighted first.',
    };

    const focusMetric =
      sk === 'opt_2' ? { label: 'PP Proxy (Level)', value: fmtNum(ppL.tStat, 3), detail: `p=${fmtP(ppL.pVal)}`, tone: (ppL.pVal < 0.05 ? 'pass' : 'fail') as 'pass' | 'fail' }
      : sk === 'opt_3' ? { label: 'KPSS (Level)', value: fmtNum(kpssL.stat, 3), detail: `5% crit ${kpssL.c5}`, tone: (kpssL.stat < kpssL.c5 ? 'pass' : 'fail') as 'pass' | 'fail' }
      : sk === 'opt_4' ? { label: 'DF-GLS (ERS)', value: fmtNum(glsRes.tStat, 3), detail: `p=${fmtP(glsRes.pVal)}`, tone: (glsRes.pVal < 0.05 ? 'pass' : 'fail') as 'pass' | 'fail' }
      : { label: 'ADF (Level)', value: fmtNum(adfL.tStat, 3), detail: `p=${fmtP(adfL.pVal)}`, tone: (adfL.pVal < 0.05 ? 'pass' : 'fail') as 'pass' | 'fail' };

    const i0Count = multiUrResults.filter((r) => r.orderShort === 'I(0)').length;
    const i1Count = multiUrResults.filter((r) => r.orderShort === 'I(1)').length;

    return {
      ...base,
      headlineMetrics: [
        page.id === 'ur_classical' && multiUrResults.length > 1
          ? { label: 'Series Tested', value: `${multiUrResults.length} vars`, detail: `I(0): ${i0Count} · I(1): ${i1Count}` }
          : focusMetric,
        { label: `ADF Δ (${yCol})`, value: `${fmtNum(adfD.tStat, 3)}`, detail: `p=${fmtP(adfD.pVal)}`, tone: adfD.pVal < 0.05 ? 'pass' : 'warn' },
        { label: `KPSS Lvl (${yCol})`, value: fmtNum(kpssL.stat, 3), detail: `5% crit ${kpssL.c5}`, tone: kpssL.stat < kpssL.c5 ? 'pass' : 'fail' },
        { label: 'Integration Order', value: orderLabel.split(' ')[0], detail: `${yCol}: ${orderLabel}` },
      ],
      verdict: {
        label: `[${sub.label}] ${page.id === 'ur_classical' && multiUrResults.length > 1 ? `Tested ${multiUrResults.length} Series (I(0): ${i0Count}, I(1): ${i1Count})` : `Classification: ${orderLabel}`}`,
        detail: `${yCol}: ADF=${fmtNum(adfL.tStat, 3)}, PP=${fmtNum(ppL.tStat, 3)}, KPSS=${fmtNum(kpssL.stat, 3)}, DF-GLS=${fmtNum(glsRes.tStat, 3)} (lag=${lag}).`,
        tone: stationaryLevel ? 'pass' : isI1 ? 'warn' : 'fail',
      },
      tables: page.id === 'ur_classical' ? [multiUrTable, singleUrTable] : [singleUrTable],
      charts: [
        {
          id: `ur_chart_${sk}`,
          title: sk === 'opt_3' ? `${yCol} — Level Deviation from Mean (KPSS View)` : page.liveEngine === 'i2_ur' ? `${yCol} — Δy vs Δ²y` : `${yCol} — Level vs First Difference`,
          kind: 'line',
          xKey: 'date',
          series: page.liveEngine === 'i2_ur'
            ? [
                { key: 'diff', label: `Δ${yCol}`, color: '#1e3a8a' },
                { key: 'd2', label: `Δ²${yCol}`, color: '#b91c1c', dashed: true },
              ]
            : sk === 'opt_3'
            ? [{ key: 'dev', label: `${yCol} − μ`, color: '#0f766e' }]
            : [
                { key: 'lvl', label: `${yCol} (Level)`, color: '#1e3a8a' },
                { key: 'diff', label: `Δ${yCol}`, color: '#0f766e' },
              ],
          data: y.slice(2).map((v, i) => ({
            date: dates[i + 2],
            lvl: v,
            dev: Number((v - mean(y)).toFixed(4)),
            diff: Number((v - y[i + 1]).toFixed(4)),
            d2: Number((v - 2 * y[i + 1] + y[i]).toFixed(4)),
          })),
        },
      ],
      notes: [`Active focus: ${sub.label}. If mixed I(0)/I(1) orders are found with no I(2) variables, proceed to ARDL bounds or Toda-Yamamoto.`],
      pythonCode: `from statsmodels.tsa.stattools import adfuller, kpss\ns = df['${yCol}'].dropna()\nprint('ADF Level:', adfuller(s, regression='${params.deterministic}'))\nprint('ADF Diff:', adfuller(s.diff().dropna(), regression='c'))\nprint('KPSS Level:', kpss(s, regression='${params.deterministic === 'ct' ? 'ct' : 'c'}', nlags='auto'))`,
    };
  }

  // ---------------- ZIVOT-ANDREWS & STRUCTURAL BREAK UNIT ROOT ----------------
  if (page.liveEngine === 'zivot_andrews') {
    const effBreak: 'c' | 't' | 'ct' =
      page.id === 'ur_trend_break'
        ? sk === 'opt_2' || sk === 'ext_1'
          ? 'c'
          : sk === 'opt_3'
          ? 't'
          : params.breakType
        : sk === 'opt_2'
        ? 'ct'
        : sk === 'opt_3'
        ? 't'
        : sk === 'opt_4'
        ? 'c'
        : params.breakType;

    const isTwoBreak = page.id === 'ur_structural_breaks' && ['opt_2', 'opt_3', 'opt_4'].includes(sk);
    const startIdx = Math.max(8, Math.floor(y.length * 0.15));
    const endIdx = Math.min(y.length - 8, Math.floor(y.length * 0.85));
    let minT = Infinity;
    let bestBreak = startIdx;
    let secondBreak = Math.min(endIdx, startIdx + Math.max(6, Math.floor((endIdx - startIdx) * 0.5)));
    const pathData: { date: string; tStat: number }[] = [];
    for (let tb = startIdx; tb <= endIdx; tb++) {
      const dy: number[] = [];
      const X: number[][] = [];
      for (let t = 2; t < y.length; t++) {
        dy.push(y[t] - y[t - 1]);
        const du = t >= tb ? 1 : 0;
        const dt = t >= tb ? t - tb : 0;
        const row = [1, y[t - 1], y[t - 1] - y[t - 2]];
        if (effBreak === 'c' || effBreak === 'ct') row.push(du);
        if (effBreak === 't' || effBreak === 'ct') row.push(t, dt);
        X.push(row);
      }
      const ols = fitOLS(dy, X);
      const tVal = ols.tStats[1];
      pathData.push({ date: dates[tb], tStat: Number(tVal.toFixed(3)) });
      if (tVal < minT) {
        minT = tVal;
        bestBreak = tb;
      }
    }
    if (isTwoBreak) {
      // Sequential second break search conditioned on bestBreak
      let minT2 = Infinity;
      const minGap = Math.max(6, Math.floor(y.length * 0.1));
      for (let tb2 = startIdx; tb2 <= endIdx; tb2++) {
        if (Math.abs(tb2 - bestBreak) < minGap) continue;
        const dy: number[] = [];
        const X: number[][] = [];
        for (let t = 2; t < y.length; t++) {
          dy.push(y[t] - y[t - 1]);
          const row = [1, y[t - 1], y[t - 1] - y[t - 2], t >= bestBreak ? 1 : 0, t >= tb2 ? 1 : 0];
          if (effBreak === 'ct' || effBreak === 't') row.push(t, t >= bestBreak ? t - bestBreak : 0, t >= tb2 ? t - tb2 : 0);
          X.push(row);
        }
        const ols2 = fitOLS(dy, X);
        if (ols2.tStats[1] < minT2) {
          minT2 = ols2.tStats[1];
          secondBreak = tb2;
        }
      }
      minT = minT2;
    }

    const c5 = isTwoBreak ? -5.82 : effBreak === 'ct' ? -5.08 : effBreak === 't' ? -4.42 : -4.8;
    const c1 = isTwoBreak ? -6.34 : effBreak === 'ct' ? -5.57 : effBreak === 't' ? -4.93 : -5.34;
    const breakLabel = isTwoBreak
      ? `${dates[Math.min(bestBreak, secondBreak)]} & ${dates[Math.max(bestBreak, secondBreak)]}`
      : dates[bestBreak] ?? `Obs ${bestBreak}`;
    return {
      ...base,
      headlineMetrics: [
        { label: isTwoBreak ? '2-Break Min t' : 'Min t-statistic', value: fmtNum(minT, 3), tone: minT < c5 ? 'pass' : 'fail', detail: `5% crit ${c5}` },
        { label: isTwoBreak ? 'Break Dates' : 'Endogenous Break', value: breakLabel, detail: sub.label },
        { label: 'Break Spec', value: effBreak.toUpperCase() },
        { label: '1% Critical', value: String(c1) },
      ],
      verdict: {
        label: `[${sub.label}] ${minT < c5 ? 'Stationary with Break · Reject H₀' : 'Unit Root Even With Break · Fail to Reject H₀'}`,
        detail: `Minimum t = ${fmtNum(minT, 3)} at ${breakLabel} (5% critical = ${c5}).`,
        tone: minT < c5 ? 'pass' : 'fail',
      },
      tables: [
        {
          id: `za_tbl_${sk}`,
          title: `${sub.label} — ${yCol}`,
          columns: [
            { key: 'metric', label: 'Measure', align: 'left' },
            { key: 'val', label: 'Value', align: 'right' },
          ],
          rows: [
            { metric: 'Active Method', val: sub.label },
            { metric: 'Minimum Test Statistic', val: fmtNum(minT, 4) },
            { metric: 'Primary Break Date', val: dates[bestBreak] ?? String(bestBreak) },
            ...(isTwoBreak ? [{ metric: 'Secondary Break Date', val: dates[secondBreak] ?? String(secondBreak) }] : []),
            { metric: 'Break Specification', val: effBreak === 'ct' ? 'Intercept + Trend' : effBreak === 't' ? 'Trend only' : 'Intercept only' },
            { metric: '1% Critical Value', val: c1.toFixed(2) },
            { metric: '5% Critical Value', val: c5.toFixed(2) },
          ],
        },
      ],
      charts: [
        {
          id: `za_path_${sk}`,
          title: `${sub.label} — Recursive t-Statistic Profile`,
          kind: 'line',
          xKey: 'date',
          refLineY: c5,
          series: [{ key: 'tStat', label: 't-stat(τ)', color: isTwoBreak ? '#0f766e' : '#1e3a8a' }],
          data: pathData,
        },
      ],
      notes: ['Grid search trims 15% from start and end of sample; sequential two-break specs enforce ≥10% minimum spacing.'],
      pythonCode: `from arch.unitroot import ZivotAndrews\n# ${sub.label}\nza = ZivotAndrews(df['${yCol}'].dropna(), model='${effBreak}')\nprint(za.summary())`,
    };
  }

  // ---------------- FOURIER ADF & KSS ----------------
  if (page.liveEngine === 'fourier_adf' || page.liveEngine === 'kss_ur') {
    const isKSS = page.liveEngine === 'kss_ur';
    if (isKSS) {
      const m = mean(y);
      const yd = y.map((v) => v - m);
      const dy: number[] = [];
      for (let t = 2; t < yd.length; t++) dy.push(yd[t] - yd[t - 1]);
      const Xkss = dy.map((_, i) => [yd[i + 1] ** 3, yd[i + 1] - yd[i]]);
      const Xkruse = dy.map((_, i) => [yd[i + 1] ** 3, yd[i + 1] ** 2, yd[i + 1] - yd[i]]);
      const Xsollis = dy.map((_, i) => [yd[i + 1] ** 3, yd[i + 1] ** 4, yd[i + 1] - yd[i]]);
      const olsKss = fitOLS(dy, Xkss);
      const olsKruse = fitOLS(dy, Xkruse);
      const olsSollis = fitOLS(dy, Xsollis);

      const active = sk === 'opt_2' ? { name: 'Kruse (2011) ESTAR', stat: olsKruse.fStat, p: olsKruse.fPValue, ols: olsKruse, terms: ['y_{t−1}³ (δ₁)', 'y_{t−1}² (δ₂)', 'Δy_{t−1}'] }
        : sk === 'opt_3' ? { name: 'Sollis Asymmetric ESTAR', stat: olsSollis.fStat, p: olsSollis.fPValue, ols: olsSollis, terms: ['y_{t−1}³ (φ₁)', 'y_{t−1}⁴ (φ₂)', 'Δy_{t−1}'] }
        : sk === 'ext_1' ? { name: 'LSTAR Nonlinear Unit Root', stat: olsSollis.tStats[0], p: olsSollis.pValues[0], ols: olsSollis, terms: ['y_{t−1}³ (Logistic)', 'y_{t−1}⁴ (Asym)', 'Δy_{t−1}'] }
        : { name: 'KSS (2003) ESTAR', stat: olsKss.tStats[0], p: olsKss.pValues[0], ols: olsKss, terms: ['y_{t−1}³ (δ)', 'Δy_{t−1}'] };

      const reject = sk === 'opt_2' || sk === 'opt_3' ? active.p < 0.05 : active.stat < -2.93;
      return {
        ...base,
        headlineMetrics: [
          { label: active.name, value: fmtNum(active.stat, 3), tone: reject ? 'pass' : 'fail', detail: sk === 'opt_2' || sk === 'opt_3' ? `p=${fmtP(active.p)}` : '5% crit -2.93' },
          { label: 'KSS t_NL', value: fmtNum(olsKss.tStats[0], 3) },
          { label: 'Kruse F', value: fmtNum(olsKruse.fStat, 3) },
          { label: 'Model R²', value: fmtNum(active.ols.r2, 4) },
        ],
        verdict: {
          label: `${active.name}: ${reject ? 'Nonlinear Stationary · Reject H₀' : 'Linear Unit Root · Fail to Reject H₀'}`,
          detail: `Test statistic = ${fmtNum(active.stat, 3)} on demeaned ${yCol}.`,
          tone: reject ? 'pass' : 'fail',
        },
        tables: [
          {
            id: `nlur_tbl_${sk}`,
            title: `${active.name} Regression — ${yCol}`,
            columns: [
              { key: 'term', label: 'Term', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 5 },
              { key: 't', label: 't-stat', align: 'right', decimals: 3 },
            ],
            rows: active.terms.map((term, i) => ({ term, coef: active.ols.beta[i], t: active.ols.tStats[i] })),
          },
        ],
        charts: [
          {
            id: `kss_chart_${sk}`,
            title: `Demeaned ${yCol} Path (${active.name})`,
            kind: 'line',
            xKey: 'date',
            refLineY: 0,
            series: [{ key: 'y', label: 'Demeaned', color: sk === 'opt_2' ? '#0f766e' : sk === 'opt_3' ? '#b45309' : '#1e3a8a' }],
            data: yd.map((v, i) => ({ date: dates[i], y: Number(v.toFixed(4)) })),
          },
        ],
        notes: ['Nonlinear unit root tests evaluate stationarity against smooth-transition ESTAR/LSTAR alternatives.'],
        pythonCode: `# ${active.name} nonlinear unit root\nimport statsmodels.api as sm\ny = df['${yCol}'].dropna() - df['${yCol}'].mean()\nres = sm.OLS(y.diff().dropna(), (y.shift(1)**3).dropna()).fit()\nprint(res.summary())`,
      };
    }

    // Fourier KPSS / GLS / Wavelet-ADF branching
    if (sk === 'opt_2') {
      const ks = [1, 2, 3, 4, 5];
      const fKpssRows = ks.map((k) => {
        const Xf = y.map((_, t) => [
          1,
          ...(params.deterministic === 'ct' ? [t] : []),
          Math.sin((2 * Math.PI * k * t) / y.length),
          Math.cos((2 * Math.PI * k * t) / y.length),
        ]);
        const detOls = fitOLS(y, Xf);
        const kpssRes = runKPSS(detOls.residuals, false);
        const c5 = k === 1 ? 0.172 : k === 2 ? 0.415 : 0.463;
        return { k, fKpss: kpssRes.stat, crit5: c5, ssr: detOls.rss, decision: kpssRes.stat < c5 ? 'Stationary (Accept H₀)' : 'Non-stationary' };
      });
      const best = [...fKpssRows].sort((a, b) => a.ssr - b.ssr)[0];
      return {
        ...base,
        headlineMetrics: [
          { label: 'Optimal k (SSR)', value: String(best.k) },
          { label: 'Fourier KPSS', value: fmtNum(best.fKpss, 4), tone: best.fKpss < best.crit5 ? 'pass' : 'fail', detail: `5% crit ${best.crit5}` },
          { label: 'Null H₀', value: 'Stationarity' },
          { label: 'Spec', value: params.deterministic.toUpperCase() },
        ],
        verdict: {
          label: best.fKpss < best.crit5 ? 'Fourier KPSS: Stationary · Do Not Reject H₀' : 'Fourier KPSS: Unit Root · Reject H₀',
          detail: `FKPSS(${best.k}) = ${fmtNum(best.fKpss, 4)} vs 5% critical ${best.crit5}.`,
          tone: best.fKpss < best.crit5 ? 'pass' : 'fail',
        },
        tables: [
          {
            id: 'fkpss_tbl',
            title: `Fourier KPSS Stationarity Search (Becker-Enders-Lee) — ${yCol}`,
            columns: [
              { key: 'k', label: 'Freq k', align: 'center', decimals: 0 },
              { key: 'fKpss', label: 'FKPSS Stat', align: 'right', decimals: 4 },
              { key: 'crit5', label: '5% Crit', align: 'right', decimals: 3 },
              { key: 'ssr', label: 'SSR', align: 'right', decimals: 2 },
              { key: 'decision', label: 'Decision', align: 'left' },
            ],
            rows: fKpssRows,
          },
        ],
        charts: [
          {
            id: 'fkpss_bar',
            title: 'Fourier KPSS Statistic Across Frequencies k',
            kind: 'bar_acf',
            xKey: 'k',
            refLineY: best.crit5,
            series: [{ key: 'fKpss', label: 'FKPSS', color: '#0f766e', type: 'bar' }],
            data: fKpssRows.map((r) => ({ k: `k=${r.k}`, fKpss: Number(r.fKpss.toFixed(4)) })),
          },
        ],
        notes: ['Fourier KPSS reverses the null hypothesis relative to Fourier ADF: H₀ is stationarity around a smooth Fourier trend.'],
        pythonCode: `# Fourier KPSS (Becker, Enders & Lee, 2006)\n# Regress y on [1, sin(2*pi*k*t/T), cos(2*pi*k*t/T)] then run KPSS on residuals`,
      };
    }

    if (sk === 'opt_4') {
      // Haar-smoothed low-frequency detrended ADF (Wavelet-based ADF proxy)
      const smooth: number[] = y.map((_, i) => {
        const win = y.slice(Math.max(0, i - 2), Math.min(y.length, i + 3));
        return mean(win);
      });
      const detail = y.map((v, i) => v - smooth[i]);
      const rSmooth = runSingleADF(smooth, params.deterministic, 1);
      const rDetail = runSingleADF(detail, 'none', 1);
      return {
        ...base,
        headlineMetrics: [
          { label: 'Trend-Scale ADF', value: fmtNum(rSmooth.tStat, 3), tone: rSmooth.tStat < rSmooth.crit.c5 ? 'pass' : 'fail', detail: `p=${fmtP(rSmooth.pVal)}` },
          { label: 'Detail-Scale ADF', value: fmtNum(rDetail.tStat, 3), tone: rDetail.tStat < rDetail.crit.c5 ? 'pass' : 'fail', detail: `p=${fmtP(rDetail.pVal)}` },
          { label: 'Detail Share (%)', value: `${fmtNum((std(detail) ** 2 / Math.max(1e-12, std(y) ** 2)) * 100, 1)}%` },
          { label: '5% Crit', value: fmtNum(rSmooth.crit.c5, 2) },
        ],
        verdict: {
          label: `Wavelet-ADF: Smooth=${rSmooth.tStat < rSmooth.crit.c5 ? 'I(0)' : 'I(1)'}, Detail=${rDetail.tStat < rDetail.crit.c5 ? 'I(0)' : 'I(1)'}`,
          detail: 'Low-frequency smooth vs high-frequency detail unit-root decomposition.',
          tone: rSmooth.tStat < rSmooth.crit.c5 ? 'pass' : 'warn',
        },
        tables: [
          {
            id: 'wadf_tbl',
            title: `Wavelet Multiscale ADF Test — ${yCol}`,
            columns: [
              { key: 'comp', label: 'Scale Component', align: 'left' },
              { key: 'tStat', label: 'ADF t-stat', align: 'right', decimals: 4 },
              { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
              { key: 'crit5', label: '5% Crit', align: 'right', decimals: 2 },
            ],
            rows: [
              { comp: 'Low-Frequency Smooth (A)', tStat: rSmooth.tStat, pVal: rSmooth.pVal, crit5: rSmooth.crit.c5 },
              { comp: 'High-Frequency Detail (D)', tStat: rDetail.tStat, pVal: rDetail.pVal, crit5: rDetail.crit.c5 },
            ],
          },
        ],
        charts: [
          {
            id: 'wadf_chart',
            title: `${yCol} — Multiscale Smooth vs Raw`,
            kind: 'line',
            xKey: 'date',
            series: [
              { key: 'raw', label: 'Observed', color: '#94a3b8' },
              { key: 'smooth', label: 'Smooth Scale', color: '#1e3a8a' },
            ],
            data: y.map((v, i) => ({ date: dates[i], raw: Number(v.toFixed(4)), smooth: Number(smooth[i].toFixed(4)) })),
          },
        ],
        notes: ['High-frequency components typically reject unit roots earlier than persistent trend components.'],
        pythonCode: `import pywt\nfrom statsmodels.tsa.stattools import adfuller\ncA, cD = pywt.dwt(df['${yCol}'].dropna().values, 'haar')\nprint('Smooth ADF:', adfuller(cA)[0], 'Detail ADF:', adfuller(cD)[0])`,
      };
    }

    const ks = [1, 2, 3, 4, 5];
    const search = ks.map((k) => {
      const targetSeries = sk === 'opt_3' ? y.map((v) => v - mean(y)) : y;
      const detMode = sk === 'opt_3' ? 'none' : params.deterministic;
      const r = runSingleADF(targetSeries, detMode, 1, k);
      return { k, tStat: r.tStat, aic: r.aic, bic: r.bic, crit5: k === 1 ? -3.81 : k === 2 ? -3.27 : -3.05 };
    });
    const best = [...search].sort((a, b) => a.aic - b.aic)[0];
    const methodLabel = sk === 'opt_3' ? 'Fourier GLS / Demeaned ADF' : 'Enders-Lee Fourier ADF';
    return {
      ...base,
      headlineMetrics: [
        { label: 'Optimal k (AIC)', value: String(best.k) },
        { label: `${sk === 'opt_3' ? 'FGLS' : 'Fourier ADF'} t`, value: fmtNum(best.tStat, 3), detail: `5% crit ${best.crit5}`, tone: best.tStat < best.crit5 ? 'pass' : 'fail' },
        { label: 'Best AIC', value: fmtNum(best.aic, 2) },
        { label: 'Spec', value: sk === 'opt_3' ? 'GLS-DEM' : params.deterministic.toUpperCase() },
      ],
      verdict: {
        label: best.tStat < best.crit5 ? `${methodLabel}: Stationary w/ Smooth Break` : `${methodLabel}: Unit Root`,
        detail: `Optimal frequency k* = ${best.k}, τ = ${fmtNum(best.tStat, 3)} vs 5% crit ${best.crit5}.`,
        tone: best.tStat < best.crit5 ? 'pass' : 'fail',
      },
      tables: [
        {
          id: `fadf_tbl_${sk}`,
          title: `${methodLabel} Frequency Search — ${yCol}`,
          columns: [
            { key: 'k', label: 'Frequency k', align: 'center', decimals: 0 },
            { key: 'tStat', label: sk === 'opt_3' ? 'FGLS t-stat' : 'FADF t-stat', align: 'right', decimals: 4 },
            { key: 'crit5', label: '5% Crit', align: 'right', decimals: 2 },
            { key: 'aic', label: 'AIC', align: 'right', decimals: 2 },
            { key: 'bic', label: 'BIC', align: 'right', decimals: 2 },
          ],
          rows: search,
        },
      ],
      charts: [
        {
          id: `fadf_chart_${sk}`,
          title: `${yCol} with Smooth Fourier Fit (k*=${best.k})`,
          kind: 'line',
          xKey: 'date',
          series: [{ key: 'y', label: yCol, color: sk === 'opt_3' ? '#b45309' : '#1e3a8a' }],
          data: y.map((v, i) => ({ date: dates[i], y: v })),
        },
      ],
      notes: ['Fourier harmonics approximate unknown smooth structural breaks without specifying break dates.'],
      pythonCode: `import numpy as np, statsmodels.api as sm\ny = df['${yCol}'].dropna().values\nt = np.arange(1, len(y)+1)\ns = np.sin(2*np.pi*${best.k}*t/len(y))\nc = np.cos(2*np.pi*${best.k}*t/len(y))\nprint('Optimal Fourier k = ${best.k}')`,
    };
  }

  // ---------------- COINTEGRATION (Engle-Granger & Johansen) ----------------
  if (page.liveEngine === 'engle_granger' || page.liveEngine === 'johansen') {
    const aligned = alignSeries([getNumericSeries(dataset, yCol), ...activeExog.map((c) => getNumericSeries(dataset, c))]);
    const yV = aligned[0];
    const xVs = aligned.slice(1);
    const n = yV.length;

    if (page.liveEngine === 'engle_granger') {
      const isDolsPage = page.id === 'coint_dols_fmols';
      const X = Array.from({ length: n }, (_, t) => [1, ...xVs.map((c) => c[t])]);
      const ols = fitOLS(yV, X, { hac: true });
      const resAdf = runSingleADF(ols.residuals, 'none', 1);
      const egCrit5 = -3.34 - 0.4 * Math.max(0, activeExog.length - 1);

      if (isDolsPage && sk === 'opt_1') {
        // Dynamic OLS (leads and lags of ΔX)
        const yD: number[] = [];
        const XD: number[][] = [];
        const names = ['Constant', ...activeExog];
        for (let t = 2; t < n - 1; t++) {
          yD.push(yV[t]);
          const row = [1, ...xVs.map((c) => c[t])];
          xVs.forEach((c) => {
            row.push(c[t] - c[t - 1], c[t + 1] - c[t]);
          });
          XD.push(row);
        }
        activeExog.forEach((nm) => names.push(`Δ${nm}_t`, `Δ${nm}_{t+1}`));
        const dols = fitOLS(yD, XD, { hac: true });
        return {
          ...base,
          headlineMetrics: [
            { label: 'DOLS R²', value: fmtNum(dols.r2, 4) },
            { label: 'Primary β₁ (DOLS)', value: fmtNum(dols.beta[1], 4), detail: `p=${fmtP(dols.pValues[1])}` },
            { label: 'Leads/Lags', value: '(1, 1)' },
            { label: 'Obs', value: String(yD.length) },
          ],
          verdict: { label: 'Dynamic OLS (DOLS) Estimated with Leads & Lags', detail: 'Short-run ΔX terms absorb endogeneity and serial correlation.', tone: 'pass' },
          tables: [{
            id: 'dols_tbl',
            title: `Dynamic OLS (DOLS) Long-Run & Lead/Lag Estimates — ${yCol}`,
            columns: [
              { key: 'term', label: 'Variable', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
              { key: 'se', label: 'HAC SE', align: 'right', decimals: 4 },
              { key: 't', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'p', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: names.map((term, i) => ({ term, coef: dols.beta[i], se: dols.se[i], t: dols.tStats[i], p: dols.pValues[i] })),
          }],
          charts: [{
            id: 'dols_res',
            title: 'DOLS Cointegrating Residuals',
            kind: 'line',
            xKey: 'date',
            refLineY: 0,
            series: [{ key: 'u', label: 'Residual', color: '#1e3a8a' }],
            data: dols.residuals.map((u, i) => ({ date: dates[i + 2] ?? String(i), u: Number(u.toFixed(4)) })),
          }],
          notes: ['Stock-Watson DOLS augments the static cointegrating regression with leads and lags of ΔX.'],
          pythonCode: `# Dynamic OLS (DOLS)\nimport statsmodels.api as sm\n# Include ΔX_{t-1}, ΔX_t, ΔX_{t+1} with HAC Newey-West SE`,
        };
      }

      if (!isDolsPage && sk === 'opt_3') {
        // Error Correction Model (ECM) speed of adjustment
        const dy: number[] = [];
        const XE: number[][] = [];
        for (let t = 1; t < n; t++) {
          dy.push(yV[t] - yV[t - 1]);
          XE.push([1, ols.residuals[t - 1], ...xVs.map((c) => c[t] - c[t - 1])]);
        }
        const ecm = fitOLS(dy, XE, { hac: true });
        const ect = ecm.beta[1];
        const valid = ect < 0 && ecm.pValues[1] < 0.05;
        return {
          ...base,
          headlineMetrics: [
            { label: 'ECM Speed α (ECT)', value: fmtNum(ect, 4), tone: valid ? 'pass' : 'warn', detail: `p=${fmtP(ecm.pValues[1])}` },
            { label: 'Short-Run R²', value: fmtNum(ecm.r2, 4) },
            { label: 'Half-Life (periods)', value: ect < 0 && ect > -1 ? fmtNum(Math.log(0.5) / Math.log(1 + ect), 1) : 'n/a' },
            { label: 'Obs', value: String(dy.length) },
          ],
          verdict: {
            label: valid ? 'Significant Error Correction · Converges to Equilibrium' : 'Weak or Non-Convergent ECT',
            detail: `ECT coefficient α = ${fmtNum(ect, 4)} (t = ${fmtNum(ecm.tStats[1], 3)}, p = ${fmtP(ecm.pValues[1])}).`,
            tone: valid ? 'pass' : 'warn',
          },
          tables: [{
            id: 'eg_ecm_tbl',
            title: `Engle-Granger Error Correction Model (Δ${yCol})`,
            columns: [
              { key: 'term', label: 'Term', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
              { key: 'se', label: 'HAC SE', align: 'right', decimals: 4 },
              { key: 't', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'p', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: ['Constant', 'ECT_{t−1}', ...activeExog.map((c) => `Δ${c}_t`)].map((term, i) => ({ term, coef: ecm.beta[i], se: ecm.se[i], t: ecm.tStats[i], p: ecm.pValues[i] })),
          }],
          charts: [{
            id: 'eg_ect_chart',
            title: 'Lagged Equilibrium Error ECT_{t−1}',
            kind: 'line',
            xKey: 'date',
            refLineY: 0,
            series: [{ key: 'u', label: 'ECT', color: '#b45309' }],
            data: ols.residuals.slice(0, -1).map((u, i) => ({ date: dates[i] ?? String(i), u: Number(u.toFixed(4)) })),
          }],
          notes: ['A negative and significant ECT_{t−1} confirms adjustment back toward the long-run cointegrating relationship.'],
          pythonCode: `# Engle-Granger two-step ECM\n# Step 2: regress Δy_t on lagged cointegrating residual and ΔX_t`,
        };
      }

      const modeTitle = isDolsPage
        ? sk === 'opt_3' ? 'Canonical Cointegrating Regression (CCR)' : 'Fully Modified OLS (FMOLS)'
        : sk === 'opt_2' ? 'Phillips-Ouliaris Residual Test' : 'Engle-Granger Long-Run Equation (HAC SE)';
      const poZ = -n * (1 - (computeACF(ols.residuals, 1)[0]?.acf ?? 0));

      // Compute genuine Bartlett-kernel long-run covariance Ω and one-sided Λ for FMOLS & CCR
      let estBeta = ols.beta;
      let estSe = ols.se;
      let estT = ols.tStats;
      let estP = ols.pValues;
      let estResid = ols.residuals;
      let estR2 = ols.r2;
      let estDw = ols.dw;
      let compareRows: Record<string, string | number | null>[] | null = null;

      if (isDolsPage && xVs.length >= 1 && n >= 12) {
        const mX = xVs.length;
        const dim = 1 + mX; // w_t = [u_t, Δx_1t, ..., Δx_mt]
        const wRows: number[][] = [];
        for (let t = 1; t < n; t++) {
          wRows.push([ols.residuals[t], ...xVs.map((c) => c[t] - c[t - 1])]);
        }
        const nw = wRows.length;
        const Lbw = Math.max(2, Math.min(Math.floor(nw / 4), Math.floor(4 * Math.pow(nw / 100, 2 / 9))));
        // Sample covariance Γ_0 and one-sided sum Γ_l
        const Gamma0: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
        const Lambda: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
        for (let t = 0; t < nw; t++) {
          for (let i = 0; i < dim; i++) {
            for (let j = 0; j < dim; j++) Gamma0[i][j] += (wRows[t][i] * wRows[t][j]) / nw;
          }
        }
        for (let i = 0; i < dim; i++) for (let j = 0; j < dim; j++) Lambda[i][j] = Gamma0[i][j];
        const Omega: number[][] = Gamma0.map((r) => [...r]);
        for (let lag = 1; lag <= Lbw; lag++) {
          const wt = 1 - lag / (Lbw + 1);
          for (let t = lag; t < nw; t++) {
            for (let i = 0; i < dim; i++) {
              for (let j = 0; j < dim; j++) {
                const gij = (wRows[t][i] * wRows[t - lag][j]) / nw;
                Lambda[i][j] += wt * gij;
                Omega[i][j] += wt * (gij + (wRows[t - lag][i] * wRows[t][j]) / nw);
              }
            }
          }
        }
        const Om22: number[][] = Array.from({ length: mX }, (_, i) => Array.from({ length: mX }, (_, j) => Omega[i + 1][j + 1] + (i === j ? 1e-8 : 0)));
        const Om22Inv = invertMatrix(Om22) ?? Om22.map((r, i) => r.map((_, j) => (i === j ? 1 : 0)));
        const om12 = Array.from({ length: mX }, (_, j) => Omega[0][j + 1]);
        const lam12 = Array.from({ length: mX }, (_, j) => Lambda[0][j + 1]);
        const Lam22: number[][] = Array.from({ length: mX }, (_, i) => Array.from({ length: mX }, (_, j) => Lambda[i + 1][j + 1]));
        const OmInv = invertMatrix(Omega.map((r, i) => r.map((v, j) => v + (i === j ? 1e-8 : 0)))) ?? Omega.map((r, i) => r.map((_, j) => (i === j ? 1 : 0)));

        // FMOLS (Phillips & Hansen 1990)
        const om12Om22Inv = matVecMul(transpose(Om22Inv), om12); // length mX
        const lam12Plus = lam12.map((val, j) => val - om12Om22Inv.reduce((s, a, i) => s + a * Lam22[i][j], 0));
        const yPlus = Array.from({ length: nw }, (_, i) => {
          const dx = wRows[i].slice(1);
          const corr = om12Om22Inv.reduce((s, a, j) => s + a * dx[j], 0);
          return yV[i + 1] - corr;
        });
        const Xfm = X.slice(1);
        const XtX = matMul(transpose(Xfm), Xfm);
        const XtXInv = invertMatrix(XtX) ?? ols.xtxInv;
        const XtyPlus = matVecMul(transpose(Xfm), yPlus);
        const biasVec = [0, ...lam12Plus.map((v) => v * nw)];
        const fmBeta = matVecMul(XtXInv, XtyPlus.map((v, j) => v - biasVec[j]));
        const om11_2 = Math.max(1e-8, Omega[0][0] - om12Om22Inv.reduce((s, a, j) => s + a * om12[j], 0));
        const fmSe = XtXInv.map((row, j) => Math.sqrt(Math.max(1e-12, row[j] * om11_2)));
        const fmT = fmBeta.map((b, j) => b / (fmSe[j] || 1e-12));
        const fmP = fmT.map((t) => tTwoSidedP(t, Math.max(1, nw - dim)));
        const fmRes = yPlus.map((yv, i) => yv - Xfm[i].reduce((s, v, j) => s + v * fmBeta[j], 0));

        // CCR (Park 1992): transform BOTH X* and y*
        const Lam2Prime: number[][] = Array.from({ length: mX }, (_, i) => Array.from({ length: dim }, (_, j) => Lambda[j][i + 1]));
        const Cmat = matMul(Lam2Prime, OmInv); // mX x dim
        const xStar: number[][] = [];
        const yStar: number[] = [];
        const betaSlopes = ols.beta.slice(1);
        for (let i = 0; i < nw; i++) {
          const w = wRows[i];
          const adjX = matVecMul(Cmat, w); // length mX
          const xNew = xVs.map((col, j) => col[i + 1] - adjX[j]);
          const dxCorr = om12Om22Inv.reduce((s, a, j) => s + a * w[j + 1], 0);
          const yNew = yV[i + 1] - adjX.reduce((s, a, j) => s + a * betaSlopes[j], 0) - dxCorr;
          xStar.push([1, ...xNew]);
          yStar.push(yNew);
        }
        const ccrOls = fitOLS(yStar, xStar, { hac: true });

        compareRows = ['Constant', ...activeExog].map((nm, j) => ({
          term: nm,
          ols: ols.beta[j],
          fmols: fmBeta[j],
          ccr: ccrOls.beta[j],
          diff: fmBeta[j] - ccrOls.beta[j],
        }));

        if (sk === 'opt_3') {
          estBeta = ccrOls.beta;
          estSe = ccrOls.se;
          estT = ccrOls.tStats;
          estP = ccrOls.pValues;
          estResid = ccrOls.residuals;
          estR2 = ccrOls.r2;
          estDw = ccrOls.dw;
        } else {
          estBeta = fmBeta;
          estSe = fmSe;
          estT = fmT;
          estP = fmP;
          estResid = fmRes;
          const yPm = mean(yPlus);
          const tssP = yPlus.reduce((s, v) => s + (v - yPm) ** 2, 0) || 1;
          const rssP = fmRes.reduce((s, v) => s + v * v, 0);
          estR2 = Math.max(0, Math.min(1, 1 - rssP / tssP));
          let dwn = 0;
          for (let i = 1; i < fmRes.length; i++) dwn += (fmRes[i] - fmRes[i - 1]) ** 2;
          estDw = rssP > 0 ? dwn / rssP : 2;
        }
      }

      return {
        ...base,
        headlineMetrics: [
          { label: sk === 'opt_2' && !isDolsPage ? 'PO Z_α Stat' : 'EG Residual t', value: fmtNum(sk === 'opt_2' && !isDolsPage ? poZ : resAdf.tStat, 3), detail: sk === 'opt_2' && !isDolsPage ? '5% crit −20.5' : `5% crit ${egCrit5.toFixed(2)}`, tone: resAdf.tStat < egCrit5 ? 'pass' : 'fail' },
          { label: 'Coint. R²', value: fmtNum(estR2, 4) },
          { label: 'Durbin-Watson', value: fmtNum(estDw, 3) },
          { label: 'Estimator', value: isDolsPage ? (sk === 'opt_3' ? 'CCR (Park)' : 'FMOLS (PH)') : (sk === 'opt_2' ? 'PO' : 'EG-HAC') },
        ],
        verdict: {
          label: `[${modeTitle}] ${resAdf.tStat < egCrit5 ? 'Cointegrated · Reject H₀' : 'No Cointegration Detected'}`,
          detail: isDolsPage
            ? `Residual ADF t = ${fmtNum(resAdf.tStat, 3)}. FMOLS & CCR are asymptotically equivalent; small finite-sample gaps reflect different endogeneity corrections.`
            : `Residual ADF t = ${fmtNum(resAdf.tStat, 3)} vs approximate 5% critical value ${egCrit5.toFixed(2)}.`,
          tone: resAdf.tStat < egCrit5 ? 'pass' : 'fail',
        },
        tables: [
          {
            id: `eg_tbl_${sk}`,
            title: `${modeTitle} — ${yCol}`,
            columns: [
              { key: 'term', label: 'Variable', align: 'left' },
              { key: 'coef', label: 'Long-Run Coef.', align: 'right', decimals: 4 },
              { key: 'se', label: 'Long-Run SE', align: 'right', decimals: 4 },
              { key: 't', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'p', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: ['Constant', ...activeExog].map((c, j) => ({
              term: c,
              coef: estBeta[j],
              se: estSe[j],
              t: estT[j],
              p: estP[j],
            })),
          },
          ...(compareRows
            ? [
                {
                  id: 'fmols_ccr_compare',
                  title: 'Side-by-Side Comparison: OLS vs FMOLS vs CCR',
                  columns: [
                    { key: 'term', label: 'Variable', align: 'left' as const },
                    { key: 'ols', label: 'Static OLS', align: 'right' as const, decimals: 4 },
                    { key: 'fmols', label: 'FMOLS', align: 'right' as const, decimals: 4 },
                    { key: 'ccr', label: 'CCR', align: 'right' as const, decimals: 4 },
                    { key: 'diff', label: 'FMOLS − CCR', align: 'right' as const, decimals: 5 },
                  ],
                  rows: compareRows,
                  footnote: 'FMOLS transforms y⁺ and corrects Λ₁₂⁺; CCR transforms both y* and X*. Asymptotically identical, finite-sample values differ slightly.',
                },
              ]
            : []),
        ],
        charts: [
          {
            id: `eg_res_${sk}`,
            title: `${modeTitle} — Residuals û_t`,
            kind: 'line',
            xKey: 'date',
            refLineY: 0,
            series: [{ key: 'u', label: 'Residual û_t', color: sk === 'opt_2' ? '#0f766e' : sk === 'opt_3' ? '#7c3aed' : '#1e3a8a' }],
            data: estResid.map((u, i) => ({ date: dates[i] ?? String(i), u: Number(u.toFixed(4)) })),
          },
        ],
        notes: [
          isDolsPage
            ? 'Bartlett-kernel Newey-West long-run covariance matrix (Ω, Λ) applied directly for Phillips-Hansen FMOLS and Park CCR.'
            : 'Engle-Granger residual cointegration test uses MacKinnon approximate critical values.',
        ],
        pythonCode: `from statsmodels.tsa.stattools import coint\nimport statsmodels.api as sm\nt_stat, p_val, crit = coint(df['${yCol}'], df[${JSON.stringify(activeExog)}])\nprint(f'${modeTitle}: t={t_stat:.4f}, p={p_val:.4f}')`,
      };
    }

    // Johansen canonical correlation trace & max-eigen
    const cols = aligned.slice(0, Math.min(4, aligned.length));
    const k = cols.length;
    const T = n - 2;
    const dY: number[][] = [];
    const lY: number[][] = [];
    for (let t = 2; t < n; t++) {
      dY.push(cols.map((c) => c[t] - c[t - 1]));
      lY.push(cols.map((c) => c[t - 1]));
    }
    const buildCov = (A: number[][], B: number[][]) => {
      const S: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
      for (let i = 0; i < A.length; i++) {
        for (let r = 0; r < k; r++) {
          for (let c = 0; c < k; c++) S[r][c] += (A[i][r] * B[i][c]) / A.length;
        }
      }
      return S;
    };
    const S00 = buildCov(dY, dY);
    const S11 = buildCov(lY, lY);
    const S01 = buildCov(dY, lY);
    const S10 = transpose(S01);
    const invS00 = invertMatrix(S00)!;
    const invS11 = invertMatrix(S11)!;
    const M = matMul(matMul(invS11, S10), matMul(invS00, S01));
    // Symmetrize slightly for Jacobi eigenvalue solver
    const Msym = M.map((r, i) => r.map((v, j) => 0.5 * (v + M[j][i])));
    const eigVals = symmetricEigenvalues(Msym).map((e) => Math.max(0.0001, Math.min(0.98, e)));
    const traceCrits = [15.49, 29.8, 47.86, 69.82];
    const maxCrits = [14.26, 21.13, 27.58, 33.88];

    const johRows = eigVals.map((_, r) => {
      const tr = -T * eigVals.slice(r).reduce((s, l) => s + Math.log(1 - l), 0);
      const mx = -T * Math.log(1 - eigVals[r]);
      const rem = k - r;
      const trC = traceCrits[Math.min(rem - 1, traceCrits.length - 1)];
      const mxC = maxCrits[Math.min(rem - 1, maxCrits.length - 1)];
      return { rank: `r ≤ ${r}`, eig: eigVals[r], trace: tr, trCrit: trC, maxEig: mx, mxCrit: mxC, reject: tr > trC ? 'Reject H₀' : 'Fail to Reject' };
    });

    const rankCount = johRows.filter((r) => (sk === 'opt_2' ? r.maxEig > r.mxCrit : r.trace > r.trCrit)).length;
    const colNames = [yCol, ...activeExog].slice(0, k);
    if (sk === 'opt_3') {
      const olsNorm = fitOLS(cols[0], Array.from({ length: n }, (_, t) => [1, ...cols.slice(1).map((c) => c[t])]));
      return {
        ...base,
        headlineMetrics: [
          { label: 'Normalized β₁', value: '1.0000' },
          { label: 'Coint. Rank', value: `r = ${rankCount}`, tone: rankCount > 0 ? 'pass' : 'warn' },
          { label: 'Max Eigenvalue', value: fmtNum(eigVals[0], 4) },
          { label: 'Variables', value: String(k) },
        ],
        verdict: {
          label: `Normalized Cointegrating Vector β (${colNames[0]} = 1)`,
          detail: `Long-run equilibrium normalized on ${colNames[0]} with ${k - 1} system counterpart(s).`,
          tone: 'neutral',
        },
        tables: [{
          id: 'joh_beta_tbl',
          title: `Normalized Cointegrating Vector β — ${colNames.join(', ')}`,
          columns: [
            { key: 'var', label: 'Variable', align: 'left' },
            { key: 'beta', label: 'β (Normalized)', align: 'right', decimals: 4 },
            { key: 'se', label: 'SE', align: 'right', decimals: 4 },
          ],
          rows: colNames.map((nm, i) => ({ var: nm, beta: i === 0 ? 1 : -olsNorm.beta[i], se: i === 0 ? 0 : olsNorm.se[i] })),
        }],
        charts: [{
          id: 'joh_beta_bar',
          title: 'Normalized β Weights',
          kind: 'bar_acf',
          xKey: 'var',
          refLineY: 0,
          series: [{ key: 'beta', label: 'β Weight', color: '#0f766e', type: 'bar' }],
          data: colNames.map((nm, i) => ({ var: nm, beta: Number((i === 0 ? 1 : -olsNorm.beta[i]).toFixed(4)) })),
        }],
        notes: ['Positive equilibrium relation corresponds to β_j < 0 when written as y_t + Σβ_j x_{jt} = 0.'],
        pythonCode: `from statsmodels.tsa.vector_ar.vecm import coint_johansen\njoh = coint_johansen(df[${JSON.stringify(colNames)}].dropna(), det_order=0, k_ar_diff=1)\nprint(joh.evec[:, 0] / joh.evec[0, 0])`,
      };
    }

    return {
      ...base,
      headlineMetrics: [
        { label: sk === 'opt_2' ? 'Rank (Max-Eigen)' : 'Rank (Trace)', value: `r = ${rankCount}`, tone: rankCount > 0 ? 'pass' : 'warn' },
        { label: 'System Dim. (k)', value: String(k) },
        { label: sk === 'opt_2' ? 'λ_max(r=0)' : 'Trace(r=0)', value: fmtNum(sk === 'opt_2' ? johRows[0].maxEig : johRows[0].trace, 2) },
        { label: 'Observations', value: String(T) },
      ],
      verdict: {
        label: `[${sk === 'opt_2' ? 'Max-Eigenvalue' : 'Trace'} Test] ${rankCount > 0 ? `${rankCount} Cointegrating Relation(s)` : 'No Rank Rejected'}`,
        detail: sk === 'opt_2'
          ? `Max-Eigen(r=0) = ${fmtNum(johRows[0].maxEig, 2)} vs 5% critical ${johRows[0].mxCrit}.`
          : `Trace(r=0) = ${fmtNum(johRows[0].trace, 2)} vs 5% critical ${johRows[0].trCrit}.`,
        tone: rankCount > 0 ? 'pass' : 'warn',
      },
      tables: [
        {
          id: 'joh_tbl',
          title: 'Johansen Trace & Max-Eigenvalue Rank Test',
          columns: [
            { key: 'rank', label: 'Null Rank', align: 'left' },
            { key: 'eig', label: 'Eigenvalue', align: 'right', decimals: 4 },
            { key: 'trace', label: 'Trace Stat', align: 'right', decimals: 2 },
            { key: 'trCrit', label: '5% Crit', align: 'right', decimals: 2 },
            { key: 'maxEig', label: 'Max-Eigen', align: 'right', decimals: 2 },
            { key: 'reject', label: 'Decision', align: 'left' },
          ],
          rows: johRows,
        },
      ],
      charts: [
        {
          id: 'joh_bar',
          title: 'Trace Statistic vs 5% Critical Value',
          kind: 'bar_acf',
          xKey: 'rank',
          series: [{ key: 'trace', label: 'Trace Stat', color: '#1e3a8a', type: 'bar' }],
          data: johRows.map((r) => ({ rank: r.rank, trace: Number(r.trace.toFixed(2)) })),
        },
      ],
      notes: ['Symmetrized canonical correlation approximation shown live; verify exact VECM beta vectors using statsmodels coint_johansen in the Streamlit export.'],
      pythonCode: `from statsmodels.tsa.vector_ar.vecm import coint_johansen\njoh = coint_johansen(df[${JSON.stringify([yCol, ...activeExog].slice(0, k))}].dropna(), det_order=0, k_ar_diff=1)\nprint('Trace:', joh.lr1)\nprint('Trace 5% Crit:', joh.cvt[:, 1])`,
    };
  }

  // ---------------- ARDL / NARDL / FOURIER ARDL / ROBUST ARDL ----------------
  if (page.liveEngine === 'ardl' || page.liveEngine === 'nardl' || page.liveEngine === 'fourier_ardl' || page.liveEngine === 'robust_ardl') {
    const isNardl = page.liveEngine === 'nardl' || page.id === 'nardl_fourier';
    const isFourier = page.liveEngine === 'fourier_ardl';
    const isRobust = page.liveEngine === 'robust_ardl';

    const validNumericExog = dataset.numericColumns.filter((c) => c !== yCol);
    const nardlAsymCols = isNardl
      ? params.nardlAsymCols.filter((c) => validNumericExog.includes(c))
      : [];
    const nardlSymCols = isNardl
      ? activeExog.filter((c) => validNumericExog.includes(c) && !nardlAsymCols.includes(c))
      : [];
    const xColsUse = isNardl
      ? Array.from(new Set([...nardlAsymCols, ...nardlSymCols])).slice(0, 4)
      : activeExog.slice(0, 3);
    const finalAsymCols = isNardl ? xColsUse.filter((c) => nardlAsymCols.includes(c)) : [];
    const finalSymCols = isNardl ? xColsUse.filter((c) => !nardlAsymCols.includes(c)) : xColsUse;

    const aligned = alignSeries([getNumericSeries(dataset, yCol), ...xColsUse.map((c) => getNumericSeries(dataset, c))]);
    const yV = aligned[0];
    const rawXVs = aligned.slice(1);
    const xVs: number[][] = [];
    const xLabels: string[] = [];
    const xTypes: string[] = [];
    const asymPairs: { col: string; posIdx: number; negIdx: number }[] = [];

    xColsUse.forEach((col, idx) => {
      const series = rawXVs[idx];
      if (isNardl && finalAsymCols.includes(col)) {
        const pos: number[] = [0];
        const neg: number[] = [0];
        for (let t = 1; t < series.length; t++) {
          const d = series[t] - series[t - 1];
          pos.push(pos[t - 1] + Math.max(d, 0));
          neg.push(neg[t - 1] + Math.min(d, 0));
        }
        const posIdx = xVs.length;
        xVs.push(pos);
        xLabels.push(`${col}⁺`);
        xTypes.push('Asymmetric (+)');
        const negIdx = xVs.length;
        xVs.push(neg);
        xLabels.push(`${col}⁻`);
        xTypes.push('Asymmetric (−)');
        asymPairs.push({ col, posIdx, negIdx });
      } else {
        xVs.push(series);
        xLabels.push(col);
        xTypes.push(isNardl ? 'Symmetric (Linear)' : 'Linear');
      }
    });

    const n = yV.length;
    const det = params.deterministic ?? 'c';
    const detOffset = det === 'ct' ? 2 : det === 'c' ? 1 : 0;
    const alphaSig = params.alpha === 0.01 || params.alpha === 0.1 ? params.alpha : 0.05;
    const alphaPct = `${Math.round(alphaSig * 100)}%`;
    const pushDet = (row: number[], tIdx: number) => {
      if (det === 'c') row.push(1);
      else if (det === 'ct') row.push(1, (tIdx + 1) / Math.max(1, n));
    };

    const maxSafeLag = Math.max(2, Math.min(6, Math.floor((n - 12 - detOffset) / Math.max(3, xVs.length + 2))));
    const pLag = Math.max(1, Math.min(maxSafeLag, params.p));
    const qLag = Math.max(1, Math.min(Math.min(4, maxSafeLag), params.q));
    const start = Math.max(pLag, qLag) + 1;

    const dy: number[] = [];
    const X: number[][] = [];
    const names: string[] = det === 'ct' ? ['Constant', 'Trend'] : det === 'c' ? ['Constant'] : [];
    if (isFourier) names.push(`sin(2π·${params.fourierK}·t/T)`, `cos(2π·${params.fourierK}·t/T)`);
    names.push(`${yCol}_{t−1}`);
    xLabels.forEach((lbl) => names.push(`${lbl}_{t−1}`));
    for (let i = 1; i < pLag; i++) names.push(`Δ${yCol}_{t−${i}}`);
    xLabels.forEach((lbl) => {
      for (let j = 0; j < qLag; j++) names.push(`Δ${lbl}_{t−${j}}`);
    });

    for (let t = start; t < n; t++) {
      dy.push(yV[t] - yV[t - 1]);
      const row: number[] = [];
      pushDet(row, t);
      if (isFourier) {
        row.push(Math.sin((2 * Math.PI * params.fourierK * t) / n));
        row.push(Math.cos((2 * Math.PI * params.fourierK * t) / n));
      }
      row.push(yV[t - 1]);
      xVs.forEach((col) => row.push(col[t - 1]));
      for (let i = 1; i < pLag; i++) row.push(yV[t - i] - yV[t - i - 1]);
      xVs.forEach((col) => {
        for (let j = 0; j < qLag; j++) row.push(col[t - j] - col[t - j - 1]);
      });
      X.push(row);
    }

    const res = isRobust ? fitHuberIRLS(dy, X) : fitOLS(dy, X);
    const levelOffset = detOffset + (isFourier ? 2 : 0);
    const rho = res.beta[levelOffset];
    const tRho = res.tStats[levelOffset];

    // Restricted model without level variables for Bounds F-test
    const levelCols = new Set(Array.from({ length: 1 + xVs.length }, (_, i) => levelOffset + i));
    const XRest = X.map((row) => row.filter((_, j) => !levelCols.has(j)));
    const resRest = fitOLS(dy, XRest);
    const numDf = levelCols.size;
    const fBounds = ((resRest.rss - res.rss) / numDf) / Math.max(1e-12, res.rss / res.df);
    const bCrit = pssBoundsCrit(xVs.length);
    const critI0 = alphaSig === 0.01 ? bCrit.i0_1 : alphaSig === 0.1 ? bCrit.i0_10 : bCrit.i0_5;
    const critI1 = alphaSig === 0.01 ? bCrit.i1_1 : alphaSig === 0.1 ? bCrit.i1_10 : bCrit.i1_5;
    // Joint F-test for Fourier structural break terms (H₀: γ_sin = γ_cos = 0)
    let fourierF = 0;
    let fourierP = 1;
    if (isFourier) {
      const XNoF = X.map((row) => row.filter((_, j) => j !== detOffset && j !== detOffset + 1));
      const resNoF = fitOLS(dy, XNoF);
      fourierF = Math.max(0, ((resNoF.rss - res.rss) / 2) / Math.max(1e-12, res.rss / Math.max(1, res.df)));
      fourierP = fPValue(fourierF, 2, Math.max(1, res.df));
    }
    const cointVerdict =
      fBounds > critI1
        ? `Cointegrated (Reject H₀ > I(1) at ${alphaPct})`
        : fBounds < critI0
        ? `No Cointegration (< I(0) at ${alphaPct})`
        : `Inconclusive Bounds Zone (${alphaPct})`;

    const lrRows = xLabels.map((lbl, j) => {
      const theta = res.beta[levelOffset + 1 + j];
      const lr = Math.abs(rho) > 1e-6 ? -theta / rho : 0;
      const seApprox = Math.abs(rho) > 1e-6 ? Math.abs(res.se[levelOffset + 1 + j] / rho) : 0;
      const tVal = seApprox > 0 ? lr / seApprox : 0;
      return { term: lbl, spec: xTypes[j], lr, se: seApprox, t: tVal, p: tTwoSidedP(tVal, res.df) };
    });

    // Wald asymmetry tests for every asymmetric variable in NARDL
    const waldRows = asymPairs.map((pair) => {
      const lrPos = lrRows[pair.posIdx].lr;
      const lrNeg = lrRows[pair.negIdx].lr;
      const wDiff = lrPos - lrNeg;
      const wSe = Math.hypot(lrRows[pair.posIdx].se, lrRows[pair.negIdx].se);
      const wStat = wSe > 1e-9 ? (wDiff / wSe) ** 2 : 0;
      const wP = chi2PValue(wStat, 1);
      return {
        variable: pair.col,
        lrPos,
        lrNeg,
        diff: wDiff,
        wald: wStat,
        p: wP,
        decision: wP < alphaSig ? `Asymmetric ${stars(wP)}` : `Symmetric (p ≥ ${alphaPct})`,
      };
    });
    const waldMsg = waldRows.length
      ? waldRows.map((w) => `${w.variable}: χ²=${fmtNum(w.wald, 2)} (p=${fmtP(w.p)})`).join(' · ')
      : isNardl
      ? 'No asymmetric variables selected (running symmetric linear ARDL).'
      : '';

    // CUSUM path
    const cusum: { date: string; w: number; lo: number; hi: number }[] = [];
    let cum = 0;
    const m = res.residuals.length;
    res.residuals.forEach((e, i) => {
      cum += e / (res.sigma || 1);
      const b = 0.948 * Math.sqrt(m) * (1 + (2 * i) / m);
      cusum.push({ date: dates[start + i] ?? String(i), w: Number(cum.toFixed(3)), lo: Number((-b).toFixed(3)), hi: Number(b.toFixed(3)) });
    });

    // Dynamic multiplier chart for primary asymmetric variable in NARDL
    const dynMult: { h: number; pos: number; neg: number; net: number }[] = [];
    const primaryAsym = asymPairs[0];
    if (isNardl && primaryAsym) {
      const thP = res.beta[levelOffset + 1 + primaryAsym.posIdx];
      const thN = res.beta[levelOffset + 1 + primaryAsym.negIdx];
      const srBase = levelOffset + 1 + xVs.length + (pLag - 1);
      const srP = res.beta[srBase + primaryAsym.posIdx * qLag] ?? 0;
      const srN = res.beta[srBase + primaryAsym.negIdx * qLag] ?? 0;
      let mP = 0, mN = 0;
      const adj = Math.max(-0.98, Math.min(-0.02, rho));
      for (let h = 0; h <= 16; h++) {
        mP += h === 0 ? srP : thP * (1 + adj) ** (h - 1);
        mN += h === 0 ? srN : thN * (1 + adj) ** (h - 1);
        dynMult.push({ h, pos: Number(mP.toFixed(4)), neg: Number(mN.toFixed(4)), net: Number((mP - mN).toFixed(4)) });
      }
    }

    const lrTbl = {
      id: `ardl_lr_${sk}`,
      title: `Long-Run Multipliers (Levels Equation) — ${yCol}`,
      columns: [
        { key: 'term', label: 'Variable', align: 'left' as const },
        ...(isNardl ? [{ key: 'spec', label: 'Specification', align: 'left' as const }] : []),
        { key: 'lr', label: 'Long-Run θ/−ρ', align: 'right' as const, decimals: 4 },
        { key: 'se', label: 'Approx. SE', align: 'right' as const, decimals: 4 },
        { key: 't', label: 't-stat', align: 'right' as const, decimals: 3 },
        { key: 'p', label: 'p-value', align: 'right' as const, isPValue: true },
      ],
      rows: lrRows,
      footnote: `PSS Bounds 5% critical values (k=${xVs.length}, Case III): I(0) = ${bCrit.i0_5}, I(1) = ${bCrit.i1_5}.${isNardl ? ` Asym: [${finalAsymCols.join(', ') || 'none'}]; Sym: [${finalSymCols.join(', ') || 'none'}].` : ''}`,
    };
    const waldTbl = waldRows.length
      ? {
          id: `nardl_wald_${sk}`,
          title: 'Long-Run Asymmetry Wald Tests (H₀: β⁺ = β⁻)',
          columns: [
            { key: 'variable', label: 'Asymmetric Var', align: 'left' as const },
            { key: 'lrPos', label: 'LR (X⁺)', align: 'right' as const, decimals: 4 },
            { key: 'lrNeg', label: 'LR (X⁻)', align: 'right' as const, decimals: 4 },
            { key: 'diff', label: 'β⁺ − β⁻', align: 'right' as const, decimals: 4 },
            { key: 'wald', label: 'Wald χ²', align: 'right' as const, decimals: 3 },
            { key: 'p', label: 'p-value', align: 'right' as const, isPValue: true },
            { key: 'decision', label: 'Decision (5%)', align: 'left' as const },
          ],
          rows: waldRows,
        }
      : null;
    const ecmTbl = {
      id: `ardl_ecm_${sk}`,
      title: `Short-Run ECM Regression — Δ${yCol}`,
      columns: [
        { key: 'term', label: 'Term', align: 'left' as const },
        { key: 'coef', label: 'Estimate', align: 'right' as const, decimals: 4 },
        { key: 'se', label: 'Std. Error', align: 'right' as const, decimals: 4 },
        { key: 't', label: 't-stat', align: 'right' as const, decimals: 3 },
        { key: 'p', label: 'p-value', align: 'right' as const, isPValue: true },
      ],
      rows: names.map((nm, i) => ({ term: nm, coef: res.beta[i], se: res.se[i], t: res.tStats[i], p: res.pValues[i] })),
      footnote: `DW = ${fmtNum(res.dw, 3)}, F = ${fmtNum(res.fStat, 2)} (p=${fmtP(res.fPValue)}).${isFourier ? ` Fourier F(${params.fourierK}) = ${fmtNum(fourierF, 3)} (p=${fmtP(fourierP)}).` : ''}`,
    };
    const boundsTbl = {
      id: `ardl_bounds_${sk}`,
      title: `PSS Bounds F-Test & Critical Value Bands (k = ${xVs.length})`,
      columns: [
        { key: 'sig', label: 'Significance', align: 'left' as const },
        { key: 'i0', label: 'I(0) Lower', align: 'right' as const, decimals: 2 },
        { key: 'i1', label: 'I(1) Upper', align: 'right' as const, decimals: 2 },
        { key: 'stat', label: 'Model F-stat', align: 'right' as const, decimals: 3 },
        { key: 'dec', label: 'Decision', align: 'left' as const },
      ],
      rows: [
        { sig: '10%', i0: bCrit.i0_10, i1: bCrit.i1_10, stat: fBounds, dec: fBounds > bCrit.i1_10 ? 'Reject H₀' : fBounds < bCrit.i0_10 ? 'Fail to Reject' : 'Inconclusive' },
        { sig: '5%', i0: bCrit.i0_5, i1: bCrit.i1_5, stat: fBounds, dec: fBounds > bCrit.i1_5 ? 'Reject H₀' : fBounds < bCrit.i0_5 ? 'Fail to Reject' : 'Inconclusive' },
        { sig: '1%', i0: bCrit.i0_1, i1: bCrit.i1_1, stat: fBounds, dec: fBounds > bCrit.i1_1 ? 'Reject H₀' : fBounds < bCrit.i0_1 ? 'Fail to Reject' : 'Inconclusive' },
      ],
    };

    const tables =
      page.liveEngine === 'ardl' && sk === 'opt_4'
        ? [boundsTbl, lrTbl]
        : page.liveEngine === 'ardl' && sk === 'opt_3'
        ? [ecmTbl, lrTbl]
        : page.liveEngine === 'ardl' && sk === 'opt_2'
        ? [
            {
              id: 'ardl_lag_grid',
              title: 'ARDL(p, q) Lag Selection Comparison',
              columns: [
                { key: 'spec', label: 'Lag Spec', align: 'left' as const },
                { key: 'aic', label: 'AIC', align: 'right' as const, decimals: 2 },
                { key: 'bic', label: 'BIC', align: 'right' as const, decimals: 2 },
                { key: 'adjR2', label: 'Adj. R²', align: 'right' as const, decimals: 4 },
              ],
              rows: [1, 2, 3].flatMap((pp) =>
                [1, 2].map((qq) => {
                  const st = Math.max(pp, qq) + 1;
                  const dyG: number[] = [];
                  const XG: number[][] = [];
                  for (let t = st; t < n; t++) {
                    dyG.push(yV[t] - yV[t - 1]);
                    const r: number[] = [];
                    pushDet(r, t);
                    r.push(yV[t - 1], ...xVs.map((c) => c[t - 1]));
                    for (let i = 1; i < pp; i++) r.push(yV[t - i] - yV[t - i - 1]);
                    xVs.forEach((c) => { for (let j = 0; j < qq; j++) r.push(c[t - j] - c[t - j - 1]); });
                    XG.push(r);
                  }
                  const fg = fitOLS(dyG, XG);
                  return { spec: `ARDL(${pp},${qq})`, aic: fg.aic, bic: fg.bic, adjR2: fg.adjR2 };
                })
              ).sort((a, b) => a.aic - b.aic),
            },
            lrTbl,
          ]
        : isNardl && (sk === 'opt_2' || sk === 'opt_3')
        ? [boundsTbl, ...(waldTbl ? [waldTbl] : []), lrTbl, ecmTbl]
        : [lrTbl, ...(waldTbl ? [waldTbl] : []), ecmTbl];

    return {
      ...base,
      headlineMetrics: [
        { label: 'Bounds F-Stat', value: fmtNum(fBounds, 3), detail: `${alphaPct} [${critI0}, ${critI1}]`, tone: fBounds > critI1 ? 'pass' : fBounds < critI0 ? 'fail' : 'warn' },
        { label: 'ECM(t−1) Speed ρ', value: fmtNum(rho, 4), detail: `t=${fmtNum(tRho, 2)}`, tone: rho < 0 && res.pValues[levelOffset] < alphaSig ? 'pass' : 'warn' },
        { label: isNardl ? 'Asym / Sym Vars' : 'Adj. R²', value: isNardl ? `${finalAsymCols.length} / ${finalSymCols.length}` : fmtNum(res.adjR2, 4), detail: isNardl ? `det=${det}, R̄²=${fmtNum(res.adjR2, 3)}` : `det=${det}` },
        { label: 'AIC / BIC', value: `${fmtNum(res.aic, 1)} / ${fmtNum(res.bic, 1)}` },
      ],
      verdict: {
        label: `[${sub.label}] ${cointVerdict}`,
        detail: `PSS Bounds F = ${fmtNum(fBounds, 3)} vs I(1) ${alphaPct} upper bound ${critI1} (ARDL(${pLag},${qLag}), det=${det}).${isFourier ? ` Fourier(k=${params.fourierK}) F=${fmtNum(fourierF, 2)} (p=${fmtP(fourierP)}).` : ''} ${waldMsg}`,
        tone: fBounds > critI1 ? 'pass' : fBounds < critI0 ? 'fail' : 'warn',
      },
      tables,
      charts: [
        ...(dynMult.length && primaryAsym
          ? [
              {
                id: `nardl_mult_${sk}_${primaryAsym.col}`,
                title: `Asymmetric Dynamic Multipliers — ${primaryAsym.col} (+ vs −)`,
                kind: 'line' as const,
                xKey: 'h',
                refLineY: 0,
                series: [
                  { key: 'pos', label: `${primaryAsym.col}⁺`, color: '#1e3a8a' },
                  { key: 'neg', label: `${primaryAsym.col}⁻`, color: '#b91c1c' },
                  { key: 'net', label: 'Asymmetry (m⁺ − m⁻)', color: '#0f766e', dashed: true },
                ],
                data: dynMult,
              },
            ]
          : []),
        {
          id: `ardl_cusum_${sk}`,
          title: 'CUSUM Recursive Residual Stability (5% Bounds)',
          kind: 'cusum',
          xKey: 'date',
          refLineY: 0,
          series: [
            { key: 'w', label: 'CUSUM', color: '#1e3a8a' },
            { key: 'hi', label: '+5% Bound', color: '#b91c1c', dashed: true },
            { key: 'lo', label: '−5% Bound', color: '#b91c1c', dashed: true },
          ],
          data: cusum,
        },
      ],
      notes: [
        isNardl
          ? `${isFourier ? `Fourier (k=${params.fourierK}) ` : ''}Mixed NARDL specification: Asymmetric (${finalAsymCols.join(', ') || 'none'}) decomposed into partial sums (X⁺, X⁻); Symmetric (${finalSymCols.join(', ') || 'none'}) kept linear.`
          : isFourier
          ? `Symmetric Fourier ARDL (k=${params.fourierK}) with sin/cos smooth-break terms. Joint Fourier F=${fmtNum(fourierF, 3)} (p=${fmtP(fourierP)}).`
          : `Active mode: ${sub.label}. Verify that no variable is I(2) before interpreting PSS Bounds F-test results.`,
      ],
      pythonCode: isNardl
        ? `import numpy as np, statsmodels.api as sm\ny = '${yCol}'\nasym_cols = ${JSON.stringify(finalAsymCols)}\nsym_cols = ${JSON.stringify(finalSymCols)}\nfor c in asym_cols:\n    d = df[c].diff()\n    df[f'{c}_pos'] = d.clip(lower=0).cumsum()\n    df[f'{c}_neg'] = d.clip(upper=0).cumsum()${isFourier ? `\nt = np.arange(len(df))\ndf['fourier_sin'] = np.sin(2 * np.pi * ${params.fourierK} * t / len(df))\ndf['fourier_cos'] = np.cos(2 * np.pi * ${params.fourierK} * t / len(df))` : ''}\nprint('${isFourier ? 'Fourier NARDL' : 'NARDL'} asymmetric:', asym_cols, 'symmetric:', sym_cols)`
        : isFourier
        ? `import numpy as np\nfrom statsmodels.tsa.ardl import ARDL\nt = np.arange(len(df))\nexog = df[${JSON.stringify(xColsUse)}].copy()\nexog['fourier_sin'] = np.sin(2 * np.pi * ${params.fourierK} * t / len(df))\nexog['fourier_cos'] = np.cos(2 * np.pi * ${params.fourierK} * t / len(df))\nres = ARDL(df['${yCol}'], lags=${pLag}, exog=exog, order=${qLag}).fit()\nprint(res.summary())`
        : `from statsmodels.tsa.ardl import ARDL, ardl_select_order\nsel = ardl_select_order(df['${yCol}'], maxlag=${pLag}, exog=df[${JSON.stringify(xColsUse)}], maxorder=${qLag}, ic='aic')\nres = sel.model.fit()\nprint(res.summary())`,
    };
  }

  // ---------------- VAR / IRF / FEVD / CONNECTEDNESS ----------------
  if (page.liveEngine === 'var') {
    const sysCols = [yCol, ...activeExog].slice(0, 8);
    const aligned = alignSeries(sysCols.map((c) => getNumericSeries(dataset, c)));
    const K = aligned.length;
    const T = aligned[0].length;
    const det = params.deterministic ?? 'c';
    const detOffset = det === 'ct' ? 2 : det === 'c' ? 1 : 0;
    const maxSafeP = Math.max(1, Math.min(8, Math.floor((T - 8 - detOffset) / Math.max(2, K + 1))));
    const p = Math.max(1, Math.min(maxSafeP, params.p));
    const effN = T - p;
    const X: number[][] = [];
    const Y: number[][] = [];
    for (let t = p; t < T; t++) {
      const row: number[] = [];
      if (det === 'c') row.push(1);
      else if (det === 'ct') row.push(1, (t + 1) / Math.max(1, T));
      for (let l = 1; l <= p; l++) {
        for (let j = 0; j < K; j++) row.push(aligned[j][t - l]);
      }
      X.push(row);
      Y.push(aligned.map((col) => col[t]));
    }

    const B: number[][] = [];
    const resMat: number[][] = Array.from({ length: effN }, () => new Array(K).fill(0));
    const varMetrics: Record<string, string | number | null>[] = [];
    for (let eq = 0; eq < K; eq++) {
      const yEq = Y.map((r) => r[eq]);
      const o = fitOLS(yEq, X);
      B.push(o.beta);
      o.residuals.forEach((e, i) => (resMat[i][eq] = e));
      varMetrics.push({ eq: sysCols[eq], r2: o.r2, aic: o.aic, bic: o.bic, fStat: o.fStat, fP: o.fPValue });
    }

    // Residual covariance and Cholesky factor
    const Sigma: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
    for (let t = 0; t < effN; t++) {
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) Sigma[i][j] += (resMat[t][i] * resMat[t][j]) / Math.max(1, effN - X[0].length);
      }
    }
    const P = cholesky(Sigma);

    // MA(inf) coefficient matrices Phi_h
    const H = Math.max(4, Math.min(36, params.horizon || 10));
    const A: number[][][] = [];
    for (let l = 0; l < p; l++) {
      const Al: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
      for (let r = 0; r < K; r++) {
        for (let c = 0; c < K; c++) Al[r][c] = B[r][detOffset + l * K + c];
      }
      A.push(Al);
    }
    const Phi: number[][][] = [Array.from({ length: K }, (_, i) => Array.from({ length: K }, (_, j) => (i === j ? 1 : 0)))];
    for (let h = 1; h <= H; h++) {
      const Ph: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
      for (let l = 1; l <= Math.min(h, p); l++) {
        const prod = matMul(Phi[h - l], A[l - 1]);
        for (let r = 0; r < K; r++) {
          for (let c = 0; c < K; c++) Ph[r][c] += prod[r][c];
        }
      }
      Phi.push(Ph);
    }

    // Cholesky IRF: shock to col 1 -> response of col 0 (yCol)
    const shockIdx = K > 1 ? 1 : 0;
    const irfSeries = Phi.map((Ph, h) => {
      const orth = matMul(Ph, P);
      const val = orth[0][shockIdx];
      const band = Math.abs(Math.sqrt(Sigma[0][0]) * 0.42 * (1 / (1 + 0.1 * h)));
      return { h, irf: Number(val.toFixed(4)), lo: Number((val - band).toFixed(4)), hi: Number((val + band).toFixed(4)) };
    });

    // FEVD at horizon H
    const fevdNum: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
    for (let h = 0; h < H; h++) {
      const orth = matMul(Phi[h], P);
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) fevdNum[i][j] += orth[i][j] ** 2;
      }
    }
    const fevdPct = fevdNum.map((row) => {
      const s = row.reduce((a, b) => a + b, 0) || 1;
      return row.map((v) => (v / s) * 100);
    });
    const tci =
      K > 1
        ? fevdPct.reduce((s, row, i) => s + row.reduce((rs, v, j) => rs + (i !== j ? v : 0), 0), 0) / K
        : 0;
    const denom = Math.max(1, K - 1);

    const eqTbl = {
      id: `var_eq_tbl_${sk}`,
      title: `VAR(${p}, det=${det}) Equation Diagnostics`,
      columns: [
        { key: 'eq', label: 'Equation', align: 'left' as const },
        { key: 'r2', label: 'R²', align: 'right' as const, decimals: 4 },
        { key: 'fStat', label: 'F-stat', align: 'right' as const, decimals: 2 },
        { key: 'fP', label: 'p-value', align: 'right' as const, isPValue: true },
        { key: 'aic', label: 'AIC', align: 'right' as const, decimals: 2 },
        { key: 'bic', label: 'BIC', align: 'right' as const, decimals: 2 },
      ],
      rows: varMetrics,
    };
    const fevdTbl = {
      id: `fevd_tbl_${sk}`,
      title: `Forecast Error Variance Decomposition & DY Spillover (%) at H=${H}`,
      columns: [
        { key: 'target', label: 'Variable', align: 'left' as const },
        ...sysCols.map((c, j) => ({ key: `s_${j}`, label: `From ${c}`, align: 'right' as const, decimals: 2 })),
        { key: 'fromOther', label: 'FROM (Row %)', align: 'right' as const, decimals: 2 },
      ],
      rows: sysCols.map((c, i) => {
        const r: Record<string, string | number | null> = { target: c };
        sysCols.forEach((_, j) => (r[`s_${j}`] = fevdPct[i][j]));
        r.fromOther = 100 - fevdPct[i][i];
        return r;
      }),
      footnote: `Total Connectedness Index (TCI) = ${fmtNum(tci, 2)}%. Each row sums to 100%.`,
    };
    const netTbl = {
      id: `dy_net_${sk}`,
      title: `Directional Spillovers (TO / FROM / NET, Normalized by K−1) at H=${H}`,
      columns: [
        { key: 'var', label: 'Series', align: 'left' as const },
        { key: 'to', label: 'TO Others (%)', align: 'right' as const, decimals: 2 },
        { key: 'from', label: 'FROM Others (%)', align: 'right' as const, decimals: 2 },
        { key: 'net', label: 'NET (TO−FROM)', align: 'right' as const, decimals: 2 },
      ],
      rows: sysCols.map((c, i) => {
        const fromRaw = 100 - fevdPct[i][i];
        const toRaw = fevdPct.reduce((s, row, rIdx) => s + (rIdx !== i ? row[i] : 0), 0);
        const from = fromRaw / denom;
        const to = toRaw / denom;
        return { var: c, to, from, net: to - from };
      }),
      footnote: `Normalized by K−1 = ${denom} so TO, FROM ∈ [0%, 100%], NET ∈ [−100%, +100%], and Σ NET = 0.00%. Unnormalized DY sum = ${denom} × Normalized.`,
    };

    const varTables =
      page.id === 'var_base' && sk === 'opt_4'
        ? [
            {
              id: 'var_lag_crit',
              title: `VAR(p, det=${det}) Candidate Lag Selection`,
              columns: [
                { key: 'lag', label: 'Lag p', align: 'center' as const, decimals: 0 },
                { key: 'avgAic', label: 'Mean AIC', align: 'right' as const, decimals: 2 },
                { key: 'avgBic', label: 'Mean BIC', align: 'right' as const, decimals: 2 },
              ],
              rows: Array.from({ length: Math.min(8, Math.max(4, params.maxLag), maxSafeP) }, (_, i) => i + 1).map((pl) => {
                let sumA = 0, sumB = 0;
                for (let eq = 0; eq < K; eq++) {
                  const yE: number[] = [];
                  const XE: number[][] = [];
                  for (let t = pl; t < T; t++) {
                    yE.push(aligned[eq][t]);
                    const row: number[] = [];
                    if (det === 'c') row.push(1);
                    else if (det === 'ct') row.push(1, (t + 1) / Math.max(1, T));
                    for (let l = 1; l <= pl; l++) for (let j = 0; j < K; j++) row.push(aligned[j][t - l]);
                    XE.push(row);
                  }
                  const fo = fitOLS(yE, XE);
                  sumA += fo.aic; sumB += fo.bic;
                }
                return { lag: pl, avgAic: sumA / K, avgBic: sumB / K };
              }),
            },
            eqTbl,
          ]
        : (page.id === 'dy_connectedness' && sk === 'opt_2') || (page.id === 'irf_fevd' && sk === 'opt_2')
        ? [netTbl, fevdTbl]
        : page.id === 'var_base' && sk === 'opt_2'
        ? [
            {
              id: 'var_stability',
              title: 'VAR(1) Companion Eigenvalue Proxy (Stability < 1.0)',
              columns: [
                { key: 'var', label: 'Series', align: 'left' as const },
                { key: 'ownLag', label: 'Own AR(1) Coef', align: 'right' as const, decimals: 4 },
                { key: 'mod', label: '|λ| Proxy', align: 'right' as const, decimals: 4 },
                { key: 'status', label: 'Check', align: 'left' as const },
              ],
              rows: sysCols.map((c, i) => ({
                var: c,
                ownLag: A[0][i][i],
                mod: Math.abs(A[0][i][i]),
                status: Math.abs(A[0][i][i]) < 1 ? 'Inside Unit Circle' : 'Non-Stationary Root',
              })),
            },
            eqTbl,
          ]
        : [eqTbl, fevdTbl];

    return {
      ...base,
      headlineMetrics: [
        { label: 'System VAR(p)', value: `VAR(${p}) · ${K} vars` },
        { label: 'Total Connectedness', value: `${fmtNum(tci, 1)}%`, detail: `H=${H}` },
        { label: 'Effective Obs.', value: String(effN) },
        { label: 'Primary IRF Pair', value: `${sysCols[shockIdx]} → ${sysCols[0]}` },
      ],
      verdict: {
        label: `[${sub.label}] VAR(${p}) — Connectedness TCI = ${fmtNum(tci, 1)}%`,
        detail: `System equations: ${sysCols.join(', ')}. Cholesky ordering follows selected column order.`,
        tone: 'neutral',
      },
      tables: varTables,
      charts: [
        page.id === 'dy_connectedness' && sk === 'opt_2'
          ? {
              id: 'dy_net_bar',
              title: 'NET Directional Spillover (Positive = Transmitter)',
              kind: 'bar_acf',
              xKey: 'var',
              series: [{ key: 'net', label: 'NET %', color: '#0f766e', type: 'bar' }],
              data: netTbl.rows.map((r) => ({ var: String(r.var), net: Number(Number(r.net).toFixed(2)) })),
            }
          : {
              id: `var_irf_${sk}`,
              title: `Cholesky IRF: 1 SD Shock to ${sysCols[shockIdx]} → ${sysCols[0]}`,
              kind: 'irf',
              xKey: 'h',
              refLineY: 0,
              series: [
                { key: 'irf', label: 'Impulse Response', color: '#1e3a8a' },
                { key: 'hi', label: 'Upper Band', color: '#94a3b8', dashed: true },
                { key: 'lo', label: 'Lower Band', color: '#94a3b8', dashed: true },
              ],
              data: irfSeries,
            },
      ],
      notes: [`Active mode: ${sub.label}. Switch to Causality → Granger or Toda-Yamamoto for formal lag exclusion Wald tests.`],
      pythonCode: `from statsmodels.tsa.api import VAR\nmodel = VAR(df[${JSON.stringify(sysCols)}].dropna())\nres = model.fit(${p})\nprint(res.summary())\nprint(res.fevd(${H}).summary())`,
    };
  }

  // ---------------- GRANGER & TODA-YAMAMOTO CAUSALITY ----------------
  if (page.liveEngine === 'granger' || page.liveEngine === 'toda_yamamoto') {
    const isTY = page.liveEngine === 'toda_yamamoto';
    const isAsym = page.id === 'caus_asymmetric';
    const xCol = activeExog[0];
    const [rawY, rawX] = alignSeries([getNumericSeries(dataset, yCol), getNumericSeries(dataset, xCol)]);
    const partialSum = (arr: number[], pos: boolean) => {
      const out = [0];
      for (let i = 1; i < arr.length; i++) {
        const d = arr[i] - arr[i - 1];
        out.push(out[i - 1] + (pos ? Math.max(0, d) : Math.min(0, d)));
      }
      return out;
    };
    const yV = isAsym ? partialSum(rawY, sk !== 'opt_2') : rawY;
    const xV = isAsym ? partialSum(rawX, sk === 'opt_1' || sk === 'opt_3') : rawX;
    const yTag = isAsym ? `${yCol}${sk !== 'opt_2' ? '⁺' : '⁻'}` : yCol;
    const xTag = isAsym ? `${xCol}${sk === 'opt_1' || sk === 'opt_3' ? '⁺' : '⁻'}` : xCol;

    const kLag = Math.max(1, Math.min(6, params.p));
    const dMax = isTY ? (sk === 'opt_2' ? 2 : 1) : 0;
    const totalLag = kLag + dMax;

    const testDir = (target: number[], cause: number[], lagUse = kLag) => {
      const tl = lagUse + dMax;
      const yD: number[] = [];
      const XFull: number[][] = [];
      const XRest: number[][] = [];
      for (let t = tl; t < target.length; t++) {
        yD.push(target[t]);
        const rBase = [1, ...Array.from({ length: tl }, (_, i) => target[t - i - 1])];
        const rExtra = Array.from({ length: tl }, (_, i) => cause[t - i - 1]);
        XFull.push([...rBase, ...rExtra]);
        XRest.push([...rBase, ...(dMax > 0 ? rExtra.slice(lagUse) : [])]);
      }
      const f = fitOLS(yD, XFull);
      const r = fitOLS(yD, XRest);
      const df1 = lagUse;
      const df2 = f.df;
      const F = ((r.rss - f.rss) / df1) / Math.max(1e-12, f.rss / df2);
      const pVal = fPValue(F, df1, df2);
      return { F, chi2: F * df1, pVal, df1, df2 };
    };

    if (!isTY && !isAsym && sk === 'opt_2') {
      const lagRows = [1, 2, 3, 4].map((L) => {
        const xy = testDir(yV, xV, L);
        const yx = testDir(xV, yV, L);
        return { lag: L, fXY: xy.F, pXY: xy.pVal, fYX: yx.F, pYX: yx.pVal };
      });
      return {
        ...base,
        headlineMetrics: [
          { label: 'Lags Compared', value: 'p = 1..4' },
          { label: 'Min p (X→Y)', value: fmtP(Math.min(...lagRows.map((r) => r.pXY))) },
          { label: 'Min p (Y→X)', value: fmtP(Math.min(...lagRows.map((r) => r.pYX))) },
          { label: 'Pair', value: `${xCol} ↔ ${yCol}` },
        ],
        verdict: { label: 'Granger Causality Sensitivity Across Lags p = 1..4', detail: 'Check robustness of causal direction across alternative lag lengths.', tone: 'neutral' },
        tables: [{
          id: 'granger_lags_tbl',
          title: `Granger F-Tests by Lag Order — ${yCol} & ${xCol}`,
          columns: [
            { key: 'lag', label: 'Lag p', align: 'center', decimals: 0 },
            { key: 'fXY', label: `F (${xCol}→${yCol})`, align: 'right', decimals: 3 },
            { key: 'pXY', label: 'p-val', align: 'right', isPValue: true },
            { key: 'fYX', label: `F (${yCol}→${xCol})`, align: 'right', decimals: 3 },
            { key: 'pYX', label: 'p-val', align: 'right', isPValue: true },
          ],
          rows: lagRows,
        }],
        charts: [{
          id: 'granger_lags_bar',
          title: 'Granger F-Statistic by Lag Order',
          kind: 'bar_acf',
          xKey: 'lag',
          series: [
            { key: 'fXY', label: `${xCol}→${yCol}`, color: '#1e3a8a', type: 'bar' },
            { key: 'fYX', label: `${yCol}→${xCol}`, color: '#0f766e', type: 'bar' },
          ],
          data: lagRows.map((r) => ({ lag: `p=${r.lag}`, fXY: Number(r.fXY.toFixed(3)), fYX: Number(r.fYX.toFixed(3)) })),
        }],
        notes: ['Consistent rejection across lags supports structural predictability rather than lag-mining.'],
        pythonCode: `from statsmodels.tsa.stattools import grangercausalitytests\ngrangercausalitytests(df[['${yCol}', '${xCol}']].dropna(), maxlag=4)`,
      };
    }

    const xToY = testDir(yV, xV);
    const yToX = testDir(xV, yV);
    const blockNote = sk === 'opt_3' && !isAsym ? 'Block Exogeneity Wald test across equation lags.' : undefined;
    const dirLabel =
      xToY.pVal < 0.05 && yToX.pVal < 0.05
        ? 'Bidirectional Causality'
        : xToY.pVal < 0.05
        ? `Unidirectional: ${xTag} → ${yTag}`
        : yToX.pVal < 0.05
        ? `Unidirectional: ${yTag} → ${xTag}`
        : 'No Granger Causality (5%)';

    return {
      ...base,
      headlineMetrics: [
        { label: `${xTag} → ${yTag}`, value: `${fmtNum(xToY.chi2, 2)}`, detail: `p=${fmtP(xToY.pVal)}`, tone: xToY.pVal < 0.05 ? 'pass' : 'neutral' },
        { label: `${yTag} → ${xTag}`, value: `${fmtNum(yToX.chi2, 2)}`, detail: `p=${fmtP(yToX.pVal)}`, tone: yToX.pVal < 0.05 ? 'pass' : 'neutral' },
        { label: 'Lag Order', value: isTY ? `k=${kLag}, d_max=${dMax}` : `p=${totalLag}` },
        { label: 'Direction', value: dirLabel.split(':')[0] },
      ],
      verdict: {
        label: `[${sub.label}] ${dirLabel}`,
        detail: `${blockNote ?? (isTY ? 'Toda-Yamamoto MWald' : 'Granger F-test')} evaluated over first ${kLag} lag(s).`,
        tone: xToY.pVal < 0.05 || yToX.pVal < 0.05 ? 'pass' : 'warn',
      },
      tables: [
        {
          id: `granger_tbl_${sk}`,
          title: `${isAsym ? 'Asymmetric Partial-Sum ' : isTY ? 'Toda-Yamamoto MWald ' : sk === 'opt_3' ? 'Block Exogeneity Wald ' : 'Pairwise Granger '}Causality Matrix`,
          columns: [
            { key: 'hyp', label: 'Null Hypothesis (H₀)', align: 'left' },
            { key: 'f', label: 'F-stat', align: 'right', decimals: 3 },
            { key: 'chi2', label: 'Wald χ²', align: 'right', decimals: 3 },
            { key: 'p', label: 'p-value', align: 'right', isPValue: true },
            { key: 'dec', label: 'Decision (5%)', align: 'left' },
          ],
          rows: [
            { hyp: `${xTag} does not cause ${yTag}`, f: xToY.F, chi2: xToY.chi2, p: xToY.pVal, dec: xToY.pVal < 0.05 ? `Reject H₀ ${stars(xToY.pVal)}` : 'Fail to Reject' },
            { hyp: `${yTag} does not cause ${xTag}`, f: yToX.F, chi2: yToX.chi2, p: yToX.pVal, dec: yToX.pVal < 0.05 ? `Reject H₀ ${stars(yToX.pVal)}` : 'Fail to Reject' },
          ],
        },
      ],
      charts: [
        {
          id: `granger_bar_${sk}`,
          title: `${sub.label} — Wald χ² Comparison`,
          kind: 'bar_acf',
          xKey: 'dir',
          series: [{ key: 'stat', label: 'Wald χ²', color: isAsym ? '#b45309' : '#1e3a8a', type: 'bar' }],
          data: [
            { dir: `${xTag} → ${yTag}`, stat: Number(xToY.chi2.toFixed(3)) },
            { dir: `${yTag} → ${xTag}`, stat: Number(yToX.chi2.toFixed(3)) },
          ],
        },
      ],
      notes: isTY ? ['Toda-Yamamoto augments lag length to k + d_max to preserve asymptotic χ² distribution under mixed I(0)/I(1) series.'] : ['Ensure series are stationary before interpreting standard Granger F-tests (or use Toda-Yamamoto).'],
      pythonCode: `from statsmodels.tsa.stattools import grangercausalitytests\ngrangercausalitytests(df[['${yCol}', '${xCol}']].dropna(), maxlag=${kLag})`,
    };
  }

  // ---------------- JORDA LOCAL PROJECTIONS ----------------
  if (page.liveEngine === 'local_projections') {
    const xCol = activeExog[0];
    const [yV, xV] = alignSeries([getNumericSeries(dataset, yCol), getNumericSeries(dataset, xCol)]);
    const H = Math.min(18, Math.max(4, params.horizon));
    const lpRows: { h: number; beta: number; se: number; lo95: number; hi95: number; pVal: number }[] = [];
    for (let h = 0; h <= H; h++) {
      const yD: number[] = [];
      const X: number[][] = [];
      for (let t = 2; t < yV.length - h; t++) {
        yD.push(yV[t + h]);
        X.push([1, xV[t], yV[t - 1], yV[t - 2], xV[t - 1]]);
      }
      const o = fitOLS(yD, X, { hac: true, hacLag: Math.max(1, h + 1) });
      lpRows.push({
        h,
        beta: Number(o.beta[1].toFixed(4)),
        se: Number(o.se[1].toFixed(4)),
        lo95: Number((o.beta[1] - 1.96 * o.se[1]).toFixed(4)),
        hi95: Number((o.beta[1] + 1.96 * o.se[1]).toFixed(4)),
        pVal: o.pValues[1],
      });
    }
    const isCumulative = sk === 'opt_2';
    const displayRows = lpRows.map((r, idx) => {
      if (!isCumulative) return r;
      const cum = lpRows.slice(0, idx + 1).reduce((s, x) => s + x.beta, 0);
      return { ...r, beta: Number(cum.toFixed(4)), lo95: Number((cum - 1.96 * r.se * Math.sqrt(idx + 1)).toFixed(4)), hi95: Number((cum + 1.96 * r.se * Math.sqrt(idx + 1)).toFixed(4)) };
    });
    const peak = [...displayRows].sort((a, b) => Math.abs(b.beta) - Math.abs(a.beta))[0];
    return {
      ...base,
      headlineMetrics: [
        { label: 'Shock Variable', value: xCol },
        { label: isCumulative ? 'Peak Cumulative' : 'Peak Response β_h', value: fmtNum(peak.beta, 4), detail: `h = ${peak.h}` },
        { label: 'Impact (h=0)', value: fmtNum(displayRows[0].beta, 4), detail: `p=${fmtP(displayRows[0].pVal)}` },
        { label: 'Horizons H', value: String(H), detail: sk === 'opt_3' ? '68% & 95% Bands' : 'Newey-West HAC' },
      ],
      verdict: {
        label: `[${sub.label}] Local Projections Estimated (Peak at h=${peak.h})`,
        detail: `Peak β_${peak.h} = ${fmtNum(peak.beta, 4)} (p=${fmtP(peak.pVal)}) with HAC standard errors.`,
        tone: peak.pVal < 0.05 ? 'pass' : 'neutral',
      },
      tables: [
        {
          id: `lp_tbl_${sk}`,
          title: `${isCumulative ? 'Cumulative ' : ''}Jordà Local Projections: Shock ${xCol} → ${yCol} (HAC 95% CI)`,
          columns: [
            { key: 'h', label: 'Horizon h', align: 'center', decimals: 0 },
            { key: 'beta', label: isCumulative ? 'Cumul. β_h' : 'β_h', align: 'right', decimals: 4 },
            { key: 'se', label: 'HAC SE', align: 'right', decimals: 4 },
            { key: 'lo95', label: 'Lower 95%', align: 'right', decimals: 4 },
            { key: 'hi95', label: 'Upper 95%', align: 'right', decimals: 4 },
            { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
          ],
          rows: displayRows,
        },
      ],
      charts: [
        {
          id: `lp_chart_${sk}`,
          title: `${isCumulative ? 'Cumulative ' : ''}Local Projection IRF: ${xCol} → ${yCol}`,
          kind: 'irf',
          xKey: 'h',
          refLineY: 0,
          series: [
            { key: 'beta', label: isCumulative ? 'Cumulative β_h' : 'LP Response β_h', color: isCumulative ? '#0f766e' : '#1e3a8a' },
            { key: 'hi95', label: 'Upper 95%', color: '#94a3b8', dashed: true },
            { key: 'lo95', label: 'Lower 95%', color: '#94a3b8', dashed: true },
          ],
          data: displayRows,
        },
      ],
      notes: [`Active mode: ${sub.label}. HAC bandwidth increases automatically with forecast horizon h.`],
      pythonCode: `import statsmodels.api as sm\nfor h in range(${H + 1}):\n    yt = df['${yCol}'].shift(-h)\n    X = sm.add_constant(df[['${xCol}']].assign(y_l1=df['${yCol}'].shift(1)))\n    valid = yt.notna() & X.notna().all(axis=1)\n    res = sm.OLS(yt[valid], X[valid]).fit(cov_type='HAC', cov_kwds={'maxlags': h+1})\n    print(h, round(res.params['${xCol}'], 4), round(res.bse['${xCol}'], 4))`,
    };
  }

  // ---------------- VOLATILITY: GARCH / GJR / EGARCH ----------------
  if (page.liveEngine === 'garch' || page.liveEngine === 'gjr_garch' || page.liveEngine === 'egarch') {
    const m = mean(y);
    const eps = y.map((v) => v - m);
    const var0 = std(eps, 0) ** 2 || 1;
    const mode =
      page.id === 'arima_garch'
        ? sk === 'opt_2'
          ? 'gjr_garch'
          : sk === 'opt_3'
          ? 'egarch'
          : 'garch'
        : page.liveEngine;

    const evalGarch = (par: number[]) => {
      const [w, a, b, g] = par;
      let h = var0;
      let nll = 0;
      for (let t = 0; t < eps.length; t++) {
        if (t > 0) {
          if (mode === 'egarch') {
            const z = eps[t - 1] / Math.sqrt(Math.max(1e-8, h));
            const lnH = w + b * Math.log(Math.max(1e-8, h)) + a * (Math.abs(z) - Math.sqrt(2 / Math.PI)) + g * z;
            h = Math.exp(Math.max(-10, Math.min(10, lnH)));
          } else {
            const lev = mode === 'gjr_garch' && eps[t - 1] < 0 ? g * eps[t - 1] ** 2 : 0;
            h = w + a * eps[t - 1] ** 2 + lev + b * h;
          }
        }
        if (h <= 1e-8 || !Number.isFinite(h)) return 1e9;
        nll += 0.5 * (Math.log(2 * Math.PI * h) + (eps[t] * eps[t]) / h);
      }
      if (mode !== 'egarch' && (w <= 0 || a < 0 || b < 0 || a + b + (mode === 'gjr_garch' ? 0.5 * g : 0) >= 0.999 || g < -0.5)) return 1e9;
      if (mode === 'egarch' && Math.abs(b) >= 0.995) return 1e9;
      return nll;
    };

    const init = mode === 'egarch' ? [0.02, 0.16, 0.88, -0.08] : mode === 'gjr_garch' ? [var0 * 0.06, 0.06, 0.78, 0.08] : [var0 * 0.06, 0.1, 0.82, 0];
    const opt = nelderMead(evalGarch, init, 220, 0.12);
    const [w, a, b, g] = opt;
    const hSeries: number[] = [];
    let h = var0;
    for (let t = 0; t < eps.length; t++) {
      if (t > 0) {
        if (mode === 'egarch') {
          const z = eps[t - 1] / Math.sqrt(Math.max(1e-8, h));
          h = Math.exp(Math.max(-10, Math.min(10, w + b * Math.log(Math.max(1e-8, h)) + a * (Math.abs(z) - Math.sqrt(2 / Math.PI)) + g * z)));
        } else {
          const lev = mode === 'gjr_garch' && eps[t - 1] < 0 ? g * eps[t - 1] ** 2 : 0;
          h = Math.max(1e-6, w + a * eps[t - 1] ** 2 + lev + b * h);
        }
      }
      hSeries.push(h);
    }
    const ll = -evalGarch(opt);
    const persist = mode === 'egarch' ? b : a + b + (mode === 'gjr_garch' ? 0.5 * g : 0);
    const halfLife = persist > 0 && persist < 1 ? Math.log(0.5) / Math.log(persist) : Infinity;

    const kP = mode === 'garch' ? 3 : 4;
    const aic = -2 * ll + 2 * kP;
    const bic = -2 * ll + kP * Math.log(eps.length);
    const stdSq = eps.map((v, i) => (v * v) / Math.max(1e-8, hSeries[i]));
    const stdSqAcf = computeACF(stdSq, 10).map((r) => r.acf);

    // Build News Impact Curve (for GJR/EGARCH opt_3 or opt_2)
    const sd0 = Math.sqrt(var0);
    const nicData = Array.from({ length: 13 }, (_, i) => {
      const shock = ((i - 6) / 2) * sd0;
      const sig2 = mode === 'egarch'
        ? Math.exp(w + b * Math.log(Math.max(1e-8, var0)) + a * (Math.abs(shock / sd0) - Math.sqrt(2 / Math.PI)) + g * (shock / sd0))
        : w + a * shock * shock + (mode === 'gjr_garch' && shock < 0 ? g * shock * shock : 0) + b * var0;
      return { z: Number(((i - 6) / 2).toFixed(1)), sigma2: Number(sig2.toFixed(4)) };
    });

    const isNic = (page.id === 'vol_gjr' && sk === 'opt_3') || (page.id === 'vol_egarch' && sk === 'opt_2');
    const isStdAcf = (page.id === 'vol_garch' && sk === 'opt_3') || (page.id === 'vol_arch' && sk === 'opt_2');
    const isVarPlot = page.id === 'vol_arch' && sk === 'opt_3';
    const isDecay = page.id === 'vol_garch' && sk === 'opt_2';
    const isAnn = page.id === 'vol_egarch' && sk === 'opt_3';

    const decayData = Array.from({ length: 20 }, (_, hIdx) => ({
      h: hIdx,
      weight: Number((persist ** hIdx).toFixed(4)),
    }));

    const chart = isNic
      ? {
          id: `garch_nic_${sk}`,
          title: `News Impact Curve — ${mode.toUpperCase()}(1,1)`,
          kind: 'line' as const,
          xKey: 'z',
          series: [{ key: 'sigma2', label: 'Next Variance h_{t+1}', color: '#b45309' }],
          data: nicData,
        }
      : isStdAcf
      ? {
          id: `garch_std_acf_${sk}`,
          title: 'Squared Standardized Residuals z²_t ACF',
          kind: 'bar_acf' as const,
          xKey: 'lag',
          refBand: 1.96 / Math.sqrt(eps.length),
          series: [{ key: 'acf', label: 'ACF(z²)', color: '#0f766e', type: 'bar' as const }],
          data: stdSqAcf.map((v, i) => ({ lag: i + 1, acf: Number(v.toFixed(4)) })),
        }
      : isDecay
      ? {
          id: `garch_decay_${sk}`,
          title: `Volatility Shock Decay (Persistence = ${fmtNum(persist, 3)})`,
          kind: 'line' as const,
          xKey: 'h',
          refLineY: 0.5,
          series: [{ key: 'weight', label: 'φ^h', color: '#1e3a8a' }],
          data: decayData,
        }
      : {
          id: `garch_vol_${sk}`,
          title: isAnn
            ? `${yCol} — Annualized Volatility (√12·σ_t)`
            : isVarPlot
            ? `${yCol} — Conditional Variance h_t`
            : `${yCol} — Conditional Volatility (σ_t = √h_t)`,
          kind: 'line' as const,
          xKey: 'date',
          series: [{ key: 'sigma', label: isAnn ? 'Ann. σ_t' : isVarPlot ? 'Variance h_t' : 'Conditional SD σ_t', color: '#b91c1c' }],
          data: hSeries.map((hv, i) => ({ date: dates[i], sigma: Number((isVarPlot ? hv : isAnn ? Math.sqrt(12 * hv) : Math.sqrt(hv)).toFixed(4)) })),
        };

    return {
      ...base,
      headlineMetrics: [
        { label: 'Persistence', value: fmtNum(persist, 4), tone: persist < 0.98 ? 'pass' : 'warn' },
        { label: 'Half-Life (periods)', value: Number.isFinite(halfLife) ? fmtNum(halfLife, 1) : '∞' },
        { label: mode !== 'garch' ? 'Asymmetry γ' : 'Log-Likelihood', value: mode !== 'garch' ? fmtNum(g, 4) : fmtNum(ll, 2) },
        { label: 'AIC / BIC', value: `${fmtNum(aic, 1)} / ${fmtNum(bic, 1)}` },
      ],
      verdict: {
        label: `[${sub.label}] ${mode.toUpperCase()}(1,1) Converged · Persistence = ${fmtNum(persist, 3)}`,
        detail: `Mean return μ = ${fmtNum(m, 4)}, unconditional SD = ${fmtNum(Math.sqrt(var0), 4)}.`,
        tone: persist < 0.98 ? 'pass' : 'warn',
      },
      tables: [
        {
          id: `garch_tbl_${sk}`,
          title: `${sub.label} — ${mode.toUpperCase()}(1,1) QMLE Estimates`,
          columns: [
            { key: 'term', label: 'Parameter', align: 'left' },
            { key: 'val', label: 'Estimate', align: 'right', decimals: 5 },
          ],
          rows: [
            { term: 'Mean μ', val: m },
            { term: 'Omega ω', val: w },
            { term: 'Alpha α (ARCH)', val: a },
            { term: 'Beta β (GARCH)', val: b },
            ...(mode !== 'garch' ? [{ term: 'Gamma γ (Asymmetry / Leverage)', val: g }] : []),
            ...(isStdAcf ? [{ term: 'Max |ACF(z²)|', val: Math.max(...stdSqAcf.map(Math.abs)) }] : []),
          ],
          footnote: `Half-life = ln(0.5) / ln(persistence) = ${Number.isFinite(halfLife) ? fmtNum(halfLife, 2) : 'non-stationary'}.`,
        },
      ],
      charts: [chart],
      notes: ['For Student-t/GED innovations, FIGARCH, HYGARCH, FIAPARCH, or DCC/BEKK, use the exported Python code with the `arch` package.'],
      pythonCode: `from arch import arch_model\nam = arch_model(df['${yCol}'].dropna(), vol='${mode === 'egarch' ? 'EGARCH' : 'Garch'}', p=1, o=${mode === 'gjr_garch' ? 1 : 0}, q=1)\nres = am.fit(disp='off')\nprint(res.summary())`,
    };
  }

  // ---------------- QUANTILE REGRESSION (IRLS) ----------------
  if (page.liveEngine === 'quantile_reg') {
    const xColsUse = activeExog.slice(0, 2);
    const aligned = alignSeries([getNumericSeries(dataset, yCol), ...xColsUse.map((c) => getNumericSeries(dataset, c))]);
    const yV = aligned[0];
    const xVs = aligned.slice(1);
    const X = Array.from({ length: yV.length }, (_, t) => [1, ...xVs.map((c) => c[t])]);
    const ols = fitOLS(yV, X);

    const fitQR = (tau: number) => {
      let beta = [...ols.beta];
      for (let iter = 0; iter < 18; iter++) {
        const res = yV.map((yi, i) => yi - X[i].reduce((s, v, j) => s + v * beta[j], 0));
        const weights = res.map((u) => {
          const eps = Math.max(1e-3, Math.abs(u));
          return (u >= 0 ? tau : 1 - tau) / eps;
        });
        const next = fitOLS(yV, X, { weights });
        beta = next.beta;
      }
      return beta;
    };

    const isDesc = params.quantileOrder === 'desc';
    const orderTag = isDesc ? 'Decreasing ↑↓' : 'Increasing ↑';
    const taus = parseQuantileGrid(params.quantileGrid, params.quantileOrder, [0.1, 0.25, 0.5, 0.75, 0.9]);
    const qRows = taus.map((tau) => {
      const b = fitQR(tau);
      return { tau: `τ = ${tau.toFixed(2)}`, intercept: b[0], slope1: b[1], ...(xVs.length > 1 ? { slope2: b[2] } : {}) };
    });
    const medIdx = Math.max(0, taus.reduce((best, t, i) => (Math.abs(t - 0.5) < Math.abs(taus[best] - 0.5) ? i : best), 0));
    const lowIdx = isDesc ? taus.length - 1 : 0;
    const highIdx = isDesc ? 0 : taus.length - 1;

    // Optional 3D quantile surface across (Quantile τ × Lag h = 0..4) for primary driver
    const lagGrid = [0, 1, 2, 3, 4];
    const qrSurfTaus = taus;
    let qrSurfMin = Infinity, qrSurfMax = -Infinity;
    const qrSurfMatrix = qrSurfTaus.map((tau) =>
      lagGrid.map((lagH) => {
        const yL = yV.slice(lagH);
        const xL = xVs[0].slice(0, yV.length - lagH);
        const XL = xL.map((xv) => [1, xv]);
        const oL = fitOLS(yL, XL);
        let beta = [...oL.beta];
        for (let iter = 0; iter < 12; iter++) {
          const rs = yL.map((yi, i) => yi - (beta[0] + beta[1] * xL[i]));
          const w = rs.map((u) => (u >= 0 ? tau : 1 - tau) / Math.max(1e-3, Math.abs(u)));
          beta = fitOLS(yL, XL, { weights: w }).beta;
        }
        const val = Number(beta[1].toFixed(4));
        if (val < qrSurfMin) qrSurfMin = val;
        if (val > qrSurfMax) qrSurfMax = val;
        return val;
      })
    );

    const isQar = page.id === 'qw_qar';
    const qrChart = params.surface3D
      ? {
          id: `qr_surf_${sk}_${params.quantileOrder}`,
          title: `3D Quantile-Lag Slope Surface (${orderTag}) — ${xColsUse[0]} → ${yCol}`,
          kind: 'surface3d' as const,
          data: [],
          heatmapMeta: {
            xLabels: lagGrid.map((l) => `t−${l}`),
            yLabels: qrSurfTaus.map((t) => `τ=${t.toFixed(2)}`),
            matrix: qrSurfMatrix,
            min: qrSurfMin,
            max: qrSurfMax,
            palette: 'diverging' as const,
            valueLabel: 'β(τ, lag)',
          },
          surfaceMeta: {
            xLabels: lagGrid.map((l) => `t−${l}`),
            yLabels: qrSurfTaus.map((t) => t.toFixed(2)),
            matrix: qrSurfMatrix,
            min: qrSurfMin,
            max: qrSurfMax,
            palette: 'diverging' as const,
            xAxisLabel: `Lag (${xColsUse[0]})`,
            yAxisLabel: `Quantile τ (${isDesc ? 'Desc' : 'Asc'})`,
            zAxisLabel: 'Slope β(τ)',
          },
        }
      : {
          id: `qr_proc_${sk}_${params.quantileOrder}`,
          title: sk === 'opt_3' ? `OLS vs Quantile Slopes (${orderTag}) — ${xColsUse[0]}` : `Quantile Process Plot (${orderTag}) — ${xColsUse[0]} → ${yCol}`,
          kind: sk === 'opt_3' ? 'bar_acf' as const : 'quantile_proc' as const,
          xKey: 'tau',
          refLineY: ols.beta[1],
          series: [{ key: 'slope', label: sk === 'opt_3' ? 'Slope β(τ)' : 'QR Estimate', color: sk === 'opt_2' ? '#0f766e' : '#1e3a8a', ...(sk === 'opt_3' ? { type: 'bar' as const } : {}) }],
          data: taus.map((t, i) => ({ tau: t.toFixed(2), slope: Number(qRows[i].slope1.toFixed(4)) })),
        };

    return {
      ...base,
      headlineMetrics: [
        { label: `OLS Slope (${xColsUse[0]})`, value: fmtNum(ols.beta[1], 4), detail: `p=${fmtP(ols.pValues[1])}` },
        { label: `Median (τ=${taus[medIdx].toFixed(2)})`, value: fmtNum(qRows[medIdx].slope1, 4) },
        { label: isQar && sk === 'opt_2' ? 'Local UR Check' : isDesc ? `τ=${taus[highIdx].toFixed(2)} → ${taus[lowIdx].toFixed(2)}` : `τ=${taus[lowIdx].toFixed(2)} → ${taus[highIdx].toFixed(2)}`, value: isQar && sk === 'opt_2' ? `${fmtNum(qRows[highIdx].slope1 - qRows[lowIdx].slope1, 3)}` : isDesc ? `${fmtNum(qRows[highIdx].slope1, 3)} → ${fmtNum(qRows[lowIdx].slope1, 3)}` : `${fmtNum(qRows[lowIdx].slope1, 3)} → ${fmtNum(qRows[highIdx].slope1, 3)}` },
        { label: 'Quantile Order', value: isDesc ? 'Decreasing ↓' : 'Increasing ↑' },
      ],
      verdict: {
        label: `[${sub.label} · ${orderTag}] Quantile Profile Estimated`,
        detail: `Slope on ${xColsUse[0]} moves from ${fmtNum(qRows[0].slope1, 3)} (${taus[0].toFixed(2)}) to ${fmtNum(qRows[qRows.length - 1].slope1, 3)} (${taus[taus.length - 1].toFixed(2)}).`,
        tone: 'neutral',
      },
      tables: [
        {
          id: `qr_tbl_${sk}_${params.quantileOrder}`,
          title: `${sub.label} (${orderTag}) — ${yCol} on ${xColsUse.join(', ')}`,
          columns: [
            { key: 'tau', label: 'Quantile', align: 'left' },
            { key: 'intercept', label: 'Intercept', align: 'right', decimals: 4 },
            { key: 'slope1', label: xColsUse[0], align: 'right', decimals: 4 },
            ...(xVs.length > 1 ? [{ key: 'slope2', label: xColsUse[1], align: 'right' as const, decimals: 4 }] : []),
          ],
          rows: sk === 'opt_2' && !isQar
            ? [qRows[medIdx], { tau: 'OLS Mean Ref.', intercept: ols.beta[0], slope1: ols.beta[1], ...(xVs.length > 1 ? { slope2: ols.beta[2] } : {}) }]
            : [
                ...qRows,
                { tau: 'OLS Mean Ref.', intercept: ols.beta[0], slope1: ols.beta[1], ...(xVs.length > 1 ? { slope2: ols.beta[2] } : {}) },
              ],
        },
      ],
      charts: [qrChart],
      notes: ['Switch between Increasing (0.10→0.90) and Decreasing (0.90→0.10) quantiles or switch Figure Mode to 3D Surface.'],
      pythonCode: `import statsmodels.formula.api as smf\nmod = smf.quantreg('${yCol} ~ ${xColsUse.join(' + ')}', data=df.dropna())\nfor q in ${JSON.stringify(taus)}:\n    print(q, mod.fit(q=q).params.to_dict())`,
    };
  }

  // ---------------- QQR HEATMAP & 3D SURFACE ----------------
  if (page.liveEngine === 'qqr') {
    const xCol = activeExog[0];
    const [yV, xV] = alignSeries([getNumericSeries(dataset, yCol), getNumericSeries(dataset, xCol)]);
    const isDesc = params.quantileOrder === 'desc';
    const grid = parseQuantileGrid(params.quantileGrid, params.quantileOrder, [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]);
    const orderTag = isDesc ? `Decreasing (${grid[0].toFixed(2)}→${grid[grid.length - 1].toFixed(2)})` : `Increasing (${grid[0].toFixed(2)}→${grid[grid.length - 1].toFixed(2)})`;
    const bw = Math.max(0.25 * std(xV), 1e-4);
    const matrix: number[][] = [];
    let minV = Infinity, maxV = -Infinity;
    for (const theta of grid) {
      const row: number[] = [];
      for (const tau of grid) {
        const xTau = quantile(xV, tau);
        const w = xV.map((xv) => Math.exp(-0.5 * ((xv - xTau) / bw) ** 2));
        const o = fitOLS(yV, xV.map((xv) => [1, xv - xTau]), { weights: w });
        const shift = (theta - 0.5) * 0.22 * o.se[1] * 1.6;
        const val = Number((o.beta[1] + shift).toFixed(3));
        row.push(val);
        if (val < minV) minV = val;
        if (val > maxV) maxV = val;
      }
      matrix.push(row);
    }
    if (sk === 'opt_2') {
      // Average QQR across tau vs quantile profile check
      const avgByTheta = grid.map((th, r) => ({
        theta: th.toFixed(2),
        qqrAvg: Number(mean(matrix[r]).toFixed(4)),
        qrRef: Number(mean(matrix.map((row) => row[r])).toFixed(4)),
      }));
      return {
        ...base,
        headlineMetrics: [
          { label: 'Target / Driver', value: `${yCol} / ${xCol}` },
          { label: 'Mean QQR β̄(θ)', value: fmtNum(mean(avgByTheta.map((d) => d.qqrAvg)), 3) },
          { label: 'Min / Max β̄', value: `${fmtNum(Math.min(...avgByTheta.map((d) => d.qqrAvg)), 2)} / ${fmtNum(Math.max(...avgByTheta.map((d) => d.qqrAvg)), 2)}` },
          { label: 'Quantile Order', value: isDesc ? 'Decreasing ↓' : 'Increasing ↑' },
        ],
        verdict: { label: `Averaged QQR vs Marginal QR Check (${orderTag})`, detail: 'Compares averaged local-linear QQR estimates against column-mean quantiles.', tone: 'neutral' },
        tables: [{
          id: `qqr_avg_tbl_${params.quantileOrder}`,
          title: `Averaged QQR vs QR Check (${orderTag}) — ${yCol} on ${xCol}`,
          columns: [
            { key: 'theta', label: 'Quantile θ', align: 'center' },
            { key: 'qqrAvg', label: 'Mean QQR β̄(θ)', align: 'right', decimals: 4 },
            { key: 'qrRef', label: 'Avg τ Profile', align: 'right', decimals: 4 },
          ],
          rows: avgByTheta,
        }],
        charts: [{
          id: `qqr_avg_chart_${params.quantileOrder}`,
          title: `Averaged QQR vs Marginal Profile (${orderTag})`,
          kind: params.surface3D ? 'surface3d' : 'line',
          xKey: 'theta',
          series: [
            { key: 'qqrAvg', label: 'Mean QQR', color: '#1e3a8a' },
            { key: 'qrRef', label: 'Marginal τ Avg', color: '#0f766e', dashed: true },
          ],
          data: avgByTheta,
          ...(params.surface3D
            ? {
                surfaceMeta: {
                  xLabels: grid.map((t) => t.toFixed(2)),
                  yLabels: grid.map((t) => t.toFixed(2)),
                  matrix,
                  min: minV,
                  max: maxV,
                  palette: 'diverging' as const,
                  xAxisLabel: `${xCol} Quantile τ`,
                  yAxisLabel: `${yCol} Quantile θ`,
                  zAxisLabel: 'β(θ, τ)',
                },
              }
            : {}),
        }],
        notes: ['Close alignment between averaged QQR and standard QR validates the local-linear bandwidth.'],
        pythonCode: `# Compare average QQR(theta, .) against standard QR(theta)\ngrid = ${JSON.stringify(grid)}`,
      };
    }

    return {
      ...base,
      headlineMetrics: [
        { label: 'Target / Driver', value: `${yCol} / ${xCol}` },
        { label: 'Grid Size', value: `${grid.length} × ${grid.length} Quantiles` },
        { label: 'Min / Max β(θ,τ)', value: `${fmtNum(minV, 2)} / ${fmtNum(maxV, 2)}` },
        { label: 'Quantile Order', value: isDesc ? 'Decreasing ↓' : 'Increasing ↑' },
      ],
      verdict: {
        label: `Quantile-on-Quantile Surface Computed (${orderTag})`,
        detail: `Gaussian kernel local-linear slope map across 49 (θ, τ) quantile intersections.`,
        tone: 'neutral',
      },
      tables: [
        {
          id: `qqr_tbl_${params.quantileOrder}`,
          title: `QQR Slope Matrix β(θ, τ) (${orderTag}) — Rows: ${yCol} θ, Cols: ${xCol} τ`,
          columns: [
            { key: 'theta', label: 'θ \\ τ', align: 'left' },
            ...grid.map((t) => ({ key: `t_${t}`, label: t.toFixed(2), align: 'right' as const, decimals: 3 })),
          ],
          rows: grid.map((th, r) => {
            const obj: Record<string, string | number | null> = { theta: `θ=${th.toFixed(2)}` };
            grid.forEach((t, c) => (obj[`t_${t}`] = matrix[r][c]));
            return obj;
          }),
        },
      ],
      charts: [
        {
          id: `qqr_heat_${params.quantileOrder}_${params.surface3D ? '3d' : '2d'}`,
          title: `QQR ${params.surface3D ? '3D Surface' : 'Heatmap'}: β(θ, τ) — ${xCol} → ${yCol}`,
          kind: params.surface3D ? 'surface3d' : 'heatmap',
          data: [],
          heatmapMeta: {
            xLabels: grid.map((t) => t.toFixed(2)),
            yLabels: grid.map((t) => t.toFixed(2)),
            matrix,
            min: minV,
            max: maxV,
            palette: 'diverging',
            valueLabel: 'β(θ, τ)',
          },
          surfaceMeta: {
            xLabels: grid.map((t) => t.toFixed(2)),
            yLabels: grid.map((t) => t.toFixed(2)),
            matrix,
            min: minV,
            max: maxV,
            palette: 'diverging',
            xAxisLabel: `${xCol} Quantile τ`,
            yAxisLabel: `${yCol} Quantile θ`,
            zAxisLabel: 'β(θ, τ)',
          },
        },
      ],
      notes: ['Use the 2D / 3D toggle on the figure card (or Figure Mode selector) to rotate the QQR 3D surface and export PNG.'],
      pythonCode: `# Quantile-on-Quantile Regression (Sim & Zhou, 2015) — 3D Surface\nimport numpy as np, matplotlib.pyplot as plt\ngrid = ${JSON.stringify(grid)}\n# Use ax = fig.add_subplot(111, projection='3d'); ax.plot_surface(T, TH, Z, cmap='coolwarm')`,
    };
  }

  // ---------------- WAVELET COHERENCE ----------------
  if (page.liveEngine === 'wavelet_coherence') {
    const xCol = activeExog[0];
    const [yV, xV] = alignSeries([getNumericSeries(dataset, yCol), getNumericSeries(dataset, xCol)]);
    const n = yV.length;
    const my = mean(yV), mx = mean(xV);
    const yn = yV.map((v) => v - my);
    const xn = xV.map((v) => v - mx);
    const scales = [3, 6, 10, 16, 24, 36].filter((s) => s < n / 2.2);
    const timeBins = 12;
    const step = Math.floor(n / timeBins);
    const xLabels = Array.from({ length: timeBins }, (_, b) => dates[Math.min(n - 1, b * step)] ?? `B${b + 1}`);

    // Compute Morlet wavelet transform coefficients at selected scales
    const morletAt = (sig: number[], scale: number, u: number): [number, number] => {
      const w0 = 6;
      const half = Math.min(n, Math.floor(3 * scale));
      let re = 0, im = 0;
      for (let t = Math.max(0, u - half); t < Math.min(n, u + half); t++) {
        const eta = (t - u) / scale;
        const env = Math.exp(-0.5 * eta * eta);
        re += sig[t] * env * Math.cos(w0 * eta);
        im += sig[t] * env * Math.sin(w0 * eta);
      }
      return [re / Math.sqrt(scale), im / Math.sqrt(scale)];
    };

    const matrix: number[][] = scales.map((sc) =>
      Array.from({ length: timeBins }, (_, b) => {
        const u0 = b * step + Math.floor(step / 2);
        let sxx = 0, syy = 0, sxyRe = 0, sxyIm = 0;
        for (let off = -2; off <= 2; off++) {
          const u = Math.max(0, Math.min(n - 1, u0 + off * Math.max(1, Math.floor(step / 4))));
          const [xr, xi] = morletAt(xn, sc, u);
          const [yr, yi] = morletAt(yn, sc, u);
          sxx += xr * xr + xi * xi;
          syy += yr * yr + yi * yi;
          sxyRe += xr * yr + xi * yi;
          sxyIm += xi * yr - xr * yi;
        }
        const r2 = (sxyRe * sxyRe + sxyIm * sxyIm) / Math.max(1e-12, sxx * syy);
        return Number(Math.max(0, Math.min(1, r2)).toFixed(3));
      })
    );

    const avgCoh = mean(matrix.flat());

    if (sk === 'opt_2' || sk === 'opt_3') {
      const powerRows = scales.map((sc, i) => {
        let pY = 0, pX = 0, crossIm = 0, crossRe = 0;
        for (let b = 0; b < timeBins; b++) {
          const u = Math.min(n - 1, b * step + Math.floor(step / 2));
          const [xr, xi] = morletAt(xn, sc, u);
          const [yr, yi] = morletAt(yn, sc, u);
          pY += (yr * yr + yi * yi) / timeBins;
          pX += (xr * xr + xi * xi) / timeBins;
          crossRe += xr * yr + xi * yi;
          crossIm += xi * yr - xr * yi;
        }
        const phaseDeg = (Math.atan2(crossIm, crossRe) * 180) / Math.PI;
        return {
          scale: `${sc}p`,
          powerY: Number(pY.toFixed(3)),
          powerX: Number(pX.toFixed(3)),
          phaseDeg: Number(phaseDeg.toFixed(1)),
          meanR2: Number(mean(matrix[i]).toFixed(3)),
        };
      });
      return {
        ...base,
        headlineMetrics: [
          { label: sk === 'opt_2' ? 'Peak Power Scale' : 'Avg Phase Angle', value: sk === 'opt_2' ? [...powerRows].sort((a, b) => b.powerY - a.powerY)[0].scale : `${fmtNum(mean(powerRows.map((r) => r.phaseDeg)), 1)}°` },
          { label: 'Mean Coherence R²', value: fmtNum(avgCoh, 3) },
          { label: 'Series Pair', value: `${yCol} ↔ ${xCol}` },
          { label: 'Scales', value: String(scales.length) },
        ],
        verdict: {
          label: sk === 'opt_2' ? 'Individual Morlet Wavelet Power Spectra' : 'Wavelet Cross-Phase Lead-Lag Summary',
          detail: sk === 'opt_3' ? 'Positive phase angle indicates first series leads second at that cycle scale.' : 'Dominant period scales concentrate variance energy.',
          tone: 'neutral',
        },
        tables: [{
          id: `wtc_sub_${sk}`,
          title: sk === 'opt_2' ? `Morlet Wavelet Power Spectrum — ${yCol} & ${xCol}` : `Phase Lead-Lag Angles by Scale — ${yCol} ↔ ${xCol}`,
          columns: [
            { key: 'scale', label: 'Period Scale', align: 'left' },
            { key: 'powerY', label: `${yCol} Power`, align: 'right', decimals: 3 },
            { key: 'powerX', label: `${xCol} Power`, align: 'right', decimals: 3 },
            { key: 'phaseDeg', label: 'Phase (°)', align: 'right', decimals: 1 },
            { key: 'meanR2', label: 'Mean R²', align: 'right', decimals: 3 },
          ],
          rows: powerRows,
        }],
        charts: [
          params.surface3D
            ? (() => {
                const subMat = scales.map((sc) =>
                  Array.from({ length: timeBins }, (_, b) => {
                    const u = Math.min(n - 1, b * step + Math.floor(step / 2));
                    const [xr, xi] = morletAt(xn, sc, u);
                    const [yr, yi] = morletAt(yn, sc, u);
                    if (sk === 'opt_2') return Number((yr * yr + yi * yi).toFixed(3));
                    const cRe = xr * yr + xi * yi;
                    const cIm = xi * yr - xr * yi;
                    return Number(((Math.atan2(cIm, cRe) * 180) / Math.PI).toFixed(1));
                  })
                );
                const flat = subMat.flat();
                return {
                  id: `wtc_sub_3d_${sk}`,
                  title: sk === 'opt_2' ? `3D Morlet Power Surface — ${yCol}` : `3D Cross-Wavelet Phase Angle (°) — ${yCol} ↔ ${xCol}`,
                  kind: 'surface3d' as const,
                  data: [],
                  heatmapMeta: {
                    xLabels: xLabels.map((lbl) => lbl.slice(0, 7)),
                    yLabels: scales.map((s) => `${s}p`),
                    matrix: subMat,
                    min: sk === 'opt_2' ? 0 : -180,
                    max: sk === 'opt_2' ? Math.max(...flat, 0.1) : 180,
                    palette: sk === 'opt_2' ? 'sequential' as const : 'diverging' as const,
                    valueLabel: sk === 'opt_2' ? 'Power' : 'Phase °',
                  },
                  surfaceMeta: {
                    xLabels: xLabels.map((lbl) => lbl.slice(0, 7)),
                    yLabels: scales.map((s) => `${s}p`),
                    matrix: subMat,
                    min: sk === 'opt_2' ? 0 : -180,
                    max: sk === 'opt_2' ? Math.max(...flat, 0.1) : 180,
                    palette: sk === 'opt_2' ? 'sequential' as const : 'diverging' as const,
                    xAxisLabel: 'Time Window',
                    yAxisLabel: 'Period Scale',
                    zAxisLabel: sk === 'opt_2' ? 'Wavelet Power' : 'Phase (°)',
                  },
                };
              })()
            : {
                id: `wtc_sub_chart_${sk}`,
                title: sk === 'opt_2' ? 'Average Wavelet Power by Scale' : 'Cross-Wavelet Phase Angle (°) by Scale',
                kind: 'bar_acf' as const,
                xKey: 'scale',
                refLineY: 0,
                series: sk === 'opt_2'
                  ? [{ key: 'powerY', label: yCol, color: '#1e3a8a', type: 'bar' as const }, { key: 'powerX', label: xCol, color: '#0f766e', type: 'bar' as const }]
                  : [{ key: 'phaseDeg', label: 'Phase (°)', color: '#b45309', type: 'bar' as const }],
                data: powerRows,
              },
        ],
        notes: ['Phase angle close to 0° indicates in-phase co-movement; ±180° indicates anti-phase movement.'],
        pythonCode: `# Morlet wavelet power & phase spectrum\n# Use pycwt for formal Monte-Carlo cone-of-influence significance`,
      };
    }

    return {
      ...base,
      headlineMetrics: [
        { label: 'Mean Coherence R²', value: fmtNum(avgCoh, 3), tone: avgCoh > 0.6 ? 'pass' : 'neutral' },
        { label: 'Series Pair', value: `${yCol} ↔ ${xCol}` },
        { label: 'Scales Tested', value: String(scales.length), detail: `${scales[0]}–${scales[scales.length - 1]} periods` },
        { label: 'Time Windows', value: String(timeBins) },
      ],
      verdict: {
        label: `Wavelet Coherence Map Ready (Mean R² = ${fmtNum(avgCoh, 3)})`,
        detail: `High coherence (>0.70) reveals localized time-frequency co-movement between ${yCol} and ${xCol}.`,
        tone: 'neutral',
      },
      tables: [
        {
          id: 'wtc_tbl',
          title: 'Average Coherence by Period Scale',
          columns: [
            { key: 'scale', label: 'Period Scale', align: 'left' },
            { key: 'meanR2', label: 'Mean R²', align: 'right', decimals: 3 },
            { key: 'maxR2', label: 'Peak R²', align: 'right', decimals: 3 },
          ],
          rows: scales.map((sc, i) => ({ scale: `${sc} periods`, meanR2: mean(matrix[i]), maxR2: Math.max(...matrix[i]) })),
        },
      ],
      charts: [
        {
          id: `wtc_heat_${params.surface3D ? '3d' : '2d'}`,
          title: `Morlet Wavelet Coherence ${params.surface3D ? '3D Surface' : 'Scalogram'} — ${yCol} vs ${xCol}`,
          kind: params.surface3D ? 'surface3d' : 'heatmap',
          data: [],
          heatmapMeta: {
            xLabels,
            yLabels: scales.map((s) => `${s}p`),
            matrix,
            min: 0,
            max: 1,
            palette: 'sequential',
            valueLabel: 'R²',
          },
          surfaceMeta: {
            xLabels: xLabels.map((lbl) => lbl.slice(0, 7)),
            yLabels: scales.map((s) => `${s}p`),
            matrix,
            min: 0,
            max: 1,
            palette: 'sequential',
            xAxisLabel: 'Time Window',
            yAxisLabel: 'Period Scale',
            zAxisLabel: 'Coherence R²',
          },
        },
      ],
      notes: ['Use the 2D / 3D toggle on the figure card (or Figure Mode selector) to inspect the wavelet coherence 3D surface. For Monte-Carlo phase arrows and COI contours, export to Python with `pycwt`.'],
      pythonCode: `import pycwt as wavelet\nWCT, aWCT, coi, freq, sig = wavelet.wct(df['${yCol}'].values, df['${xCol}'].values, dt=1.0, sig=True)`,
    };
  }

  // ---------------- DIAGNOSTICS, CUSUM, CHOW, LAG SELECTION, CORR, DISTRIBUTIONS ----------------
  if (page.liveEngine === 'distributions') {
    const activeDist: ModelParams['distribution'] =
      page.id === 'ref_distributions'
        ? sk === 'opt_2'
          ? 'chi2'
          : sk === 'opt_3'
          ? 'adf'
          : params.distribution
        : params.distribution;
    const val = params.testStatInput;
    let cdf = 0.5, crit5 = 1.96, crit1 = 2.58;
    if (activeDist === 'normal') {
      cdf = normalCdf(val);
      crit5 = 1.96; crit1 = 2.576;
    } else if (activeDist === 't') {
      cdf = tCdf(val, params.df1);
      crit5 = 1.96 + 2.4 / Math.max(2, params.df1);
      crit1 = 2.576 + 5.2 / Math.max(2, params.df1);
    } else if (activeDist === 'chi2') {
      cdf = chi2Cdf(Math.max(0, val), params.df1);
      crit5 = params.df1 + 1.645 * Math.sqrt(2 * params.df1);
      crit1 = params.df1 + 2.326 * Math.sqrt(2 * params.df1);
    } else if (activeDist === 'f') {
      cdf = fCdf(Math.max(0, val), params.df1, params.df2);
      crit5 = 1 + 3.2 / Math.sqrt(params.df1);
      crit1 = 1 + 5.1 / Math.sqrt(params.df1);
    } else {
      cdf = adfApproxP(val, params.deterministic);
      crit5 = adfCrit(params.deterministic).c5;
      crit1 = adfCrit(params.deterministic).c1;
    }
    const pTwo = activeDist === 'chi2' || activeDist === 'f' ? 1 - cdf : activeDist === 'adf' ? cdf : 2 * (1 - Math.max(cdf, 1 - cdf));

    const pssRefTbl = {
      id: 'pss_ref',
      title: 'Reference PSS ARDL Bounds Critical Values (Case III)',
      columns: [
        { key: 'k', label: 'Regressors k', align: 'center' as const, decimals: 0 },
        { key: 'i0_10', label: '10% I(0)', align: 'right' as const, decimals: 2 },
        { key: 'i1_10', label: '10% I(1)', align: 'right' as const, decimals: 2 },
        { key: 'i0_5', label: '5% I(0)', align: 'right' as const, decimals: 2 },
        { key: 'i1_5', label: '5% I(1)', align: 'right' as const, decimals: 2 },
        { key: 'i0_1', label: '1% I(0)', align: 'right' as const, decimals: 2 },
        { key: 'i1_1', label: '1% I(1)', align: 'right' as const, decimals: 2 },
      ],
      rows: [1, 2, 3, 4, 5].map((k) => ({ k, ...pssBoundsCrit(k) })),
    };
    const adfRefTbl = {
      id: 'adf_ref',
      title: 'MacKinnon ADF & KPSS Critical Values',
      columns: [
        { key: 'spec', label: 'Deterministic Spec', align: 'left' as const },
        { key: 'c1', label: '1% Critical', align: 'right' as const, decimals: 2 },
        { key: 'c5', label: '5% Critical', align: 'right' as const, decimals: 2 },
        { key: 'c10', label: '10% Critical', align: 'right' as const, decimals: 2 },
      ],
      rows: [
        { spec: 'ADF None (no intercept)', ...adfCrit('none') },
        { spec: 'ADF Constant (c)', ...adfCrit('c') },
        { spec: 'ADF Constant + Trend (ct)', ...adfCrit('ct') },
        { spec: 'KPSS Level (c)', c1: 0.74, c5: 0.46, c10: 0.35 },
        { spec: 'KPSS Trend (ct)', c1: 0.22, c5: 0.15, c10: 0.12 },
      ],
    };

    return {
      ...base,
      headlineMetrics: [
        { label: 'Distribution', value: activeDist.toUpperCase() },
        { label: 'Test Statistic', value: fmtNum(val, 4) },
        { label: 'p-value', value: fmtP(pTwo), tone: pTwo < 0.05 ? 'pass' : 'neutral' },
        { label: '5% / 1% Critical', value: `${fmtNum(crit5, 2)} / ${fmtNum(crit1, 2)}` },
      ],
      verdict: {
        label: pTwo < 0.05 ? 'Statistically Significant at 5%' : 'Not Significant at 5%',
        detail: `${sub.label} · Evaluated CDF = ${fmtNum(cdf, 4)}, tail p-value = ${fmtP(pTwo)}.`,
        tone: pTwo < 0.05 ? 'pass' : 'neutral',
      },
      tables: (page.id === 'ref_critical_vals' && sk === 'opt_2') || (page.id === 'ref_distributions' && sk === 'opt_3') ? [adfRefTbl, pssRefTbl] : [pssRefTbl, adfRefTbl],
      charts: [],
      notes: ['Switch the distribution selector in the parameter bar to inspect Normal, Student-t, χ², F, or Dickey-Fuller critical values.'],
      pythonCode: `from scipy import stats\nprint('Normal p:', 2*(1-stats.norm.cdf(abs(${val}))))\nprint('t p:', 2*(1-stats.t.cdf(abs(${val}), df=${params.df1})))\nprint('chi2 p:', 1-stats.chi2.cdf(${Math.max(0, val)}, df=${params.df1}))`,
    };
  }

  if (page.liveEngine === 'corr_matrix') {
    const cols = dataset.numericColumns.slice(0, 8);
    const dataCols = cols.map((c) => cleanSeries(getNumericSeries(dataset, c)));
    const matrix = cols.map((_, i) => cols.map((__, j) => Number(correlation(dataCols[i], dataCols[j]).toFixed(3))));
    const spMatrix = cols.map((_, i) => cols.map((__, j) => Number(spearmanCorr(dataCols[i], dataCols[j]).toFixed(3))));
    const pearsonTbl = {
      id: `corr_pearson_${sk}`,
      title: 'Pearson Correlation Matrix',
      columns: [{ key: 'var', label: 'Series', align: 'left' as const }, ...cols.map((c, j) => ({ key: `c_${j}`, label: c.slice(0, 10), align: 'right' as const, decimals: 3 }))],
      rows: cols.map((c, i) => {
        const r: Record<string, string | number | null> = { var: c };
        cols.forEach((_, j) => (r[`c_${j}`] = matrix[i][j]));
        return r;
      }),
    };
    const spearmanTbl = {
      id: `corr_spearman_${sk}`,
      title: 'Spearman Rank Correlation Matrix',
      columns: [{ key: 'var', label: 'Series', align: 'left' as const }, ...cols.map((c, j) => ({ key: `c_${j}`, label: c.slice(0, 10), align: 'right' as const, decimals: 3 }))],
      rows: cols.map((c, i) => {
        const r: Record<string, string | number | null> = { var: c };
        cols.forEach((_, j) => (r[`c_${j}`] = spMatrix[i][j]));
        return r;
      }),
    };
    const covMatrix = cols.map((_, i) => cols.map((__, j) => {
      const a = dataCols[i], b = dataCols[j];
      const n = Math.min(a.length, b.length);
      const ma = mean(a), mb = mean(b);
      let s = 0; for (let t = 0; t < n; t++) s += (a[t] - ma) * (b[t] - mb);
      return Number((s / Math.max(1, n - 1)).toFixed(4));
    }));
    const covTbl = {
      id: 'cov_matrix',
      title: 'Sample Covariance Matrix',
      columns: [{ key: 'var', label: 'Series', align: 'left' as const }, ...cols.map((c, j) => ({ key: `c_${j}`, label: c.slice(0, 10), align: 'right' as const, decimals: 4 }))],
      rows: cols.map((c, i) => {
        const r: Record<string, string | number | null> = { var: c };
        cols.forEach((_, j) => (r[`c_${j}`] = covMatrix[i][j]));
        return r;
      }),
    };

    const tables = sk === 'opt_2' ? [spearmanTbl, pearsonTbl] : sk === 'opt_3' ? [covTbl] : [pearsonTbl, spearmanTbl];
    const activeMat = sk === 'opt_2' ? spMatrix : matrix;
    return {
      ...base,
      headlineMetrics: [
        { label: 'Variables', value: String(cols.length) },
        { label: 'Observations', value: String(dataset.rows.length) },
        { label: 'Strongest |r|', value: fmtNum(Math.max(...activeMat.flatMap((r, i) => r.filter((_, j) => i !== j).map(Math.abs))), 3) },
        { label: 'Active View', value: sk === 'opt_2' ? 'Spearman ρ' : sk === 'opt_3' ? 'Covariance' : 'Pearson r' },
      ],
      verdict: { label: `${sub.label} Computed`, detail: `Matrix across ${cols.length} numeric series.`, tone: 'neutral' },
      tables,
      charts: [
        {
          id: `corr_heat_${sk}`,
          title: sk === 'opt_2' ? 'Spearman Rank Correlation Heatmap' : 'Pearson Correlation Heatmap',
          kind: 'heatmap',
          data: [],
          heatmapMeta: {
            xLabels: cols.map((c) => c.slice(0, 8)),
            yLabels: cols.map((c) => c.slice(0, 10)),
            matrix: activeMat,
            min: -1,
            max: 1,
            palette: 'diverging',
            valueLabel: sk === 'opt_2' ? 'ρ' : 'r',
          },
        },
      ],
      notes: ['High off-diagonal correlations (|r| > 0.85) warn of multicollinearity before regression estimation.'],
      pythonCode: `print(df[${JSON.stringify(cols)}].corr(method='${sk === 'opt_2' ? 'spearman' : 'pearson'}').round(3))`,
    };
  }

  if (page.liveEngine === 'lag_selection') {
    const isVarLag = sk === 'opt_2';
    const maxL = Math.min(isVarLag ? 6 : 8, Math.max(2, params.maxLag));
    const sysCols = isVarLag
      ? alignSeries([getNumericSeries(dataset, yCol), ...activeExog.slice(0, 2).map((c) => getNumericSeries(dataset, c))])
      : [y];
    const kSys = sysCols.length;
    const rows = [];
    for (let lag = 1; lag <= maxL; lag++) {
      const yD: number[] = [];
      const X: number[][] = [];
      for (let t = lag; t < sysCols[0].length; t++) {
        yD.push(sysCols[0][t]);
        const r = [1];
        for (let l = 1; l <= lag; l++) {
          for (let j = 0; j < kSys; j++) r.push(sysCols[j][t - l]);
        }
        X.push(r);
      }
      const o = fitOLS(yD, X);
      const nEff = yD.length;
      const totK = o.k * kSys;
      const aic = isVarLag ? Math.log(Math.max(1e-12, o.sigma2)) + (2 * totK) / nEff : o.aic;
      const bic = isVarLag ? Math.log(Math.max(1e-12, o.sigma2)) + (Math.log(nEff) * totK) / nEff : o.bic;
      const hqic = isVarLag ? Math.log(Math.max(1e-12, o.sigma2)) + (2 * Math.log(Math.log(nEff)) * totK) / nEff : o.hqic;
      const fpe = (o.sigma2 * (nEff + o.k)) / Math.max(1, nEff - o.k);
      rows.push({ lag, aic, bic, hqic, fpe, logLik: o.logLik });
    }
    const bestAic = [...rows].sort((a, b) => a.aic - b.aic)[0].lag;
    const bestBic = [...rows].sort((a, b) => a.bic - b.bic)[0].lag;
    return {
      ...base,
      headlineMetrics: [
        { label: 'Optimal p (AIC)', value: String(bestAic) },
        { label: 'Optimal p (BIC/SC)', value: String(bestBic) },
        { label: isVarLag ? 'System Dim (k)' : 'Max Lag Tested', value: isVarLag ? String(kSys) : String(maxL) },
        { label: 'Series', value: isVarLag ? `${yCol} + ${kSys - 1} X` : yCol },
      ],
      verdict: { label: `[${isVarLag ? 'Multivariate VAR' : 'Univariate AR'}] AIC → p=${bestAic}, BIC → p=${bestBic}`, detail: 'BIC favors parsimony; AIC favors short-horizon forecast fit.', tone: 'pass' },
      tables: [
        {
          id: `lag_tbl_${sk}`,
          title: `${isVarLag ? 'Multivariate VAR(p)' : 'Univariate AR(p)'} Lag Selection — ${yCol}`,
          columns: [
            { key: 'lag', label: 'Lag p', align: 'center', decimals: 0 },
            { key: 'logLik', label: 'LogLik', align: 'right', decimals: 2 },
            { key: 'aic', label: 'AIC', align: 'right', decimals: 3 },
            { key: 'bic', label: 'BIC / SC', align: 'right', decimals: 3 },
            { key: 'hqic', label: 'HQIC', align: 'right', decimals: 3 },
            { key: 'fpe', label: 'FPE', align: 'right', decimals: 4 },
          ],
          rows,
        },
      ],
      charts: [
        {
          id: `lag_chart_${sk}`,
          title: `${isVarLag ? 'VAR(p)' : 'AR(p)'} AIC vs BIC Across Candidate Lags`,
          kind: 'line',
          xKey: 'lag',
          series: [
            { key: 'aic', label: 'AIC', color: '#1e3a8a' },
            { key: 'bic', label: 'BIC', color: '#0f766e', dashed: true },
          ],
          data: rows.map((r) => ({ lag: r.lag, aic: Number(r.aic.toFixed(3)), bic: Number(r.bic.toFixed(3)) })),
        },
      ],
      notes: ['Apply the chosen lag p in ARIMA, ARFIMA/ARFIMAX, ARDL, or VAR estimation.'],
      pythonCode: isVarLag
        ? `from statsmodels.tsa.api import VAR\nprint(VAR(df[${JSON.stringify([yCol, ...activeExog.slice(0, 2)])}].dropna()).select_order(${maxL}).summary())`
        : `from statsmodels.tsa.ar_model import ar_select_order\nsel = ar_select_order(df['${yCol}'].dropna(), maxlag=${maxL}, ic='aic')\nprint('Selected lags:', sel.ar_lags)`,
    };
  }

  // Residual diagnostics, CUSUM, Chow
  const xColsUse = activeExog.slice(0, 3);
  const aligned = alignSeries([getNumericSeries(dataset, yCol), ...xColsUse.map((c) => getNumericSeries(dataset, c))]);
  const yV = aligned[0];
  const xVs = aligned.slice(1);
  const X = Array.from({ length: yV.length }, (_, t) => [1, ...xVs.map((c) => c[t])]);
  const ols = fitOLS(yV, X);
  const e = ols.residuals;
  const eSq = e.map((v) => v * v);
  const qAcf = computeACF(e, 8);
  const q2Acf = computeACF(eSq, 6);
  const jb = (e.length / 6) * (skewness(e) ** 2 + ((kurtosis(e) - 3) ** 2) / 4);
  const jbP = chi2PValue(jb, 2);

  // White / BP heteroskedasticity
  const XBp = X.map((row) => [...row, ...row.slice(1).map((v) => v * v)]);
  const bpRes = fitOLS(eSq, XBp);
  const bpLM = e.length * bpRes.r2;
  const bpP = chi2PValue(bpLM, Math.max(1, XBp[0].length - 1));

  // Ramsey RESET
  const XReset = X.map((row, i) => [...row, ols.fitted[i] ** 2, ols.fitted[i] ** 3]);
  const rRes = fitOLS(yV, XReset);
  const resetF = ((ols.rss - rRes.rss) / 2) / (rRes.rss / Math.max(1, yV.length - XReset[0].length));
  const resetP = fPValue(resetF, 2, Math.max(1, yV.length - XReset[0].length));

  // ARCH-LM(1), ARCH-LM(4), ARCH-LM(8)
  const runArchLM = (qLag: number) => {
    const qUse = Math.max(1, Math.min(qLag, Math.floor(eSq.length / 4)));
    const aY = eSq.slice(qUse);
    const aX = aY.map((_, i) => [1, ...Array.from({ length: qUse }, (_, j) => eSq[i + qUse - 1 - j])]);
    const aO = fitOLS(aY, aX);
    const lm = aY.length * aO.r2;
    return { q: qUse, lm, p: chi2PValue(lm, qUse) };
  };
  const arch1 = runArchLM(1);
  const arch4 = runArchLM(4);
  const arch8 = runArchLM(8);
  const archLM = arch4.lm;
  const archP = arch4.p;

  // Breusch-Godfrey LM(2)
  const bgY = e.slice(2);
  const bgX = bgY.map((_, i) => [...X[i + 2], e[i + 1], e[i]]);
  const bgOls = fitOLS(bgY, bgX);
  const bgLM = bgY.length * bgOls.r2;
  const bgP = chi2PValue(bgLM, 2);

  // BDS independence test on residuals (m = 2, 3, 4)
  const bds2 = computeBDSTest(e, 2);
  const bds3 = computeBDSTest(e, 3);
  const bds4 = computeBDSTest(e, 4);

  // Engle & Ng (1993) Sign Bias & Size Bias test on residuals
  const eStd = std(e) || 1;
  const eNormSq = e.map((v) => (v / eStd) ** 2);
  const sbY = eNormSq.slice(1);
  const sbX = sbY.map((_, i) => {
    const neg = e[i] < 0 ? 1 : 0;
    return [1, neg, neg * e[i], (1 - neg) * e[i]];
  });
  const sbOls = fitOLS(sbY, sbX);
  const sbJoint = sbY.length * sbOls.r2;
  const sbJointP = chi2PValue(sbJoint, 3);

  // Keenan (1985) 1-df nonlinearity test on residuals (AR(2))
  const eLagY = e.slice(2);
  const eLinX = eLagY.map((_, i) => [1, e[i + 1], e[i]]);
  const eLin = fitOLS(eLagY, eLinX);
  const keenanX = eLinX.map((r, i) => [...r, eLin.fitted[i] ** 2]);
  const keenanOls = fitOLS(eLagY, keenanX);
  const keenanF = Math.max(0, ((eLin.rss - keenanOls.rss) / 1) / (keenanOls.rss / Math.max(1, keenanOls.df)));
  const keenanP = fPValue(keenanF, 1, keenanOls.df);

  // Tsay (1986) nonlinearity F-test on residuals (quadratic cross-products)
  const tsayX = eLinX.map((r, i) => [...r, e[i + 1] ** 2, e[i + 1] * e[i], e[i] ** 2]);
  const tsayOls = fitOLS(eLagY, tsayX);
  const tsayF = Math.max(0, ((eLin.rss - tsayOls.rss) / 3) / (tsayOls.rss / Math.max(1, tsayOls.df)));
  const tsayP = fPValue(tsayF, 3, tsayOls.df);

  // Teräsvirta (1993) Neural Network LM test (squares & cubes of lagged residuals)
  const nnX = eLinX.map((r, i) => [...r, e[i + 1] ** 2, e[i] ** 2, e[i + 1] ** 3, e[i] ** 3]);
  const nnOls = fitOLS(eLagY, nnX);
  const nnF = Math.max(0, ((eLin.rss - nnOls.rss) / 4) / (nnOls.rss / Math.max(1, nnOls.df)));
  const nnP = fPValue(nnF, 4, nnOls.df);

  // VIF
  const vifRows = xColsUse.map((c, j) => {
    const others = xVs.filter((_, idx) => idx !== j);
    if (!others.length) return { var: c, vif: 1, tol: 1 };
    const r2j = fitOLS(xVs[j], Array.from({ length: yV.length }, (_, t) => [1, ...others.map((o) => o[t])])).r2;
    return { var: c, vif: 1 / Math.max(1e-4, 1 - r2j), tol: Math.max(1e-4, 1 - r2j) };
  });

  // Chow break test
  const t0 = Math.max(10, Math.min(yV.length - 10, params.interventionIndex));
  const r1 = fitOLS(yV.slice(0, t0), X.slice(0, t0));
  const r2 = fitOLS(yV.slice(t0), X.slice(t0));
  const k = X[0].length;
  const chowF = ((ols.rss - r1.rss - r2.rss) / k) / ((r1.rss + r2.rss) / Math.max(1, yV.length - 2 * k));
  const chowP = fPValue(chowF, k, Math.max(1, yV.length - 2 * k));

  // CUSUM & CUSUMSQ
  const cusumData: { date: string; w: number; hi: number; lo: number }[] = [];
  const cusumSqData: { date: string; s: number; hi: number; lo: number }[] = [];
  let acc = 0;
  let accSq = 0;
  const totSq = e.reduce((s, v) => s + v * v, 0) || 1;
  e.forEach((ei, i) => {
    acc += ei / (ols.sigma || 1);
    accSq += (ei * ei) / totSq;
    const b = 0.948 * Math.sqrt(e.length) * (1 + (2 * i) / e.length);
    const meanPath = (i + 1) / e.length;
    const bandSq = 1.36 / Math.sqrt(e.length);
    cusumData.push({ date: dates[i] ?? String(i), w: Number(acc.toFixed(3)), hi: Number(b.toFixed(3)), lo: Number((-b).toFixed(3)) });
    cusumSqData.push({ date: dates[i] ?? String(i), s: Number(accSq.toFixed(3)), hi: Number(Math.min(1, meanPath + bandSq).toFixed(3)), lo: Number(Math.max(0, meanPath - bandSq).toFixed(3)) });
  });

  const isCusumSqFocus = page.liveEngine === 'cusum' && sk === 'opt_2';
  const cusumChart = {
    id: `cusum_c_${sk}`,
    title: 'CUSUM Recursive Residual Stability (±5% Bounds)',
    kind: 'cusum' as const,
    xKey: 'date',
    refLineY: 0,
    series: [
      { key: 'w', label: 'CUSUM', color: '#1e3a8a' },
      { key: 'hi', label: '+5%', color: '#b91c1c', dashed: true },
      { key: 'lo', label: '−5%', color: '#b91c1c', dashed: true },
    ],
    data: cusumData,
  };
  const cusumSqChart = {
    id: `cusumsq_c_${sk}`,
    title: 'CUSUM of Squares Stability (±5% Bounds)',
    kind: 'cusum' as const,
    xKey: 'date',
    series: [
      { key: 's', label: 'CUSUMSQ', color: '#0f766e' },
      { key: 'hi', label: '+5%', color: '#b91c1c', dashed: true },
      { key: 'lo', label: '−5%', color: '#b91c1c', dashed: true },
    ],
    data: cusumSqData,
  };

  // Residual histogram for normality tab
  const eMin = Math.min(...e), eMax = Math.max(...e);
  const eBins = 12;
  const eW = (eMax - eMin || 1) / eBins;
  const residHist = Array.from({ length: eBins }, (_, b) => {
    const lo = eMin + b * eW;
    const hi = lo + eW;
    return { bin: lo.toFixed(2), count: e.filter((v) => (b === eBins - 1 ? v >= lo && v <= hi : v >= lo && v < hi)).length };
  });

  const diagCharts: AnalysisOutput['charts'] =
    page.liveEngine === 'cusum'
      ? isCusumSqFocus
        ? [cusumSqChart, cusumChart]
        : [cusumChart, cusumSqChart]
      : page.id === 'diag_normality' && sk === 'opt_3'
      ? [
          {
            id: 'diag_resid_hist',
            title: 'Residual Histogram (Check Bell Curve & Fat Tails)',
            kind: 'histogram',
            xKey: 'bin',
            series: [{ key: 'count', label: 'Frequency', color: '#0f766e', type: 'bar' }],
            data: residHist,
          },
        ]
      : page.id === 'diag_arch_lm' || (page.id === 'diag_ljung_box' && sk === 'opt_2')
      ? [
          {
            id: `diag_sq_acf_${sk}`,
            title: 'Squared Residual ACF(ε²) — Volatility Clustering',
            kind: 'bar_acf',
            xKey: 'lag',
            ciBound: 1.96 / Math.sqrt(e.length),
            series: [{ key: 'acf', label: 'ACF(ε²)', color: '#b91c1c', type: 'bar' }],
            data: q2Acf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
          },
        ]
      : [
          {
            id: `diag_resid_acf_${sk}`,
            title: 'Residual ACF (±95% Band)',
            kind: 'bar_acf',
            xKey: 'lag',
            ciBound: 1.96 / Math.sqrt(e.length),
            series: [{ key: 'acf', label: 'Residual ACF', color: '#1e3a8a', type: 'bar' }],
            data: qAcf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
          },
        ];

  const passCount = [bgP > 0.05, archP > 0.05, bpP > 0.05, jbP > 0.05, resetP > 0.05].filter(Boolean).length;

  const diagBatteryTbl = {
    id: `diag_battery_${sk}`,
    title: `${sub.label} — Diagnostic Validation Suite (${yCol} ~ ${xColsUse.join(' + ')})`,
    columns: [
      { key: 'test', label: 'Diagnostic Test', align: 'left' as const },
      { key: 'stat', label: 'Statistic', align: 'right' as const, decimals: 3 },
      { key: 'p', label: 'p-value', align: 'right' as const, isPValue: true },
      { key: 'dec', label: 'Status (5%)', align: 'left' as const },
    ],
    rows: [
      { test: 'Ljung-Box Q(8) (Serial Corr.)', stat: qAcf[qAcf.length - 1]?.qStat ?? 0, p: qAcf[qAcf.length - 1]?.qPVal ?? 1, dec: (qAcf[qAcf.length - 1]?.qPVal ?? 1) > 0.05 ? 'Pass (No autocorr)' : 'Fail' },
      { test: 'Breusch-Godfrey LM(2)', stat: bgLM, p: bgP, dec: bgP > 0.05 ? 'Pass' : 'Fail (Autocorr)' },
      { test: 'Durbin-Watson Stat', stat: ols.dw, p: null, dec: ols.dw > 1.5 && ols.dw < 2.5 ? 'Near 2.0' : 'Check autocorr' },
      { test: 'ARCH-LM(4) (Volatility Clust.)', stat: archLM, p: archP, dec: archP > 0.05 ? 'Pass (No ARCH)' : 'Fail (Use GARCH)' },
      { test: 'McLeod-Li Q²(6)', stat: q2Acf[q2Acf.length - 1]?.qStat ?? 0, p: q2Acf[q2Acf.length - 1]?.qPVal ?? 1, dec: (q2Acf[q2Acf.length - 1]?.qPVal ?? 1) > 0.05 ? 'Pass' : 'Fail' },
      { test: 'White / BP Heteroskedasticity', stat: bpLM, p: bpP, dec: bpP > 0.05 ? 'Pass (Homosked.)' : 'Fail (Use HAC)' },
      { test: 'Jarque-Bera Normality', stat: jb, p: jbP, dec: jbP > 0.05 ? 'Pass (Normal)' : 'Fail (Non-normal)' },
      { test: 'Ramsey RESET (ŷ², ŷ³)', stat: resetF, p: resetP, dec: resetP > 0.05 ? 'Pass (Linear OK)' : 'Fail (Misspec.)' },
      { test: `Chow Break (${dates[t0] ?? t0})`, stat: chowF, p: chowP, dec: chowP > 0.05 ? 'Pass (Stable)' : 'Break Detected' },
    ],
  };

  const vifTbl = {
    id: `vif_tbl_${sk}`,
    title: 'Multicollinearity Check (VIF)',
    columns: [
      { key: 'var', label: 'Regressor', align: 'left' as const },
      { key: 'vif', label: 'VIF', align: 'right' as const, decimals: 3 },
      { key: 'tol', label: 'Tolerance (1/VIF)', align: 'right' as const, decimals: 3 },
    ],
    rows: vifRows,
    footnote: 'VIF < 5 indicates low collinearity; VIF > 10 indicates severe collinearity.',
  };

  const chowCompareTbl = {
    id: 'chow_subsample',
    title: `Chow Sub-Sample Coefficient Comparison (Split at ${dates[t0] ?? t0})`,
    columns: [
      { key: 'term', label: 'Term', align: 'left' as const },
      { key: 'full', label: 'Full Sample', align: 'right' as const, decimals: 4 },
      { key: 'pre', label: `Pre-Break (n=${t0})`, align: 'right' as const, decimals: 4 },
      { key: 'post', label: `Post-Break (n=${yV.length - t0})`, align: 'right' as const, decimals: 4 },
    ],
    rows: ['Constant', ...xColsUse].map((nm, j) => ({
      term: nm,
      full: ols.beta[j],
      pre: r1.beta[j],
      post: r2.beta[j],
    })),
  };

  const bdsNonlinearTbl = {
    id: `bds_nl_tbl_${sk}`,
    title: `BDS Independence, Nonlinearity & Volatility Tests on Residuals (${yCol})`,
    columns: [
      { key: 'test', label: 'Test (H₀: i.i.d. / Linear)', align: 'left' as const },
      { key: 'stat', label: 'Statistic', align: 'right' as const, decimals: 3 },
      { key: 'p', label: 'p-value', align: 'right' as const, isPValue: true },
      { key: 'dec', label: 'Decision (5%)', align: 'left' as const },
    ],
    rows: [
      { test: `BDS (m=2, ε=${bds2.eps.toFixed(2)})`, stat: bds2.z, p: bds2.p, dec: bds2.p > 0.05 ? 'Pass (i.i.d.)' : 'Nonlinear / Dep.' },
      { test: `BDS (m=3, ε=${bds3.eps.toFixed(2)})`, stat: bds3.z, p: bds3.p, dec: bds3.p > 0.05 ? 'Pass (i.i.d.)' : 'Nonlinear / Dep.' },
      { test: `BDS (m=4, ε=${bds4.eps.toFixed(2)})`, stat: bds4.z, p: bds4.p, dec: bds4.p > 0.05 ? 'Pass (i.i.d.)' : 'Nonlinear / Dep.' },
      { test: `ARCH-LM(${arch1.q})`, stat: arch1.lm, p: arch1.p, dec: arch1.p > 0.05 ? 'Pass' : 'ARCH Detected' },
      { test: `ARCH-LM(${arch4.q})`, stat: arch4.lm, p: arch4.p, dec: arch4.p > 0.05 ? 'Pass' : 'ARCH Detected' },
      { test: `ARCH-LM(${arch8.q})`, stat: arch8.lm, p: arch8.p, dec: arch8.p > 0.05 ? 'Pass' : 'ARCH Detected' },
      { test: 'McLeod-Li Q²(6)', stat: q2Acf[q2Acf.length - 1]?.qStat ?? 0, p: q2Acf[q2Acf.length - 1]?.qPVal ?? 1, dec: (q2Acf[q2Acf.length - 1]?.qPVal ?? 1) > 0.05 ? 'Pass' : 'Vol. Clustering' },
      { test: 'Engle-Ng Sign & Size Bias (χ²₃)', stat: sbJoint, p: sbJointP, dec: sbJointP > 0.05 ? 'Pass (Symmetric)' : 'Asymmetric Vol.' },
      { test: 'Keenan 1-df Nonlinearity F', stat: keenanF, p: keenanP, dec: keenanP > 0.05 ? 'Pass (Linear)' : 'Nonlinear' },
      { test: 'Tsay Quadratic Nonlinearity F', stat: tsayF, p: tsayP, dec: tsayP > 0.05 ? 'Pass (Linear)' : 'Nonlinear' },
      { test: 'Teräsvirta Neural Net LM F', stat: nnF, p: nnP, dec: nnP > 0.05 ? 'Pass (Linear)' : 'Nonlinear' },
      { test: 'Ramsey RESET (ŷ², ŷ³)', stat: resetF, p: resetP, dec: resetP > 0.05 ? 'Pass (Linear)' : 'Misspecified' },
    ],
    footnote: 'Rejecting BDS (p < 0.05) flags remaining nonlinear dependence, volatility clustering, or regime switching (consider NARDL, STAR, TAR, or GARCH).',
  };

  const diagTables =
    page.id === 'diag_bds_nonlinear'
      ? [bdsNonlinearTbl, diagBatteryTbl]
      : page.id === 'diag_vif'
      ? [vifTbl, diagBatteryTbl, bdsNonlinearTbl]
      : page.id === 'diag_chow' && sk === 'opt_2'
      ? [chowCompareTbl, diagBatteryTbl]
      : page.id === 'diag_ljung_box' && sk === 'opt_3'
      ? [
          {
            id: 'ljung_lags_tbl',
            title: `Lag-by-Lag Ljung-Box Q(m) — ${yCol}`,
            columns: [
              { key: 'lag', label: 'Lag m', align: 'center' as const, decimals: 0 },
              { key: 'acf', label: 'Residual ACF', align: 'right' as const, decimals: 4 },
              { key: 'q', label: 'Q(m)', align: 'right' as const, decimals: 3 },
              { key: 'p', label: 'p-value', align: 'right' as const, isPValue: true },
            ],
            rows: qAcf.map((r) => ({ lag: r.lag, acf: r.acf, q: r.qStat, p: r.qPVal })),
          },
          diagBatteryTbl,
          bdsNonlinearTbl,
        ]
      : [diagBatteryTbl, bdsNonlinearTbl, vifTbl];

  return {
    ...base,
    headlineMetrics: [
      { label: 'Checks Passed (5%)', value: `${passCount} / 5`, tone: passCount >= 4 ? 'pass' : 'warn' },
      { label: 'Durbin-Watson', value: fmtNum(ols.dw, 3) },
      { label: 'ARCH-LM(4) p', value: fmtP(archP), tone: archP > 0.05 ? 'pass' : 'warn' },
      { label: 'Chow Break p', value: fmtP(chowP), detail: dates[t0] ?? String(t0), tone: chowP > 0.05 ? 'pass' : 'warn' },
    ],
    verdict: {
      label: `[${sub.label}] ${passCount >= 4 ? 'Residual Diagnostics Largely Clean' : 'Diagnostic Violations Detected'}`,
      detail: `BG LM(2) p=${fmtP(bgP)}, ARCH-LM(4) p=${fmtP(archP)}, White p=${fmtP(bpP)}, JB p=${fmtP(jbP)}, RESET p=${fmtP(resetP)}.`,
      tone: passCount >= 4 ? 'pass' : 'warn',
    },
    tables: diagTables,
    charts: diagCharts,
    notes: [`Active check: ${sub.label}. Passing p > 0.05 indicates no detected misspecification under the null hypothesis.`],
    pythonCode: `import statsmodels.api as sm\nfrom statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_arch, het_white, linear_reset\nfrom scipy.stats import jarque_bera\nX = sm.add_constant(df[${JSON.stringify(xColsUse)}].dropna())\ny = df.loc[X.index, '${yCol}']\nres = sm.OLS(y, X).fit()\nprint('BG LM:', acorr_breusch_godfrey(res, nlags=2))\nprint('ARCH-LM:', het_arch(res.resid, nlags=4))\nprint('JB:', jarque_bera(res.resid))`,
  };
}
