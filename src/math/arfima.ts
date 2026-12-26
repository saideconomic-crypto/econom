import { AnalysisOutput, CatalogPage, Dataset, ModelParams } from '../types';
import { getNumericSeries } from '../utils/fileParsers';
import {
  alignSeries,
  chi2PValue,
  cleanSeries,
  computeACF,
  computePeriodogram,
  fitHuberIRLS,
  fitOLS,
  fmtNum,
  fmtP,
  mean,
  nelderMead,
  stars,
  std,
  tTwoSidedP,
} from './core';

export function fracWeights(d: number, maxK: number): number[] {
  const w: number[] = [1];
  for (let k = 1; k < maxK; k++) {
    const next = (w[k - 1] * (k - 1 - d)) / k;
    w.push(next);
    if (Math.abs(next) < 1e-6 && k > 20) break;
  }
  return w;
}

export function applyFracDiff(y: number[], d: number, maxK = 120): number[] {
  const w = fracWeights(d, Math.min(maxK, y.length));
  const out = new Array(y.length).fill(0);
  for (let t = 0; t < y.length; t++) {
    let s = 0;
    const lim = Math.min(t + 1, w.length);
    for (let k = 0; k < lim; k++) s += w[k] * y[t - k];
    out[t] = s;
  }
  return out;
}

export function estimateGPH(y: number[], power = 0.55): { d: number; se: number; t: number; p: number; m: number } {
  const n = y.length;
  const pg = computePeriodogram(y);
  const m = Math.max(8, Math.min(pg.length - 1, Math.floor(n ** power)));
  const yReg: number[] = [];
  const xReg: number[][] = [];
  for (let j = 0; j < m; j++) {
    const omega = pg[j].freq;
    const pwr = Math.max(1e-12, pg[j].power);
    yReg.push(Math.log(pwr));
    xReg.push([1, -Math.log(4 * Math.sin(omega / 2) ** 2)]);
  }
  const ols = fitOLS(yReg, xReg);
  const d = Math.max(-0.49, Math.min(0.49, ols.beta[1]));
  const sxx = xReg.reduce((s, r) => s + (r[1] - mean(xReg.map((z) => z[1]))) ** 2, 0) || 1;
  const se = Math.sqrt((Math.PI * Math.PI) / 6 / sxx);
  const t = d / (se || 1e-9);
  return { d, se, t, p: tTwoSidedP(t, m - 2), m };
}

export function estimateWhittleD(y: number[]): number {
  const pg = computePeriodogram(y);
  const m = Math.max(12, Math.floor(pg.length * 0.65));
  let bestD = 0;
  let bestLoss = Infinity;
  for (let d = -0.45; d <= 0.48; d += 0.01) {
    let sumLnF = 0;
    let sumRatio = 0;
    for (let j = 0; j < m; j++) {
      const f = Math.max(1e-10, (4 * Math.sin(pg[j].freq / 2) ** 2) ** (-d));
      sumLnF += Math.log(f);
      sumRatio += pg[j].power / f;
    }
    const loss = sumLnF / m + Math.log(Math.max(1e-12, sumRatio / m));
    if (loss < bestLoss) {
      bestLoss = loss;
      bestD = d;
    }
  }
  return Number(bestD.toFixed(3));
}

export function estimateHurstRS(y: number[]): number {
  const n = y.length;
  const scales: number[] = [];
  const rsVals: number[] = [];
  const winSizes = [10, 16, 24, 36, 48, 64, 96].filter((w) => w <= Math.floor(n / 2));
  for (const w of winSizes) {
    const blocks = Math.floor(n / w);
    const rsBlock: number[] = [];
    for (let b = 0; b < blocks; b++) {
      const seg = y.slice(b * w, (b + 1) * w);
      const m = mean(seg);
      let acc = 0, minA = 0, maxA = 0;
      for (const v of seg) {
        acc += v - m;
        if (acc < minA) minA = acc;
        if (acc > maxA) maxA = acc;
      }
      const s = std(seg, 0);
      if (s > 1e-10) rsBlock.push((maxA - minA) / s);
    }
    if (rsBlock.length) {
      scales.push(Math.log(w));
      rsVals.push(Math.log(mean(rsBlock)));
    }
  }
  if (scales.length < 2) return 0.5;
  const ols = fitOLS(rsVals, scales.map((x) => [1, x]));
  return Math.max(0.05, Math.min(0.99, ols.beta[1]));
}

function differenceVec(y: number[], d: number): number[] {
  let out = [...y];
  for (let i = 0; i < d; i++) {
    const next: number[] = [];
    for (let t = 1; t < out.length; t++) next.push(out[t] - out[t - 1]);
    out = next;
  }
  return out;
}

export function fitARMA_CSS(
  y: number[],
  p: number,
  q: number,
  robust = false
): {
  c: number;
  ar: number[];
  ma: number[];
  residuals: number[];
  fitted: number[];
  sigma: number;
  aic: number;
  bic: number;
  logLik: number;
  se: number[];
} {
  const n = y.length;
  const m = mean(y);
  const start = Math.max(p, q, 1);

  if (p === 0 && q === 0) {
    const res = y.map((v) => v - m);
    const sig = std(res, 1) || 1e-6;
    const ll = -0.5 * n * (Math.log(2 * Math.PI * sig * sig) + 1);
    return {
      c: m,
      ar: [],
      ma: [],
      residuals: res,
      fitted: y.map(() => m),
      sigma: sig,
      aic: -2 * ll + 2,
      bic: -2 * ll + Math.log(n),
      logLik: ll,
      se: [sig / Math.sqrt(n)],
    };
  }

  // Fit AR(p) initial estimate
  const arY: number[] = [];
  const arX: number[][] = [];
  for (let t = Math.max(p, 1); t < n; t++) {
    arY.push(y[t]);
    arX.push([1, ...Array.from({ length: p }, (_, i) => y[t - i - 1])]);
  }
  const arFit = p > 0 ? (robust ? fitHuberIRLS(arY, arX) : fitOLS(arY, arX)) : null;

  if (q === 0 && arFit) {
    const fullFitted = [...y.slice(0, start), ...arFit.fitted.slice(Math.max(0, start - Math.max(p, 1)))];
    const fullRes = y.map((v, i) => v - (fullFitted[i] ?? m));
    const sig = arFit.sigma;
    return {
      c: arFit.beta[0],
      ar: arFit.beta.slice(1),
      ma: [],
      residuals: fullRes,
      fitted: fullFitted,
      sigma: sig,
      aic: arFit.aic,
      bic: arFit.bic,
      logLik: arFit.logLik,
      se: arFit.se,
    };
  }

  // Hannan-Rissanen 2-step + Nelder-Mead CSS refinement for ARMA(p,q)
  const arInit = arFit ? arFit.beta.slice(1).map((v) => Math.max(-0.85, Math.min(0.85, v))) : new Array(p).fill(0);
  const cInit = arFit ? arFit.beta[0] : m;
  const maInit = new Array(q).fill(0.05);

  const computeRes = (params: number[]) => {
    const c = params[0];
    const ar = params.slice(1, 1 + p);
    const ma = params.slice(1 + p);
    const eps = new Array(n).fill(0);
    const fit = new Array(n).fill(m);
    let penalty = 0;
    const arSum = ar.reduce((s, v) => s + Math.abs(v), 0);
    const maSum = ma.reduce((s, v) => s + Math.abs(v), 0);
    if (arSum >= 0.98) penalty += 1e4 * (arSum - 0.98) ** 2;
    if (maSum >= 0.98) penalty += 1e4 * (maSum - 0.98) ** 2;
    let rss = 0;
    for (let t = start; t < n; t++) {
      let pred = c;
      for (let i = 0; i < p; i++) pred += ar[i] * y[t - i - 1];
      for (let j = 0; j < q; j++) pred += ma[j] * eps[t - j - 1];
      fit[t] = pred;
      eps[t] = y[t] - pred;
      if (robust) {
        const ae = Math.abs(eps[t]);
        const thresh = 1.345 * (std(y) || 1);
        rss += ae <= thresh ? eps[t] * eps[t] : 2 * thresh * ae - thresh * thresh;
      } else {
        rss += eps[t] * eps[t];
      }
    }
    return { eps, fit, rss, obj: rss + penalty };
  };

  const opt = nelderMead((x) => computeRes(x).obj, [cInit, ...arInit, ...maInit], 180, 0.08);
  const final = computeRes(opt);
  const effN = Math.max(1, n - start);
  const k = 1 + p + q;
  const sig = Math.sqrt(final.rss / Math.max(1, effN - k)) || 1e-6;
  const ll = -0.5 * effN * (Math.log(2 * Math.PI * (final.rss / effN)) + 1);

  // Finite-difference approximate standard errors via diagonal Fisher info
  const se = opt.map((_, idx) => {
    const h = 1e-4;
    const p1 = [...opt]; p1[idx] += h;
    const p2 = [...opt]; p2[idx] -= h;
    const d2 = (computeRes(p1).rss - 2 * final.rss + computeRes(p2).rss) / (h * h);
    const info = d2 / (2 * sig * sig);
    return info > 1e-6 ? 1 / Math.sqrt(info) : sig / Math.sqrt(effN);
  });

  return {
    c: opt[0],
    ar: opt.slice(1, 1 + p),
    ma: opt.slice(1 + p),
    residuals: final.eps,
    fitted: final.fit,
    sigma: sig,
    aic: -2 * ll + 2 * k,
    bic: -2 * ll + k * Math.log(effN),
    logLik: ll,
    se,
  };
}

function theoreticalFracAcf(d: number, maxLag: number): number[] {
  const out: number[] = [];
  if (Math.abs(d) < 1e-5) return new Array(maxLag).fill(0);
  // rho_1 = d / (1 - d), rho_k = rho_{k-1} * (k - 1 + d) / (k - d)
  let r = d / (1 - d);
  out.push(r);
  for (let k = 2; k <= maxLag; k++) {
    r = (r * (k - 1 + d)) / (k - d);
    out.push(Math.max(-0.99, Math.min(0.99, r)));
  }
  return out;
}

function forecastARFIMA(
  yCentered: number[],
  w: number[],
  d: number,
  ar: number[],
  ma: number[],
  eps: number[],
  horizon: number,
  meanLevel: number,
  sigma: number
): { mean: number[]; lo80: number[]; hi80: number[]; lo95: number[]; hi95: number[] } {
  const wHist = [...w];
  const eHist = [...eps];
  const yHist = [...yCentered];
  const weights = fracWeights(d, Math.min(120, yHist.length + horizon));

  const fcMean: number[] = [];
  const lo80: number[] = [];
  const hi80: number[] = [];
  const lo95: number[] = [];
  const hi95: number[] = [];

  for (let h = 1; h <= horizon; h++) {
    let wHat = 0;
    for (let i = 0; i < ar.length; i++) wHat += ar[i] * (wHist[wHist.length - 1 - i] ?? 0);
    for (let j = 0; j < ma.length; j++) wHat += ma[j] * (eHist[eHist.length - 1 - j] ?? 0);
    wHist.push(wHat);
    eHist.push(0);

    // Invert fractional filter: y_T+h = w_T+h - sum_{k>=1} pi_k y_{T+h-k}
    let yHat = wHat;
    const lim = Math.min(yHist.length, weights.length - 1);
    for (let k = 1; k <= lim; k++) {
      yHat -= weights[k] * yHist[yHist.length - k];
    }
    yHist.push(yHat);
    const val = yHat + meanLevel;
    const seH = sigma * Math.sqrt(h ** (1 + Math.max(0, d) * 0.65));
    fcMean.push(val);
    lo80.push(val - 1.2816 * seH);
    hi80.push(val + 1.2816 * seH);
    lo95.push(val - 1.96 * seH);
    hi95.push(val + 1.96 * seH);
  }

  return { mean: fcMean, lo80, hi80, lo95, hi95 };
}

function profileCSSD(y: number[], p: number, q: number): number {
  let bestD = 0;
  let bestRss = Infinity;
  for (let d = -0.4; d <= 0.46; d += 0.04) {
    const w = applyFracDiff(y, d);
    const fit = fitARMA_CSS(w.slice(10), p, q);
    const rss = fit.residuals.reduce((s, e) => s + e * e, 0);
    if (rss < bestRss) {
      bestRss = rss;
      bestD = d;
    }
  }
  return Number(bestD.toFixed(3));
}

function subKey(subOptionId: string): string {
  const idx = subOptionId.indexOf('__');
  return idx >= 0 ? subOptionId.slice(idx + 2) : subOptionId;
}

function seasonalDiffVec(y: number[], s: number, D: number): number[] {
  let out = [...y];
  for (let d = 0; d < D; d++) {
    if (out.length <= s + 2) break;
    const next: number[] = [];
    for (let t = s; t < out.length; t++) next.push(out[t] - out[t - s]);
    out = next;
  }
  return out;
}

function fitTukeyIRLS(y: number[], X: number[][], maxIter = 20): ReturnType<typeof fitOLS> & { weights: number[] } {
  let res = fitOLS(y, X);
  let weights = y.map(() => 1);
  for (let it = 0; it < maxIter; it++) {
    const absE = res.residuals.map(Math.abs).sort((a, b) => a - b);
    const medAbs = absE[Math.floor(absE.length / 2)] || 1e-6;
    const scale = 1.4826 * medAbs || res.sigma || 1e-6;
    const c = 4.685;
    weights = res.residuals.map((e) => {
      const u = e / (c * scale);
      return Math.abs(u) >= 1 ? 1e-4 : (1 - u * u) ** 2;
    });
    const next = fitOLS(y, X, { weights });
    const diff = next.beta.reduce((s, b, j) => s + Math.abs(b - res.beta[j]), 0);
    res = next;
    if (diff < 1e-5) break;
  }
  return { ...res, weights };
}

function fitSimpleGarch(eps: number[], mode: 'garch' | 'egarch' | 'figarch') {
  const var0 = std(eps, 0) ** 2 || 1e-4;
  const evalObj = (par: number[]) => {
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
          h = w + a * eps[t - 1] ** 2 + b * h;
        }
      }
      if (h <= 1e-8 || !Number.isFinite(h)) return 1e9;
      nll += 0.5 * (Math.log(2 * Math.PI * h) + (eps[t] * eps[t]) / h);
    }
    if (mode !== 'egarch' && (w <= 0 || a < 0 || b < 0 || a + b >= 0.999)) return 1e9;
    if (mode === 'egarch' && Math.abs(b) >= 0.995) return 1e9;
    return nll;
  };
  const init = mode === 'egarch' ? [0.02, 0.16, 0.88, -0.08] : mode === 'figarch' ? [var0 * 0.04, 0.14, 0.84, 0.35] : [var0 * 0.06, 0.1, 0.82, 0];
  const opt = nelderMead(evalObj, init, 180, 0.12);
  const [w, a, b, g] = opt;
  const hSeries: number[] = [];
  let h = var0;
  for (let t = 0; t < eps.length; t++) {
    if (t > 0) {
      if (mode === 'egarch') {
        const z = eps[t - 1] / Math.sqrt(Math.max(1e-8, h));
        h = Math.exp(Math.max(-10, Math.min(10, w + b * Math.log(Math.max(1e-8, h)) + a * (Math.abs(z) - Math.sqrt(2 / Math.PI)) + g * z)));
      } else {
        h = Math.max(1e-6, w + a * eps[t - 1] ** 2 + b * h);
      }
    }
    hSeries.push(h);
  }
  const ll = -evalObj(opt);
  const persist = mode === 'egarch' ? b : a + b;
  const volD = mode === 'figarch' ? Math.max(0.05, Math.min(0.49, estimateGPH(eps.map((e) => e * e)).d)) : 0;
  return { w, a, b, g, hSeries, ll, persist, volD, var0 };
}

export function runArimaFamilyEngine(
  page: CatalogPage,
  subOptionId: string,
  dataset: Dataset,
  params: ModelParams
): AnalysisOutput {
  const yCol = params.yCol || dataset.numericColumns[0];
  const exogCols = params.exogCols.filter((c) => c !== yCol && dataset.numericColumns.includes(c));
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
    variablesUsed: { y: yCol, exog: exogCols, dateCol: dataset.dateColumn },
    parameters: {
      p: params.p,
      d: params.d,
      q: params.q,
      P: params.P,
      D: params.D,
      Q: params.Q,
      seasonalPeriod: params.seasonalPeriod,
      dMode: params.dMode,
      fixedD: params.fixedD,
      horizon: params.horizon,
    },
  };

  // ---------------- ARFIMA & ARFIMA-GARCH ----------------
  if (page.liveEngine === 'arfima') {
    const isArfimaGarch = page.id === 'arfima_garch';
    const yMean = mean(y);
    const yc = y.map((v) => v - yMean);
    const gph = estimateGPH(yc);
    const whittleD = estimateWhittleD(yc);
    const hurst = estimateHurstRS(yc);
    const cssD = profileCSSD(yc, params.p, params.q);

    // Tab-specific fractional d mode override for ARFIMA page
    const activeDMode: ModelParams['dMode'] = isArfimaGarch
      ? params.dMode
      : sk === 'opt_1'
      ? 'gph'
      : sk === 'opt_2'
      ? 'whittle'
      : sk === 'opt_3'
      ? 'css_grid'
      : sk === 'opt_4'
      ? 'fixed'
      : params.dMode;

    // For ARFIMA-GARCH
    if (isArfimaGarch) {
      const volMode: 'garch' | 'egarch' | 'figarch' =
        sk === 'opt_2' ? 'egarch' : sk === 'opt_4' ? 'figarch' : 'garch';
      const includeX = sk === 'opt_3';
      const activeExog = exogCols.length ? exogCols : dataset.numericColumns.filter((c) => c !== yCol).slice(0, 2);

      let residSource = yc;
      let regNote = '';
      let exogRows: Record<string, string | number | null>[] = [];
      let dEst = activeDMode === 'fixed' ? params.fixedD : activeDMode === 'whittle' ? whittleD : activeDMode === 'css_grid' ? cssD : gph.d;

      if (includeX && activeExog.length > 0) {
        const aligned = alignSeries([getNumericSeries(dataset, yCol), ...activeExog.map((c) => getNumericSeries(dataset, c))]);
        const yV = aligned[0];
        const xV = aligned.slice(1);
        const X = Array.from({ length: yV.length }, (_, t) => [1, ...xV.map((col) => col[t])]);
        const ols = fitOLS(yV, X);
        dEst = estimateGPH(ols.residuals).d;
        const yF = applyFracDiff(yV, dEst);
        const onesF = applyFracDiff(new Array(yV.length).fill(1), dEst);
        const Xf = Array.from({ length: yV.length }, (_, t) => [onesF[t], ...xV.map((col) => applyFracDiff(col, dEst)[t])]);
        const fgls = fitOLS(yF.slice(6), Xf.slice(6));
        residSource = yV.map((yi, t) => yi - X[t].reduce((s, v, j) => s + v * fgls.beta[j], 0));
        regNote = ` with exogenous regressors (${activeExog.join(', ')})`;
        exogRows = activeExog.map((col, j) => ({
          term: `Exog β: ${col}`,
          coef: fgls.beta[j + 1],
          se: fgls.se[j + 1],
          tStat: fgls.tStats[j + 1],
          pVal: fgls.pValues[j + 1],
        }));
      }

      const w = applyFracDiff(residSource, dEst);
      const arma = fitARMA_CSS(w, params.p, params.q);
      const garch = fitSimpleGarch(arma.residuals.slice(Math.max(params.p, params.q, 1)), volMode);
      const specLabel =
        sk === 'opt_2'
          ? 'ARFIMA-EGARCH(1,1)'
          : sk === 'opt_3'
          ? 'ARFIMAX-GARCH(1,1)'
          : sk === 'opt_4'
          ? 'ARFIMA-FIGARCH(1,d_v,1)'
          : 'ARFIMA-GARCH(1,1)';

      const halfLife = garch.persist > 0 && garch.persist < 1 ? Math.log(0.5) / Math.log(garch.persist) : Infinity;
      return {
        ...base,
        headlineMetrics: [
          { label: 'Specification', value: specLabel.replace('(1,1)', ''), detail: `d=${fmtNum(dEst, 3)}` },
          { label: 'Mean Fractional d', value: fmtNum(dEst, 4), tone: dEst > 0.05 ? 'warn' : 'pass' },
          { label: volMode === 'figarch' ? 'Vol. Memory d_v' : 'Vol. Persistence', value: fmtNum(volMode === 'figarch' ? garch.volD : garch.persist, 4) },
          { label: 'Joint LogLik', value: fmtNum(arma.logLik + garch.ll, 1), detail: Number.isFinite(halfLife) ? `HL ${fmtNum(halfLife, 1)}p` : 'IGARCH' },
        ],
        verdict: {
          label: `${specLabel} Estimated${regNote}`,
          detail: `Mean ARFIMA(${params.p},${fmtNum(dEst, 3)},${params.q}) + ${volMode.toUpperCase()} variance. Persistence = ${fmtNum(garch.persist, 3)}.`,
          tone: garch.persist < 0.98 ? 'pass' : 'warn',
        },
        tables: [
          {
            id: `ag_mean_${sk}`,
            title: `${specLabel} — Mean & Variance Parameters`,
            columns: [
              { key: 'term', label: 'Parameter', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
              { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
              { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: [
              { term: `Mean Fractional d (${activeDMode.toUpperCase()})`, coef: dEst, se: gph.se, tStat: dEst / (gph.se || 1), pVal: tTwoSidedP(dEst / (gph.se || 1), gph.m - 2) },
              ...exogRows,
              ...arma.ar.map((v, i) => ({ term: `AR(${i + 1}) φ_${i + 1}`, coef: v, se: arma.se[1 + i] ?? null, tStat: v / (arma.se[1 + i] || 1), pVal: tTwoSidedP(v / (arma.se[1 + i] || 1), y.length - 5) })),
              ...arma.ma.map((v, j) => ({ term: `MA(${j + 1}) θ_${j + 1}`, coef: v, se: arma.se[1 + params.p + j] ?? null, tStat: v / (arma.se[1 + params.p + j] || 1), pVal: tTwoSidedP(v / (arma.se[1 + params.p + j] || 1), y.length - 5) })),
              { term: 'Variance ω', coef: garch.w, se: null, tStat: null, pVal: null },
              { term: 'Variance α (ARCH)', coef: garch.a, se: null, tStat: null, pVal: null },
              { term: 'Variance β (GARCH)', coef: garch.b, se: null, tStat: null, pVal: null },
              ...(volMode === 'egarch' ? [{ term: 'Leverage γ (Asymmetry)', coef: garch.g, se: null, tStat: null, pVal: null }] : []),
              ...(volMode === 'figarch' ? [{ term: 'Vol. Fractional d_v (GPH e²)', coef: garch.volD, se: null, tStat: null, pVal: null }] : []),
            ],
          },
        ],
        charts: [
          {
            id: `ag_vol_${sk}`,
            title: `${specLabel} — Conditional Volatility σ_t`,
            kind: 'line',
            xKey: 'date',
            series: [{ key: 'sigma', label: 'σ_t = √h_t', color: volMode === 'egarch' ? '#b91c1c' : volMode === 'figarch' ? '#b45309' : '#1e3a8a' }],
            data: garch.hSeries.map((hv, i) => ({ date: dates[Math.min(dates.length - 1, i + Math.max(params.p, params.q, 1))], sigma: Number(Math.sqrt(hv).toFixed(4)) })),
          },
          {
            id: `ag_sq_acf_${sk}`,
            title: 'Squared Mean Residuals ACF (Volatility Memory)',
            kind: 'bar_acf',
            xKey: 'lag',
            ciBound: 1.96 / Math.sqrt(arma.residuals.length),
            series: [{ key: 'acf', label: 'ACF(ε²)', color: '#0f766e', type: 'bar' }],
            data: computeACF(arma.residuals.map((e) => e * e), 12).map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
          },
        ],
        notes: [
          `Active joint specification: ${specLabel}. For full QMLE Student-t/FIGARCH inference, export the generated Python/Streamlit script.`,
        ],
        pythonCode: `from arch import arch_model\nfrom models.arfima_arfimax import fit_arfima\n\nmean_res = fit_arfima(df['${yCol}'], p=${params.p}, q=${params.q}, d_method='${activeDMode}')\nam = arch_model(mean_res['residuals'], vol='${volMode === 'egarch' ? 'EGARCH' : 'Garch'}', p=1, q=1)\nvol_res = am.fit(disp='off')\nprint(vol_res.summary())`,
      };
    }

    const dEst =
      activeDMode === 'fixed'
        ? params.fixedD
        : activeDMode === 'whittle'
        ? whittleD
        : activeDMode === 'css_grid'
        ? cssD
        : gph.d;

    const w = applyFracDiff(yc, dEst);
    const arma = fitARMA_CSS(w, params.p, params.q);
    const resAcf = computeACF(arma.residuals.slice(Math.max(params.p, params.q, 1)), 12);
    const empAcf = computeACF(yc, 16);
    const theoAcf = theoreticalFracAcf(dEst, 16);
    const fc = forecastARFIMA(yc, w, dEst, arma.ar, arma.ma, arma.residuals, params.horizon, yMean, arma.sigma);

    const memLabel =
      dEst >= 0.48
        ? 'Non-stationary long memory (d ≥ 0.5)'
        : dEst > 0.05
        ? 'Stationary long memory (0 < d < 0.5)'
        : dEst < -0.05
        ? 'Anti-persistent intermediate memory (d < 0)'
        : 'Short memory (d ≈ 0)';

    const paramRows: Record<string, string | number | null>[] = [
      { term: `Fractional d (${activeDMode.toUpperCase()})`, coef: dEst, se: activeDMode === 'gph' ? gph.se : null, tStat: activeDMode === 'gph' ? gph.t : null, pVal: activeDMode === 'gph' ? gph.p : null },
      { term: 'Constant (c)', coef: arma.c, se: arma.se[0] ?? null, tStat: arma.c / (arma.se[0] || 1), pVal: tTwoSidedP(arma.c / (arma.se[0] || 1), Math.max(1, y.length - params.p - params.q - 2)) },
    ];
    arma.ar.forEach((v, i) => {
      const se = arma.se[1 + i] ?? arma.sigma / Math.sqrt(y.length);
      const t = v / (se || 1);
      paramRows.push({ term: `AR(${i + 1}) φ_${i + 1}`, coef: v, se, tStat: t, pVal: tTwoSidedP(t, y.length - params.p - params.q - 2) });
    });
    arma.ma.forEach((v, j) => {
      const se = arma.se[1 + params.p + j] ?? arma.sigma / Math.sqrt(y.length);
      const t = v / (se || 1);
      paramRows.push({ term: `MA(${j + 1}) θ_${j + 1}`, coef: v, se, tStat: t, pVal: tTwoSidedP(t, y.length - params.p - params.q - 2) });
    });

    const tail = Math.min(40, y.length);
    const fcChartData: Record<string, number | string | null>[] = [];
    for (let i = y.length - tail; i < y.length; i++) {
      fcChartData.push({ label: dates[i], actual: y[i], forecast: null, lo95: null, hi95: null });
    }
    for (let h = 0; h < params.horizon; h++) {
      fcChartData.push({
        label: `t+${h + 1}`,
        actual: null,
        forecast: Number(fc.mean[h].toFixed(4)),
        lo95: Number(fc.lo95[h].toFixed(4)),
        hi95: Number(fc.hi95[h].toFixed(4)),
      });
    }

    const qLast = resAcf[resAcf.length - 1];
    const compareRows = [
      { est: `${activeDMode === 'gph' ? '▸ ' : ''}GPH Log-Periodogram`, dVal: gph.d, hVal: gph.d + 0.5, note: `m = ${gph.m} freqs, p = ${fmtP(gph.p)} ${stars(gph.p)}` },
      { est: `${activeDMode === 'whittle' ? '▸ ' : ''}Whittle Frequency Approx.`, dVal: whittleD, hVal: whittleD + 0.5, note: 'Grid over [-0.45, 0.48]' },
      { est: `${activeDMode === 'css_grid' ? '▸ ' : ''}Profile CSS Grid`, dVal: cssD, hVal: cssD + 0.5, note: `ARMA(${params.p},${params.q}) residual min` },
      { est: `${activeDMode === 'fixed' ? '▸ ' : ''}Fixed User Order d`, dVal: params.fixedD, hVal: params.fixedD + 0.5, note: 'Manual specification' },
      { est: 'Rescaled Range (R/S)', dVal: hurst - 0.5, hVal: hurst, note: 'Classic Hurst exponent' },
    ];

    const hyperChart = {
      id: `arfima_hyper_${activeDMode}`,
      title: `Empirical vs Theoretical Hyperbolic ACF Decay (d=${fmtNum(dEst, 3)})`,
      kind: 'line' as const,
      xKey: 'lag',
      refLineY: 0,
      series: [
        { key: 'emp', label: 'Empirical ACF', color: '#1e3a8a' },
        { key: 'theo', label: `Theoretical (${activeDMode.toUpperCase()} d=${fmtNum(dEst, 3)})`, color: '#b45309', dashed: true },
      ],
      data: empAcf.map((r, i) => ({ lag: r.lag, emp: Number(r.acf.toFixed(4)), theo: Number(theoAcf[i].toFixed(4)) })),
    };

    const fcChart = {
      id: `arfima_fc_${activeDMode}`,
      title: `ARFIMA(${params.p}, ${fmtNum(dEst, 3)}, ${params.q}) [${activeDMode.toUpperCase()}] — Forecast`,
      kind: 'forecast' as const,
      xKey: 'label',
      series: [
        { key: 'actual', label: 'Observed', color: '#0f172a' },
        { key: 'forecast', label: 'Forecast', color: '#1e3a8a' },
      ],
      data: fcChartData,
    };

    return {
      ...base,
      parameters: { ...base.parameters, dMode: activeDMode },
      headlineMetrics: [
        { label: `Active d (${activeDMode.toUpperCase()})`, value: fmtNum(dEst, 4), tone: dEst > 0.05 && dEst < 0.5 ? 'warn' : dEst >= 0.5 ? 'fail' : 'pass', detail: memLabel.split(' ')[0] },
        { label: 'GPH / Whittle d', value: `${fmtNum(gph.d, 3)} / ${fmtNum(whittleD, 3)}`, detail: `CSS ${fmtNum(cssD, 3)}` },
        { label: 'Implied Hurst H', value: fmtNum(dEst + 0.5, 3), detail: `R/S ${fmtNum(hurst, 3)}` },
        { label: 'AIC / BIC', value: `${fmtNum(arma.aic, 1)} / ${fmtNum(arma.bic, 1)}` },
      ],
      verdict: {
        label: `[${activeDMode.toUpperCase()}] ${memLabel}`,
        detail: `ARFIMA(${params.p}, ${fmtNum(dEst, 3)}, ${params.q}): Residual Ljung-Box Q(12) = ${fmtNum(qLast?.qStat, 2)} (p=${fmtP(qLast?.qPVal)}).`,
        tone: dEst > 0.05 && dEst < 0.5 ? 'warn' : dEst >= 0.5 ? 'fail' : 'pass',
      },
      tables: [
        {
          id: `arfima_params_${activeDMode}`,
          title: `ARFIMA(${params.p}, ${fmtNum(dEst, 3)}, ${params.q}) [${activeDMode.toUpperCase()}] Parameters — ${yCol}`,
          columns: [
            { key: 'term', label: 'Parameter', align: 'left' },
            { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
            { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
            { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
            { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
          ],
          rows: paramRows,
          footnote: `Model: φ(L)(1−L)^d (y_t − μ) = θ(L)ε_t. Mean μ = ${fmtNum(yMean, 4)}, σ̂ = ${fmtNum(arma.sigma, 4)}, LogLik = ${fmtNum(arma.logLik, 2)}.`,
        },
        {
          id: `arfima_d_compare_${activeDMode}`,
          title: 'Fractional Memory Diagnostics (Active Estimator Marked ▸)',
          columns: [
            { key: 'est', label: 'Estimator', align: 'left' },
            { key: 'dVal', label: 'Estimated d', align: 'right', decimals: 4 },
            { key: 'hVal', label: 'Implied H = d+0.5', align: 'right', decimals: 4 },
            { key: 'note', label: 'Bandwidth / Method', align: 'left' },
          ],
          rows: compareRows,
        },
        {
          id: `arfima_fc_tbl_${activeDMode}`,
          title: `${params.horizon}-Step Ahead ARFIMA [${activeDMode.toUpperCase()}] Forecasts`,
          columns: [
            { key: 'h', label: 'Horizon', align: 'center' },
            { key: 'fc', label: 'Forecast', align: 'right', decimals: 4 },
            { key: 'lo95', label: 'Lower 95%', align: 'right', decimals: 4 },
            { key: 'hi95', label: 'Upper 95%', align: 'right', decimals: 4 },
          ],
          rows: fc.mean.map((v, i) => ({ h: `t+${i + 1}`, fc: v, lo95: fc.lo95[i], hi95: fc.hi95[i] })),
        },
      ],
      charts: activeDMode === 'whittle' || activeDMode === 'css_grid' ? [hyperChart, fcChart] : [fcChart, hyperChart],
      notes: [
        `Active estimator tab: ${activeDMode.toUpperCase()} (d = ${fmtNum(dEst, 4)}). Binomial weights truncated at 120 lags.`,
        'For joint volatility modeling (ARFIMA-GARCH), open the ARFIMA-GARCH page or export Python/Streamlit code.',
      ],
      pythonCode: `from models.arfima_arfimax import fit_arfima\n\nres = fit_arfima(df['${yCol}'], p=${params.p}, q=${params.q}, d_method='${activeDMode}', fixed_d=${params.fixedD}, horizon=${params.horizon})\nprint(res['summary'])\nprint(res['forecast'])`,
    };
  }

  // ---------------- ARFIMAX (4 distinct sub-option tabs!) ----------------
  if (page.liveEngine === 'arfimax') {
    const activeExog = exogCols.length ? exogCols : dataset.numericColumns.filter((c) => c !== yCol).slice(0, 2);
    const aligned = alignSeries([getNumericSeries(dataset, yCol), ...activeExog.map((c) => getNumericSeries(dataset, c))]);
    const yVec = aligned[0];
    const xMatRaw = aligned.slice(1);
    const n = yVec.length;

    const XBase = Array.from({ length: n }, (_, t) => [1, ...xMatRaw.map((col) => col[t])]);
    const olsInit = fitOLS(yVec, XBase);
    const gphInit = estimateGPH(olsInit.residuals);
    const whittleInit = estimateWhittleD(olsInit.residuals);
    const isDirectFilter = sk === 'opt_2';
    const isNestedView = sk === 'opt_3';
    const isScenarioView = sk === 'opt_4';

    // Choose fractional d on regression residuals or direct y filter
    let dEst =
      params.dMode === 'fixed'
        ? params.fixedD
        : params.dMode === 'whittle'
        ? whittleInit
        : isDirectFilter
        ? estimateGPH(yVec).d
        : gphInit.d;

    if (params.dMode === 'css_grid') {
      let bestRss = Infinity;
      let bestD = gphInit.d;
      for (let d = -0.4; d <= 0.46; d += 0.04) {
        const yF = applyFracDiff(yVec, d);
        const Xf = Array.from({ length: n }, (_, t) => [1, ...xMatRaw.map((col) => applyFracDiff(col, d)[t])]);
        const f = fitOLS(yF.slice(8), Xf.slice(8));
        if (f.rss < bestRss) {
          bestRss = f.rss;
          bestD = d;
        }
      }
      dEst = Number(bestD.toFixed(3));
    }

    const burn = Math.min(8, Math.floor(n * 0.05));
    const yFilt = applyFracDiff(yVec, dEst);
    const xColsFilt = xMatRaw.map((col) => applyFracDiff(col, dEst));
    const onesFilt = isDirectFilter ? new Array(n).fill(1) : applyFracDiff(new Array(n).fill(1), dEst);
    const XFilt = Array.from({ length: n }, (_, t) => [onesFilt[t], ...xColsFilt.map((col) => col[t])]);
    const fgls = fitOLS(yFilt.slice(burn), XFilt.slice(burn));

    const uHat = yVec.map((yi, t) => yi - XBase[t].reduce((s, v, j) => s + v * fgls.beta[j], 0));
    const uFilt = isDirectFilter ? fgls.residuals : applyFracDiff(uHat, dEst);
    const arma = fitARMA_CSS(uFilt, params.p, params.q);

    // Nested comparison: ARIMAX(p,0,q), ARIMAX(p,1,q), pure ARFIMA(p,d,q)
    const arimax0 = fitARMA_CSS(olsInit.residuals, params.p, params.q);
    const d1Y = differenceVec(yVec, 1);
    const d1X = Array.from({ length: n - 1 }, (_, t) => xMatRaw.map((col) => col[t + 1] - col[t]));
    const olsD1 = fitOLS(d1Y, d1X.map((r) => [1, ...r]));
    const arimax1 = fitARMA_CSS(olsD1.residuals, params.p, params.q);
    const yMean = mean(yVec);
    const pureW = applyFracDiff(yVec.map((v) => v - yMean), estimateGPH(yVec).d);
    const pureArfima = fitARMA_CSS(pureW, params.p, params.q);

    const kTotal = 1 + activeExog.length + 1 + params.p + params.q;
    const rmseArfimax = Math.sqrt(mean(arma.residuals.slice(burn).map((e) => e * e)));
    const effN = Math.max(1, n - burn);
    const llArfimax = -0.5 * effN * (Math.log(2 * Math.PI * (rmseArfimax ** 2)) + 1);
    const aicArfimax = -2 * llArfimax + 2 * kTotal;
    const bicArfimax = -2 * llArfimax + kTotal * Math.log(effN);

    const buildScenarioForecast = (scenario: ModelParams['exogScenario']) => {
      const xFuture: number[][] = [];
      for (let h = 1; h <= params.horizon; h++) {
        xFuture.push(
          xMatRaw.map((col) => {
            const last = col[col.length - 1];
            const avg = mean(col);
            const drift = (col[col.length - 1] - col[0]) / Math.max(1, col.length - 1);
            const shockFactor = 1 + params.exogShockPct / 100;
            if (scenario === 'mean') return avg;
            if (scenario === 'drift') return last + h * drift;
            if (scenario === 'shock_up') return last * shockFactor;
            if (scenario === 'shock_down') return last * (2 - shockFactor);
            return last;
          })
        );
      }
      const uFc = forecastARFIMA(uHat, uFilt, dEst, arma.ar, arma.ma, arma.residuals, params.horizon, 0, arma.sigma);
      return {
        uFc,
        fcMean: uFc.mean.map((uh, h) => fgls.beta[0] + activeExog.reduce((s, _, j) => s + fgls.beta[j + 1] * xFuture[h][j], 0) + uh),
      };
    };

    const primaryFc = buildScenarioForecast(params.exogScenario);
    const upFc = buildScenarioForecast('shock_up');
    const dnFc = buildScenarioForecast('shock_down');
    const meanFc = buildScenarioForecast('mean');

    const rowsCoef: Record<string, string | number | null>[] = [
      { term: `Fractional d (${isDirectFilter ? 'Direct y' : params.dMode.toUpperCase()})`, coef: dEst, se: gphInit.se, tStat: dEst / (gphInit.se || 1), pVal: tTwoSidedP(dEst / (gphInit.se || 1), gphInit.m - 2) },
      { term: isDirectFilter ? 'Filtered Intercept' : 'Intercept (c)', coef: fgls.beta[0], se: fgls.se[0], tStat: fgls.tStats[0], pVal: fgls.pValues[0] },
    ];
    activeExog.forEach((col, j) => {
      rowsCoef.push({ term: `Exog β: ${col}`, coef: fgls.beta[j + 1], se: fgls.se[j + 1], tStat: fgls.tStats[j + 1], pVal: fgls.pValues[j + 1] });
    });
    arma.ar.forEach((v, i) => {
      const se = arma.se[1 + i] ?? arma.sigma / Math.sqrt(n);
      rowsCoef.push({ term: `AR(${i + 1}) φ_${i + 1}`, coef: v, se, tStat: v / (se || 1), pVal: tTwoSidedP(v / (se || 1), n - kTotal) });
    });
    arma.ma.forEach((v, j) => {
      const se = arma.se[1 + params.p + j] ?? arma.sigma / Math.sqrt(n);
      rowsCoef.push({ term: `MA(${j + 1}) θ_${j + 1}`, coef: v, se, tStat: v / (se || 1), pVal: tTwoSidedP(v / (se || 1), n - kTotal) });
    });

    const compareRows = [
      { model: `ARFIMAX(${params.p}, ${fmtNum(dEst, 2)}, ${params.q})`, d: dEst, aic: aicArfimax, bic: bicArfimax, rmse: rmseArfimax },
      { model: `ARIMAX(${params.p}, 0, ${params.q})`, d: 0, aic: arimax0.aic + 2 * activeExog.length, bic: arimax0.bic + activeExog.length * Math.log(n), rmse: Math.sqrt(mean(arimax0.residuals.map((e) => e * e))) },
      { model: `ARIMAX(${params.p}, 1, ${params.q})`, d: 1, aic: arimax1.aic + 2 * activeExog.length, bic: arimax1.bic + activeExog.length * Math.log(n), rmse: Math.sqrt(mean(arimax1.residuals.map((e) => e * e))) },
      { model: `Pure ARFIMA(${params.p}, d, ${params.q})`, d: estimateGPH(yVec).d, aic: pureArfima.aic, bic: pureArfima.bic, rmse: Math.sqrt(mean(pureArfima.residuals.map((e) => e * e))) },
    ];

    const resAcf = computeACF(arma.residuals.slice(burn), 10);
    const tail = Math.min(35, n);
    const fcChartData: Record<string, number | string | null>[] = [];
    for (let i = n - tail; i < n; i++) {
      fcChartData.push({ label: dates[i], actual: yVec[i], forecast: null, lo95: null, hi95: null });
    }
    for (let h = 0; h < params.horizon; h++) {
      const halfWidth = primaryFc.uFc.hi95[h] - primaryFc.uFc.mean[h];
      fcChartData.push({
        label: `t+${h + 1}`,
        actual: null,
        forecast: Number(primaryFc.fcMean[h].toFixed(4)),
        lo95: Number((primaryFc.fcMean[h] - halfWidth).toFixed(4)),
        hi95: Number((primaryFc.fcMean[h] + halfWidth).toFixed(4)),
      });
    }

    const coefTbl = {
      id: `arfimax_coefs_${sk}`,
      title: isDirectFilter
        ? `Direct Fractional-Filter ARFIMAX (Δ^d y on Δ^d X) — ${yCol}`
        : `ARFIMAX(${params.p}, ${fmtNum(dEst, 3)}, ${params.q}) Joint FGLS Estimates — ${yCol}`,
      columns: [
        { key: 'term', label: 'Parameter', align: 'left' as const },
        { key: 'coef', label: 'Estimate', align: 'right' as const, decimals: 4 },
        { key: 'se', label: 'Std. Error', align: 'right' as const, decimals: 4 },
        { key: 'tStat', label: 't-stat', align: 'right' as const, decimals: 3 },
        { key: 'pVal', label: 'p-value', align: 'right' as const, isPValue: true },
      ],
      rows: rowsCoef,
      footnote: isDirectFilter
        ? `Direct pre-filtering applies (1−L)^${fmtNum(dEst, 3)} to y and every X with an unfiltered intercept.`
        : `Model: φ(L)(1−L)^d (y_t − c − β′X_t) = θ(L)ε_t. Filtered R² = ${fmtNum(fgls.r2, 4)}.`,
    };

    const compareTbl = {
      id: `arfimax_compare_${sk}`,
      title: 'Nested Model Comparison (ARFIMAX vs ARIMAX & Pure ARFIMA)',
      columns: [
        { key: 'model', label: 'Specification', align: 'left' as const },
        { key: 'd', label: 'Order d', align: 'right' as const, decimals: 3 },
        { key: 'aic', label: 'AIC', align: 'right' as const, decimals: 2 },
        { key: 'bic', label: 'BIC', align: 'right' as const, decimals: 2 },
        { key: 'rmse', label: 'In-sample RMSE', align: 'right' as const, decimals: 4 },
      ],
      rows: compareRows,
      footnote: 'Lower AIC/BIC/RMSE indicates stronger fit. Note: ARIMAX(p,1,q) operates on differenced scale.',
    };

    const scenarioTbl = {
      id: `arfimax_scen_${sk}`,
      title: `${params.horizon}-Step Scenario Stress-Test (X Shock = ±${params.exogShockPct}%)`,
      columns: [
        { key: 'h', label: 'Horizon', align: 'center' as const },
        { key: 'base', label: `Active (${params.exogScenario})`, align: 'right' as const, decimals: 4 },
        { key: 'meanR', label: 'Mean Reversion', align: 'right' as const, decimals: 4 },
        { key: 'up', label: `+${params.exogShockPct}% Shock`, align: 'right' as const, decimals: 4 },
        { key: 'dn', label: `−${params.exogShockPct}% Shock`, align: 'right' as const, decimals: 4 },
      ],
      rows: primaryFc.fcMean.map((v, i) => ({
        h: `t+${i + 1}`,
        base: v,
        meanR: meanFc.fcMean[i],
        up: upFc.fcMean[i],
        dn: dnFc.fcMean[i],
      })),
    };

    const slopeCompareTbl = {
      id: 'arfimax_slope_diff',
      title: 'Level OLS vs Fractional-Filter β Comparison',
      columns: [
        { key: 'var', label: 'Exogenous X', align: 'left' as const },
        { key: 'ols', label: 'Level OLS β', align: 'right' as const, decimals: 4 },
        { key: 'filt', label: `Δ^${fmtNum(dEst, 2)} Filter β`, align: 'right' as const, decimals: 4 },
        { key: 'diff', label: 'Delta', align: 'right' as const, decimals: 4 },
      ],
      rows: activeExog.map((c, j) => ({
        var: c,
        ols: olsInit.beta[j + 1],
        filt: fgls.beta[j + 1],
        diff: fgls.beta[j + 1] - olsInit.beta[j + 1],
      })),
    };

    const fittedLevel = yVec.map((v, t) => v - (arma.residuals[t] ?? 0));
    const tables = isNestedView
      ? [compareTbl, coefTbl]
      : isScenarioView
      ? [scenarioTbl, coefTbl]
      : isDirectFilter
      ? [coefTbl, slopeCompareTbl, compareTbl]
      : [coefTbl, compareTbl, scenarioTbl];

    const charts: AnalysisOutput['charts'] = isNestedView
      ? [
          {
            id: 'arfimax_ic_bar',
            title: 'Nested Model Comparison — AIC',
            kind: 'bar_acf',
            xKey: 'model',
            series: [{ key: 'aic', label: 'AIC', color: '#1e3a8a', type: 'bar' }],
            data: compareRows.map((r) => ({ model: r.model.split('(')[0], aic: Number(r.aic.toFixed(1)) })),
          },
          {
            id: 'arfimax_rmse_bar',
            title: 'Nested Model Comparison — In-Sample RMSE',
            kind: 'bar_acf',
            xKey: 'model',
            series: [{ key: 'rmse', label: 'RMSE', color: '#0f766e', type: 'bar' }],
            data: compareRows.map((r) => ({ model: r.model.split('(')[0], rmse: Number(r.rmse.toFixed(4)) })),
          },
        ]
      : isScenarioView
      ? [
          {
            id: 'arfimax_scen_chart',
            title: `Conditional Forecast Stress-Test — ±${params.exogShockPct}% X Shocks`,
            kind: 'line',
            xKey: 'h',
            series: [
              { key: 'base', label: `Active (${params.exogScenario})`, color: '#0f172a' },
              { key: 'up', label: `+${params.exogShockPct}% Shock`, color: '#1e3a8a' },
              { key: 'dn', label: `−${params.exogShockPct}% Shock`, color: '#b91c1c' },
              { key: 'meanR', label: 'Mean Reversion', color: '#0f766e', dashed: true },
            ],
            data: primaryFc.fcMean.map((v, i) => ({
              h: `t+${i + 1}`,
              base: Number(v.toFixed(4)),
              up: Number(upFc.fcMean[i].toFixed(4)),
              dn: Number(dnFc.fcMean[i].toFixed(4)),
              meanR: Number(meanFc.fcMean[i].toFixed(4)),
            })),
          },
        ]
      : [
          {
            id: `arfimax_fc_${sk}`,
            title: `ARFIMAX(${params.p}, ${fmtNum(dEst, 2)}, ${params.q}) — Scenario Forecast`,
            kind: 'forecast',
            xKey: 'label',
            series: [
              { key: 'actual', label: 'Observed', color: '#0f172a' },
              { key: 'forecast', label: 'ARFIMAX Forecast', color: '#1e3a8a' },
            ],
            data: fcChartData,
          },
          {
            id: `arfimax_fit_${sk}`,
            title: isDirectFilter ? `${yCol} — Fractionally Filtered Fit (Δ^d y)` : `${yCol} — Actual vs ARFIMAX Fitted Path`,
            kind: 'line',
            xKey: 'date',
            series: [
              { key: 'actual', label: isDirectFilter ? 'Δ^d y' : 'Actual', color: '#94a3b8' },
              { key: 'fitted', label: 'Fitted', color: '#0f766e' },
            ],
            data: isDirectFilter
              ? yFilt.slice(-80).map((v, idx) => ({
                  date: dates[n - Math.min(80, n) + idx],
                  actual: Number(v.toFixed(4)),
                  fitted: Number((v - (arma.residuals[n - Math.min(80, n) + idx] ?? 0)).toFixed(4)),
                }))
              : yVec.slice(-80).map((v, idx) => ({
                  date: dates[n - Math.min(80, n) + idx],
                  actual: v,
                  fitted: Number(fittedLevel[n - Math.min(80, n) + idx].toFixed(4)),
                })),
          },
        ];

    return {
      ...base,
      headlineMetrics: [
        { label: isDirectFilter ? 'Direct Filter d(y)' : 'Fractional d (Resid)', value: fmtNum(dEst, 4), tone: dEst > 0.05 && dEst < 0.5 ? 'warn' : 'pass', detail: `GPH p=${fmtP(gphInit.p)}` },
        { label: 'Exogenous X', value: String(activeExog.length), detail: activeExog.slice(0, 2).join(', ') },
        { label: 'Model R² / RMSE', value: `${fmtNum(fgls.r2, 3)} / ${fmtNum(rmseArfimax, 3)}` },
        { label: 'AIC / BIC', value: `${fmtNum(aicArfimax, 1)} / ${fmtNum(bicArfimax, 1)}` },
      ],
      verdict: {
        label: isNestedView
          ? `Best Nested Fit: ${[...compareRows].sort((a, b) => a.rmse - b.rmse)[0].model}`
          : isScenarioView
          ? `Scenario Spread at t+${params.horizon}: ${fmtNum(upFc.fcMean[params.horizon - 1] - dnFc.fcMean[params.horizon - 1], 3)}`
          : dEst > 0.05
          ? `Long-Memory Errors Confirmed (d = ${fmtNum(dEst, 3)})`
          : 'Short-Memory Exogenous Specification',
        detail: `${sub.label} · Ljung-Box Q(10) p=${fmtP(resAcf[resAcf.length - 1]?.qPVal)}.`,
        tone: dEst > 0.05 ? 'warn' : 'pass',
      },
      tables,
      charts,
      notes: [
        `Active mode: ${sub.label}. Exogenous regressors: ${activeExog.join(', ')}.`,
      ],
      pythonCode: `from models.arfima_arfimax import fit_arfimax\n\nres = fit_arfimax(\n    df['${yCol}'],\n    df[${JSON.stringify(activeExog)}],\n    p=${params.p}, q=${params.q},\n    d_method='${params.dMode}',\n    mode='${isDirectFilter ? 'direct_filter' : 'regression_errors'}',\n    fixed_d=${params.fixedD},\n    horizon=${params.horizon},\n    scenario='${params.exogScenario}'\n)\nprint(res['coef_table'])\nprint(res['comparison'])\nprint(res['forecast'])`,
    };
  }

  // ---------------- ARIMA / SARIMA / ARIMAX / AUTO-ORDER / ROBUST ARIMA ----------------
  if (page.liveEngine === 'arima' || page.liveEngine === 'robust_arima') {
    const isRobustPage = page.liveEngine === 'robust_arima';
    const dInt = Math.min(2, Math.max(0, params.d));

    // ---- SARIMA(p,d,q)(P,D,Q,s) ----
    if (!isRobustPage && sk === 'opt_2') {
      const s = Math.max(2, Math.min(24, params.seasonalPeriod));
      const D = Math.min(2, Math.max(0, params.D));
      const P = Math.min(2, Math.max(0, params.P));
      const Q = Math.min(2, Math.max(0, params.Q));
      const yD = dInt > 0 ? differenceVec(y, dInt) : [...y];
      const ySD = D > 0 ? seasonalDiffVec(yD, s, D) : yD;
      const nW = ySD.length;
      const start = Math.max(params.p, params.q, P * s, Q * s, 1);

      if (nW <= start + 8) {
        // Fallback gently if series is too short for large seasonal period
        const fallback = fitARMA_CSS(yD, params.p, params.q, false);
        return {
          ...base,
          headlineMetrics: [
            { label: 'SARIMA Spec', value: `(${params.p},${dInt},${params.q})(${P},${D},${Q},${s})` },
            { label: 'Status', value: 'Short Series', tone: 'warn', detail: `N=${y.length}` },
            { label: 'AIC / BIC', value: `${fmtNum(fallback.aic, 1)} / ${fmtNum(fallback.bic, 1)}` },
            { label: 'Sigma σ̂', value: fmtNum(fallback.sigma, 4) },
          ],
          verdict: {
            label: `Series too short for D=${D}, s=${s}; showing non-seasonal fallback`,
            detail: `Reduce seasonal period s or seasonal order P/D/Q for N=${y.length} observations.`,
            tone: 'warn',
          },
          tables: [],
          charts: [],
          notes: ['Use exported Python statsmodels SARIMAX for exact state-space MLE on short seasonal samples.'],
          pythonCode: `from statsmodels.tsa.statespace.sarimax import SARIMAX\nres = SARIMAX(df['${yCol}'].dropna(), order=(${params.p},${dInt},${params.q}), seasonal_order=(${P},${D},${Q},${s})).fit(disp=False)\nprint(res.summary())`,
        };
      }

      // Estimate SARIMA via CSS (multiplicative/additive AR + seasonal AR + MA + seasonal MA)
      const mW = mean(ySD);
      const initVec = [mW, ...new Array(params.p).fill(0.1), ...new Array(P).fill(0.05), ...new Array(params.q).fill(0.05), ...new Array(Q).fill(0.05)];
      const evalSarima = (par: number[]) => {
        const c = par[0];
        const ar = par.slice(1, 1 + params.p);
        const sAr = par.slice(1 + params.p, 1 + params.p + P);
        const ma = par.slice(1 + params.p + P, 1 + params.p + P + params.q);
        const sMa = par.slice(1 + params.p + P + params.q);
        const eps = new Array(nW).fill(0);
        let pen = 0;
        const arSum = ar.reduce((a, v) => a + Math.abs(v), 0) + sAr.reduce((a, v) => a + Math.abs(v), 0);
        const maSum = ma.reduce((a, v) => a + Math.abs(v), 0) + sMa.reduce((a, v) => a + Math.abs(v), 0);
        if (arSum >= 0.98) pen += 1e4 * (arSum - 0.98) ** 2;
        if (maSum >= 0.98) pen += 1e4 * (maSum - 0.98) ** 2;
        let rss = 0;
        for (let t = start; t < nW; t++) {
          let pred = c;
          for (let i = 0; i < params.p; i++) pred += ar[i] * ySD[t - i - 1];
          for (let i = 0; i < P; i++) pred += sAr[i] * ySD[t - (i + 1) * s];
          for (let j = 0; j < params.q; j++) pred += ma[j] * eps[t - j - 1];
          for (let j = 0; j < Q; j++) pred += sMa[j] * eps[t - (j + 1) * s];
          eps[t] = ySD[t] - pred;
          rss += eps[t] * eps[t];
        }
        return { eps, rss, obj: rss + pen };
      };

      const opt = nelderMead((x) => evalSarima(x).obj, initVec, 200, 0.06);
      const final = evalSarima(opt);
      const c = opt[0];
      const ar = opt.slice(1, 1 + params.p);
      const sAr = opt.slice(1 + params.p, 1 + params.p + P);
      const ma = opt.slice(1 + params.p + P, 1 + params.p + P + params.q);
      const sMa = opt.slice(1 + params.p + P + params.q);
      const effN = Math.max(1, nW - start);
      const kP = 1 + params.p + P + params.q + Q;
      const sig = Math.sqrt(final.rss / Math.max(1, effN - kP)) || 1e-6;
      const ll = -0.5 * effN * (Math.log(2 * Math.PI * (final.rss / effN)) + 1);
      const aic = -2 * ll + 2 * kP;
      const bic = -2 * ll + kP * Math.log(effN);
      const se = opt.map((_, idx) => {
        const h = 1e-4;
        const p1 = [...opt]; p1[idx] += h;
        const p2 = [...opt]; p2[idx] -= h;
        const d2 = (evalSarima(p1).rss - 2 * final.rss + evalSarima(p2).rss) / (h * h);
        const info = d2 / (2 * sig * sig);
        return info > 1e-6 ? 1 / Math.sqrt(info) : sig / Math.sqrt(effN);
      });

      // Forecast in seasonally+regularly differenced space, then invert D and d
      const wHist = [...ySD];
      const eHist = [...final.eps];
      const sdFc: number[] = [];
      for (let h = 1; h <= params.horizon; h++) {
        let pred = c;
        for (let i = 0; i < params.p; i++) pred += ar[i] * (wHist[wHist.length - 1 - i] ?? 0);
        for (let i = 0; i < P; i++) pred += sAr[i] * (wHist[wHist.length - (i + 1) * s] ?? 0);
        for (let j = 0; j < params.q; j++) pred += ma[j] * (eHist[eHist.length - 1 - j] ?? 0);
        for (let j = 0; j < Q; j++) pred += sMa[j] * (eHist[eHist.length - (j + 1) * s] ?? 0);
        wHist.push(pred);
        eHist.push(0);
        sdFc.push(pred);
      }

      // Invert seasonal difference D then regular difference dInt
      let yDRec = [...yD];
      let curFc = [...sdFc];
      for (let dd = 0; dd < D; dd++) {
        const next: number[] = [];
        for (let h = 0; h < curFc.length; h++) {
          const v = curFc[h] + (yDRec[yDRec.length - s] ?? yDRec[yDRec.length - 1] ?? 0);
          yDRec.push(v);
          next.push(v);
        }
        curFc = next;
      }
      let levelFc = [...curFc];
      if (dInt >= 1) {
        let last = y[y.length - 1];
        levelFc = curFc.map((dv) => { last += dv; return last; });
      }

      const resAcf = computeACF(final.eps.slice(start), Math.min(24, Math.max(12, s + 2)));
      const qLast = resAcf[Math.min(11, resAcf.length - 1)];
      const coefRows: Record<string, string | number | null>[] = [
        { term: 'Constant (c)', coef: c, se: se[0], tStat: c / (se[0] || 1), pVal: tTwoSidedP(c / (se[0] || 1), effN - kP) },
      ];
      ar.forEach((v, i) => {
        const sv = se[1 + i];
        coefRows.push({ term: `AR(${i + 1}) φ_${i + 1}`, coef: v, se: sv, tStat: v / (sv || 1), pVal: tTwoSidedP(v / (sv || 1), effN - kP) });
      });
      sAr.forEach((v, i) => {
        const sv = se[1 + params.p + i];
        coefRows.push({ term: `SAR(${i + 1}, s=${s}) Φ_${i + 1}`, coef: v, se: sv, tStat: v / (sv || 1), pVal: tTwoSidedP(v / (sv || 1), effN - kP) });
      });
      ma.forEach((v, j) => {
        const sv = se[1 + params.p + P + j];
        coefRows.push({ term: `MA(${j + 1}) θ_${j + 1}`, coef: v, se: sv, tStat: v / (sv || 1), pVal: tTwoSidedP(v / (sv || 1), effN - kP) });
      });
      sMa.forEach((v, j) => {
        const sv = se[1 + params.p + P + params.q + j];
        coefRows.push({ term: `SMA(${j + 1}, s=${s}) Θ_${j + 1}`, coef: v, se: sv, tStat: v / (sv || 1), pVal: tTwoSidedP(v / (sv || 1), effN - kP) });
      });

      const tail = Math.min(40, y.length);
      const fcChart: Record<string, number | string | null>[] = [];
      for (let i = y.length - tail; i < y.length; i++) fcChart.push({ label: dates[i], actual: y[i], forecast: null, lo95: null, hi95: null });
      for (let h = 0; h < params.horizon; h++) {
        const seH = sig * Math.sqrt(h + 1);
        fcChart.push({ label: `t+${h + 1}`, actual: null, forecast: Number(levelFc[h].toFixed(4)), lo95: Number((levelFc[h] - 1.96 * seH).toFixed(4)), hi95: Number((levelFc[h] + 1.96 * seH).toFixed(4)) });
      }

      return {
        ...base,
        headlineMetrics: [
          { label: 'SARIMA Order', value: `(${params.p},${dInt},${params.q})(${P},${D},${Q},${s})`, detail: `s = ${s} seasonal` },
          { label: 'AIC / BIC', value: `${fmtNum(aic, 1)} / ${fmtNum(bic, 1)}` },
          { label: 'Sigma σ̂', value: fmtNum(sig, 4) },
          { label: 'Ljung-Box Q(12)', value: fmtNum(qLast?.qStat, 2), detail: `p=${fmtP(qLast?.qPVal)}`, tone: (qLast?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass' },
        ],
        verdict: {
          label: `SARIMA(${params.p},${dInt},${params.q})(${P},${D},${Q},${s}) Estimated`,
          detail: `Seasonal differencing D=${D} (period s=${s}), LogLik = ${fmtNum(ll, 2)}, residual Q(12) p=${fmtP(qLast?.qPVal)}.`,
          tone: (qLast?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass',
        },
        tables: [
          {
            id: 'sarima_tbl',
            title: `SARIMA(${params.p},${dInt},${params.q})(${P},${D},${Q},${s}) Parameter Estimates — ${yCol}`,
            columns: [
              { key: 'term', label: 'Parameter', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
              { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
              { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: coefRows,
            footnote: `Seasonal period s = ${s}. Effective sample after seasonal differencing & lags: N = ${effN}.`,
          },
          {
            id: 'sarima_fc_tbl',
            title: `${params.horizon}-Step Seasonal Forecast`,
            columns: [
              { key: 'h', label: 'Horizon', align: 'center' },
              { key: 'fc', label: 'Forecast', align: 'right', decimals: 4 },
              { key: 'lo95', label: 'Lower 95%', align: 'right', decimals: 4 },
              { key: 'hi95', label: 'Upper 95%', align: 'right', decimals: 4 },
            ],
            rows: levelFc.map((v, i) => ({ h: `t+${i + 1}`, fc: v, lo95: v - 1.96 * sig * Math.sqrt(i + 1), hi95: v + 1.96 * sig * Math.sqrt(i + 1) })),
          },
        ],
        charts: [
          {
            id: 'sarima_fc_chart',
            title: `${yCol} — SARIMA(${params.p},${dInt},${params.q})(${P},${D},${Q},${s}) Forecast`,
            kind: 'forecast',
            xKey: 'label',
            series: [
              { key: 'actual', label: 'Observed', color: '#0f172a' },
              { key: 'forecast', label: 'SARIMA Forecast', color: '#0f766e' },
            ],
            data: fcChart,
          },
          {
            id: 'sarima_acf_chart',
            title: `SARIMA Residual ACF (Inspect Lag s=${s})`,
            kind: 'bar_acf',
            xKey: 'lag',
            ciBound: 1.96 / Math.sqrt(effN),
            series: [{ key: 'acf', label: 'Residual ACF', color: '#1e3a8a', type: 'bar' }],
            data: resAcf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
          },
        ],
        notes: [`Adjust Seasonal P, D, Q and Period s directly in the parameter bar above to tune the seasonal structure.`],
        pythonCode: `from statsmodels.tsa.statespace.sarimax import SARIMAX\nmodel = SARIMAX(df['${yCol}'].dropna(), order=(${params.p}, ${dInt}, ${params.q}), seasonal_order=(${P}, ${D}, ${Q}, ${s}))\nres = model.fit(disp=False)\nprint(res.summary())\nprint(res.get_forecast(steps=${params.horizon}).summary_frame())`,
      };
    }

    // ---- ARIMAX with Exogenous X ----
    if (!isRobustPage && sk === 'opt_3') {
      const activeExog = exogCols.length ? exogCols : dataset.numericColumns.filter((c) => c !== yCol).slice(0, 2);
      const aligned = alignSeries([getNumericSeries(dataset, yCol), ...activeExog.map((c) => getNumericSeries(dataset, c))]);
      const yV = aligned[0];
      const xV = aligned.slice(1);
      const n = yV.length;
      const X = Array.from({ length: n }, (_, t) => [1, ...xV.map((c) => c[t])]);
      const ols = fitOLS(yV, X);
      const resWork = dInt > 0 ? differenceVec(ols.residuals, dInt) : ols.residuals;
      const arma = fitARMA_CSS(resWork, params.p, params.q);
      const resAcf = computeACF(arma.residuals.slice(Math.max(params.p, params.q, 1)), 12);
      const qLast = resAcf[resAcf.length - 1];

      const coefRows: Record<string, string | number | null>[] = [
        { term: 'Intercept (c)', coef: ols.beta[0], se: ols.se[0], tStat: ols.tStats[0], pVal: ols.pValues[0] },
        ...activeExog.map((c, j) => ({ term: `Exog β: ${c}`, coef: ols.beta[j + 1], se: ols.se[j + 1], tStat: ols.tStats[j + 1], pVal: ols.pValues[j + 1] })),
        ...arma.ar.map((v, i) => ({ term: `AR(${i + 1}) φ_${i + 1}`, coef: v, se: arma.se[1 + i] ?? null, tStat: v / (arma.se[1 + i] || 1), pVal: tTwoSidedP(v / (arma.se[1 + i] || 1), n - 4) })),
        ...arma.ma.map((v, j) => ({ term: `MA(${j + 1}) θ_${j + 1}`, coef: v, se: arma.se[1 + params.p + j] ?? null, tStat: v / (arma.se[1 + params.p + j] || 1), pVal: tTwoSidedP(v / (arma.se[1 + params.p + j] || 1), n - 4) })),
      ];

      const fittedPath = yV.map((yi, t) => yi - (arma.residuals[t] ?? ols.residuals[t]));
      const xLast = xV.map((col) => col[col.length - 1]);
      const regLast = ols.beta[0] + activeExog.reduce((s, _, j) => s + ols.beta[j + 1] * xLast[j], 0);
      const eFc = forecastARFIMA(ols.residuals, ols.residuals, 0, arma.ar, arma.ma, arma.residuals, params.horizon, 0, arma.sigma);
      const tail = Math.min(40, n);
      const fcChart: Record<string, number | string | null>[] = [];
      for (let i = n - tail; i < n; i++) fcChart.push({ label: dates[i], actual: yV[i], forecast: null, lo95: null, hi95: null });
      for (let h = 0; h < params.horizon; h++) {
        const val = regLast + eFc.mean[h];
        const seH = arma.sigma * Math.sqrt(h + 1);
        fcChart.push({ label: `t+${h + 1}`, actual: null, forecast: Number(val.toFixed(4)), lo95: Number((val - 1.96 * seH).toFixed(4)), hi95: Number((val + 1.96 * seH).toFixed(4)) });
      }

      return {
        ...base,
        headlineMetrics: [
          { label: 'ARIMAX Order', value: `(${params.p},${dInt},${params.q}) + ${activeExog.length}X`, detail: activeExog.slice(0, 2).join(', ') },
          { label: 'Regression R²', value: fmtNum(ols.r2, 4), detail: `Adj ${fmtNum(ols.adjR2, 3)}` },
          { label: 'AIC / BIC', value: `${fmtNum(arma.aic + 2 * activeExog.length, 1)} / ${fmtNum(arma.bic + activeExog.length * Math.log(n), 1)}` },
          { label: 'Ljung-Box Q(12)', value: fmtNum(qLast?.qStat, 2), detail: `p=${fmtP(qLast?.qPVal)}`, tone: (qLast?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass' },
        ],
        verdict: {
          label: `ARIMAX(${params.p},${dInt},${params.q}) with ${activeExog.length} Exogenous Series`,
          detail: `Regression R² = ${fmtNum(ols.r2, 4)}, Residual Q(12) p=${fmtP(qLast?.qPVal)}.`,
          tone: (qLast?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass',
        },
        tables: [
          {
            id: 'arimax_tbl',
            title: `ARIMAX(${params.p},${dInt},${params.q}) Estimates — ${yCol} ~ ${activeExog.join(' + ')}`,
            columns: [
              { key: 'term', label: 'Parameter', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
              { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
              { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: coefRows,
          },
        ],
        charts: [
          {
            id: 'arimax_fit_chart',
            title: `${yCol} — Actual vs ARIMAX Fitted`,
            kind: 'line',
            xKey: 'date',
            series: [
              { key: 'actual', label: 'Actual', color: '#94a3b8' },
              { key: 'fitted', label: 'ARIMAX Fitted', color: '#1e3a8a' },
            ],
            data: yV.slice(-80).map((v, i) => ({ date: dates[n - Math.min(80, n) + i], actual: v, fitted: Number(fittedPath[n - Math.min(80, n) + i].toFixed(4)) })),
          },
          {
            id: 'arimax_fc_chart',
            title: `Conditional Forecast (Holding X at Last Observed)`,
            kind: 'forecast',
            xKey: 'label',
            series: [
              { key: 'actual', label: 'Observed', color: '#0f172a' },
              { key: 'forecast', label: 'ARIMAX Forecast', color: '#0f766e' },
            ],
            data: fcChart,
          },
        ],
        notes: [`Selected exogenous variables: ${activeExog.join(', ')}. Toggle X chips above to re-estimate.`],
        pythonCode: `from statsmodels.tsa.statespace.sarimax import SARIMAX\nres = SARIMAX(df['${yCol}'], exog=df[${JSON.stringify(activeExog)}], order=(${params.p}, ${dInt}, ${params.q})).fit(disp=False)\nprint(res.summary())`,
      };
    }

    // ---- Auto AIC/BIC Order Selection ----
    if (!isRobustPage && sk === 'opt_4') {
      const yWork = dInt > 0 ? differenceVec(y, dInt) : [...y];
      const grid: { spec: string; p: number; q: number; aic: number; bic: number; logLik: number; sigma: number; fit: ReturnType<typeof fitARMA_CSS> }[] = [];
      for (let pp = 0; pp <= 3; pp++) {
        for (let qq = 0; qq <= 3; qq++) {
          const f = fitARMA_CSS(yWork, pp, qq, false);
          grid.push({ spec: `ARIMA(${pp},${dInt},${qq})`, p: pp, q: qq, aic: f.aic, bic: f.bic, logLik: f.logLik, sigma: f.sigma, fit: f });
        }
      }
      const sortedAic = [...grid].sort((a, b) => a.aic - b.aic);
      const bestAic = sortedAic[0];
      const bestBic = [...grid].sort((a, b) => a.bic - b.bic)[0];
      const fcBest = forecastARFIMA(
        yWork.map((v) => v - bestAic.fit.c),
        yWork.map((v) => v - bestAic.fit.c),
        0,
        bestAic.fit.ar,
        bestAic.fit.ma,
        bestAic.fit.residuals,
        params.horizon,
        bestAic.fit.c,
        bestAic.fit.sigma
      );
      let lvlFc = [...fcBest.mean];
      if (dInt >= 1) {
        let last = y[y.length - 1];
        lvlFc = lvlFc.map((dv) => { last += dv; return last; });
      }
      const tail = Math.min(35, y.length);
      const fcChart: Record<string, number | string | null>[] = [];
      for (let i = y.length - tail; i < y.length; i++) fcChart.push({ label: dates[i], actual: y[i], forecast: null, lo95: null, hi95: null });
      for (let h = 0; h < params.horizon; h++) {
        const seH = bestAic.sigma * Math.sqrt(h + 1);
        fcChart.push({ label: `t+${h + 1}`, actual: null, forecast: Number(lvlFc[h].toFixed(4)), lo95: Number((lvlFc[h] - 1.96 * seH).toFixed(4)), hi95: Number((lvlFc[h] + 1.96 * seH).toFixed(4)) });
      }

      return {
        ...base,
        headlineMetrics: [
          { label: 'Best (AIC)', value: bestAic.spec, detail: `AIC ${fmtNum(bestAic.aic, 1)}`, tone: 'pass' },
          { label: 'Best (BIC)', value: bestBic.spec, detail: `BIC ${fmtNum(bestBic.bic, 1)}` },
          { label: 'Grid Searched', value: '16 Models', detail: 'p ∈ 0..3, q ∈ 0..3' },
          { label: 'Winner σ̂', value: fmtNum(bestAic.sigma, 4) },
        ],
        verdict: {
          label: `Optimal Order Selected: ${bestAic.spec} (AIC) / ${bestBic.spec} (BIC)`,
          detail: `AIC gap vs runner-up (${sortedAic[1].spec}): ΔAIC = ${fmtNum(sortedAic[1].aic - bestAic.aic, 2)}.`,
          tone: 'pass',
        },
        tables: [
          {
            id: 'auto_arima_grid',
            title: `Auto ARIMA Grid Search Ranking (d=${dInt}) — ${yCol}`,
            columns: [
              { key: 'spec', label: 'Model', align: 'left' },
              { key: 'aic', label: 'AIC', align: 'right', decimals: 2 },
              { key: 'bic', label: 'BIC', align: 'right', decimals: 2 },
              { key: 'logLik', label: 'LogLik', align: 'right', decimals: 2 },
              { key: 'sigma', label: 'Sigma σ̂', align: 'right', decimals: 4 },
            ],
            rows: sortedAic.slice(0, 10).map(({ spec, aic, bic, logLik, sigma }) => ({ spec, aic, bic, logLik, sigma })),
          },
        ],
        charts: [
          {
            id: 'auto_ic_bar',
            title: 'Top 8 Candidate Models — AIC Comparison',
            kind: 'bar_acf',
            xKey: 'spec',
            series: [{ key: 'aic', label: 'AIC', color: '#1e3a8a', type: 'bar' }],
            data: sortedAic.slice(0, 8).map((r) => ({ spec: `(${r.p},${dInt},${r.q})`, aic: Number(r.aic.toFixed(1)) })),
          },
          {
            id: 'auto_fc',
            title: `Winning ${bestAic.spec} Forecast Fan`,
            kind: 'forecast',
            xKey: 'label',
            series: [
              { key: 'actual', label: 'Observed', color: '#0f172a' },
              { key: 'forecast', label: bestAic.spec, color: '#0f766e' },
            ],
            data: fcChart,
          },
        ],
        notes: ['BIC penalizes extra parameters more heavily than AIC and tends to choose more parsimonious models.'],
        pythonCode: `import pmdarima as pm\nauto = pm.auto_arima(df['${yCol}'].dropna(), d=${dInt}, max_p=3, max_q=3, stepwise=False, trace=True)\nprint(auto.summary())`,
      };
    }

    // ---- Robust ARIMA variants (Huber / Tukey / Trimmed / Robust vs OLS) ----
    if (isRobustPage) {
      const yWork = dInt > 0 ? differenceVec(y, dInt) : [...y];
      const pLag = Math.max(1, params.p);
      const arY: number[] = [];
      const arX: number[][] = [];
      for (let t = pLag; t < yWork.length; t++) {
        arY.push(yWork[t]);
        arX.push([1, ...Array.from({ length: pLag }, (_, i) => yWork[t - i - 1])]);
      }
      const olsFit = fitOLS(arY, arX);
      const huberFit = fitHuberIRLS(arY, arX);
      const tukeyFit = fitTukeyIRLS(arY, arX);
      const names = ['Constant (c)', ...Array.from({ length: pLag }, (_, i) => `AR(${i + 1}) φ_${i + 1}`)];

      if (sk === 'opt_3') {
        const absRes = olsFit.residuals.map((e, i) => ({ obs: i + pLag + 1, date: dates[i + pLag] ?? String(i), e, absE: Math.abs(e) })).sort((a, b) => b.absE - a.absE);
        const trimPct = [0, 5, 10, 15].map((pct) => {
          const cut = Math.floor((pct / 100) * absRes.length);
          const kept = absRes.slice(cut);
          return { trim: `${pct}% trimmed`, keptN: kept.length, sd: std(kept.map((r) => r.e)), rmse: Math.sqrt(mean(kept.map((r) => r.e * r.e))) };
        });
        return {
          ...base,
          headlineMetrics: [
            { label: 'Raw Residual SD', value: fmtNum(trimPct[0].sd, 4) },
            { label: '10% Trimmed SD', value: fmtNum(trimPct[2].sd, 4), tone: trimPct[2].sd < trimPct[0].sd * 0.8 ? 'warn' : 'pass' },
            { label: 'Max |Residual|', value: fmtNum(absRes[0].absE, 4), detail: absRes[0].date },
            { label: 'AR Order', value: `AR(${pLag})` },
          ],
          verdict: {
            label: trimPct[2].sd < trimPct[0].sd * 0.8 ? 'Heavy Outlier Influence Detected' : 'Residuals Fairly Stable Under Trimming',
            detail: `Dropping the top 10% largest shocks changes residual SD from ${fmtNum(trimPct[0].sd, 4)} to ${fmtNum(trimPct[2].sd, 4)}.`,
            tone: trimPct[2].sd < trimPct[0].sd * 0.8 ? 'warn' : 'pass',
          },
          tables: [
            {
              id: 'trim_summary',
              title: 'Trimmed Innovation Sensitivity Table',
              columns: [
                { key: 'trim', label: 'Trim Level', align: 'left' },
                { key: 'keptN', label: 'Retained N', align: 'center', decimals: 0 },
                { key: 'sd', label: 'Residual SD', align: 'right', decimals: 4 },
                { key: 'rmse', label: 'Trimmed RMSE', align: 'right', decimals: 4 },
              ],
              rows: trimPct,
            },
            {
              id: 'top_shocks',
              title: 'Largest Residual Innovations (Flagged Outliers)',
              columns: [
                { key: 'date', label: 'Date', align: 'left' },
                { key: 'obs', label: 'Obs #', align: 'center', decimals: 0 },
                { key: 'e', label: 'Residual', align: 'right', decimals: 4 },
                { key: 'absE', label: '|Residual|', align: 'right', decimals: 4 },
              ],
              rows: absRes.slice(0, 10),
            },
          ],
          charts: [
            {
              id: 'trim_chart',
              title: 'Residual Scale Under Trimming',
              kind: 'bar_acf',
              xKey: 'trim',
              series: [{ key: 'sd', label: 'Residual SD', color: '#b45309', type: 'bar' }],
              data: trimPct.map((r) => ({ trim: r.trim, sd: Number(r.sd.toFixed(4)) })),
            },
          ],
          notes: ['Large drops in residual SD under 5%–10% trimming strongly motivate Huber or Tukey robust estimation.'],
          pythonCode: `# Trimmed innovation diagnostic for AR(${pLag})\nimport numpy as np\nres = model.resid\nprint('5% trimmed SD:', np.std(np.sort(np.abs(res))[:int(0.95*len(res))]))`,
        };
      }

      if (sk === 'opt_4') {
        return {
          ...base,
          headlineMetrics: [
            { label: 'OLS AR(1) / φ₁', value: fmtNum(olsFit.beta[1], 4) },
            { label: 'Huber AR(1) / φ₁', value: fmtNum(huberFit.beta[1], 4) },
            { label: 'Tukey AR(1) / φ₁', value: fmtNum(tukeyFit.beta[1], 4) },
            { label: 'Downweighted Pts', value: String(tukeyFit.weights.filter((w) => w < 0.5).length), tone: 'warn' },
          ],
          verdict: {
            label: 'Robust (Huber & Tukey) vs Standard OLS Comparison',
            detail: `Difference |Huber − OLS| on φ₁ = ${fmtNum(Math.abs(huberFit.beta[1] - olsFit.beta[1]), 4)}, |Tukey − OLS| = ${fmtNum(Math.abs(tukeyFit.beta[1] - olsFit.beta[1]), 4)}.`,
            tone: Math.abs(huberFit.beta[1] - olsFit.beta[1]) > 0.05 ? 'warn' : 'pass',
          },
          tables: [
            {
              id: 'rob_compare_tbl',
              title: `Estimator Comparison: OLS vs Huber vs Tukey Biweight — AR(${pLag})`,
              columns: [
                { key: 'term', label: 'Parameter', align: 'left' },
                { key: 'ols', label: 'OLS', align: 'right', decimals: 4 },
                { key: 'huber', label: 'Huber IRLS', align: 'right', decimals: 4 },
                { key: 'tukey', label: 'Tukey Biweight', align: 'right', decimals: 4 },
              ],
              rows: names.map((nm, j) => ({ term: nm, ols: olsFit.beta[j], huber: huberFit.beta[j], tukey: tukeyFit.beta[j] })),
            },
          ],
          charts: [
            {
              id: 'rob_fit_chart',
              title: 'Fitted Values: OLS vs Huber vs Tukey',
              kind: 'line',
              xKey: 'date',
              series: [
                { key: 'actual', label: 'Actual', color: '#94a3b8' },
                { key: 'ols', label: 'OLS', color: '#64748b', dashed: true },
                { key: 'tukey', label: 'Tukey', color: '#1e3a8a' },
              ],
              data: arY.slice(-60).map((v, i) => {
                const idx = arY.length - Math.min(60, arY.length) + i;
                return { date: dates[idx + pLag] ?? String(idx), actual: v, ols: Number(olsFit.fitted[idx].toFixed(4)), tukey: Number(tukeyFit.fitted[idx].toFixed(4)) };
              }),
            },
          ],
          notes: ['Tukey biweight completely zeroes out extreme outliers (|u| ≥ 1), while Huber caps their linear influence.'],
          pythonCode: `import statsmodels.api as sm\nhub = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()\ntuk = sm.RLM(y, X, M=sm.robust.norms.TukeyBiweight()).fit()\nprint(hub.summary())\nprint(tuk.summary())`,
        };
      }

      // opt_1 Huber IRLS or opt_2 Tukey biweight
      const isTukey = sk === 'opt_2';
      const chosen = isTukey ? tukeyFit : huberFit;
      return {
        ...base,
        headlineMetrics: [
          { label: 'Estimator', value: isTukey ? 'Tukey Biweight' : 'Huber IRLS' },
          { label: 'Robust σ̂', value: fmtNum(chosen.sigma, 4) },
          { label: 'Adj. R²', value: fmtNum(chosen.adjR2, 4) },
          { label: 'Downweighted', value: isTukey ? String(tukeyFit.weights.filter((w) => w < 0.8).length) : 'IRLS Active' },
        ],
        verdict: {
          label: `${isTukey ? 'Tukey Biweight' : 'Huber IRLS'} Robust AR(${pLag}) Converged`,
          detail: `Resistant M-estimation completed on ${arY.length} observations (d=${dInt}).`,
          tone: 'pass',
        },
        tables: [
          {
            id: isTukey ? 'tukey_tbl' : 'huber_tbl',
            title: `${isTukey ? 'Tukey Biweight' : 'Huber IRLS'} Robust AR(${pLag}) Estimates — ${yCol}`,
            columns: [
              { key: 'term', label: 'Parameter', align: 'left' },
              { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
              { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
              { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
              { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
            ],
            rows: names.map((nm, j) => ({ term: nm, coef: chosen.beta[j], se: chosen.se[j], tStat: chosen.tStats[j], pVal: chosen.pValues[j] })),
          },
        ],
        charts: [
          {
            id: isTukey ? 'tukey_weights' : 'huber_fit',
            title: isTukey ? 'Tukey Biweight Observation Weights (Lower = Outlier)' : `${yCol} — Actual vs Huber Robust Fit`,
            kind: 'line',
            xKey: 'date',
            series: isTukey
              ? [{ key: 'w', label: 'Weight w_t', color: '#b45309' }]
              : [
                  { key: 'actual', label: 'Actual', color: '#94a3b8' },
                  { key: 'fitted', label: 'Huber Fit', color: '#1e3a8a' },
                ],
            data: isTukey
              ? tukeyFit.weights.map((w, i) => ({ date: dates[i + pLag] ?? String(i), w: Number(w.toFixed(3)) }))
              : arY.slice(-80).map((v, i) => {
                  const idx = arY.length - Math.min(80, arY.length) + i;
                  return { date: dates[idx + pLag] ?? String(idx), actual: v, fitted: Number(chosen.fitted[idx].toFixed(4)) };
                }),
          },
        ],
        notes: [isTukey ? 'Tukey bisquare uses redescending weights that fully reject severe additive outliers.' : 'Huber T norm applies quadratic loss for small errors and linear loss for large errors.'],
        pythonCode: `import statsmodels.api as sm\nres = sm.RLM(y, X, M=sm.robust.norms.${isTukey ? 'TukeyBiweight' : 'HuberT'}()).fit()\nprint(res.summary())`,
      };
    }

    // ---- Default opt_1: Standard ARIMA(p,d,q) ----
    const yWork = dInt > 0 ? differenceVec(y, dInt) : [...y];
    const fit = fitARMA_CSS(yWork, params.p, params.q, false);
    const resAcf = computeACF(fit.residuals.slice(Math.max(params.p, params.q, 1)), 12);
    const qLast = resAcf[resAcf.length - 1];

    const yFc = forecastARFIMA(
      yWork.map((v) => v - fit.c),
      yWork.map((v) => v - fit.c),
      0,
      fit.ar,
      fit.ma,
      fit.residuals,
      params.horizon,
      fit.c,
      fit.sigma
    );
    const levelFc = [...yFc.mean];
    if (dInt >= 1) {
      let last = y[y.length - 1];
      for (let h = 0; h < levelFc.length; h++) {
        last += levelFc[h];
        levelFc[h] = last;
      }
    }

    const coefRows: Record<string, string | number | null>[] = [
      { term: 'Constant (c)', coef: fit.c, se: fit.se[0], tStat: fit.c / (fit.se[0] || 1), pVal: tTwoSidedP(fit.c / (fit.se[0] || 1), yWork.length - params.p - params.q - 1) },
    ];
    fit.ar.forEach((v, i) => {
      const se = fit.se[1 + i] ?? fit.sigma / Math.sqrt(yWork.length);
      coefRows.push({ term: `AR(${i + 1})`, coef: v, se, tStat: v / (se || 1), pVal: tTwoSidedP(v / (se || 1), yWork.length - params.p - params.q - 1) });
    });
    fit.ma.forEach((v, j) => {
      const se = fit.se[1 + params.p + j] ?? fit.sigma / Math.sqrt(yWork.length);
      coefRows.push({ term: `MA(${j + 1})`, coef: v, se, tStat: v / (se || 1), pVal: tTwoSidedP(v / (se || 1), yWork.length - params.p - params.q - 1) });
    });

    const tail = Math.min(40, y.length);
    const fcChart: Record<string, number | string | null>[] = [];
    for (let i = y.length - tail; i < y.length; i++) fcChart.push({ label: dates[i], actual: y[i], forecast: null, lo95: null, hi95: null });
    for (let h = 0; h < params.horizon; h++) {
      const seH = fit.sigma * Math.sqrt(h + 1);
      fcChart.push({
        label: `t+${h + 1}`,
        actual: null,
        forecast: Number(levelFc[h].toFixed(4)),
        lo95: Number((levelFc[h] - 1.96 * seH).toFixed(4)),
        hi95: Number((levelFc[h] + 1.96 * seH).toFixed(4)),
      });
    }

    return {
      ...base,
      headlineMetrics: [
        { label: 'Model Order', value: `(${params.p},${dInt},${params.q})`, detail: 'CSS' },
        { label: 'AIC / BIC', value: `${fmtNum(fit.aic, 1)} / ${fmtNum(fit.bic, 1)}` },
        { label: 'Sigma σ̂', value: fmtNum(fit.sigma, 4) },
        { label: 'Ljung-Box Q(12)', value: fmtNum(qLast?.qStat, 2), detail: `p=${fmtP(qLast?.qPVal)}`, tone: (qLast?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass' },
      ],
      verdict: {
        label: (qLast?.qPVal ?? 1) < 0.05 ? 'Residual Autocorrelation Remains · Consider Higher Order or ARFIMA' : 'Adequate Residual Fit · White Noise Passed',
        detail: `ARIMA(${params.p},${dInt},${params.q}) LogLik = ${fmtNum(fit.logLik, 2)}, Q(12) p=${fmtP(qLast?.qPVal)}.`,
        tone: (qLast?.qPVal ?? 1) < 0.05 ? 'warn' : 'pass',
      },
      tables: [
        {
          id: 'arima_tbl',
          title: `ARIMA(${params.p}, ${dInt}, ${params.q}) Estimates — ${yCol}`,
          columns: [
            { key: 'term', label: 'Parameter', align: 'left' },
            { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
            { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
            { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
            { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
          ],
          rows: coefRows,
        },
        {
          id: 'arima_fc_tbl',
          title: `${params.horizon}-Step Forecast`,
          columns: [
            { key: 'h', label: 'Horizon', align: 'center' },
            { key: 'fc', label: 'Forecast', align: 'right', decimals: 4 },
            { key: 'lo95', label: 'Lower 95%', align: 'right', decimals: 4 },
            { key: 'hi95', label: 'Upper 95%', align: 'right', decimals: 4 },
          ],
          rows: levelFc.map((v, i) => ({ h: `t+${i + 1}`, fc: v, lo95: v - 1.96 * fit.sigma * Math.sqrt(i + 1), hi95: v + 1.96 * fit.sigma * Math.sqrt(i + 1) })),
        },
      ],
      charts: [
        {
          id: 'arima_fc_chart',
          title: `${yCol} — ARIMA(${params.p},${dInt},${params.q}) Forecast Fan`,
          kind: 'forecast',
          xKey: 'label',
          series: [
            { key: 'actual', label: 'Observed', color: '#0f172a' },
            { key: 'forecast', label: 'Forecast', color: '#1e3a8a' },
          ],
          data: fcChart,
        },
        {
          id: 'arima_acf_chart',
          title: 'Residual ACF (±95% Band)',
          kind: 'bar_acf',
          xKey: 'lag',
          ciBound: 1.96 / Math.sqrt(yWork.length),
          series: [{ key: 'acf', label: 'Residual ACF', color: '#0f766e', type: 'bar' }],
          data: resAcf.map((r) => ({ lag: r.lag, acf: Number(r.acf.toFixed(4)) })),
        },
      ],
      notes: ['Switch to the SARIMA tab for seasonal orders, ARIMAX for exogenous regressors, or Auto AIC/BIC for order search.'],
      pythonCode: `from statsmodels.tsa.statespace.sarimax import SARIMAX\nmodel = SARIMAX(df['${yCol}'].dropna(), order=(${params.p}, ${dInt}, ${params.q}))\nres = model.fit(disp=False)\nprint(res.summary())\nprint(res.get_forecast(steps=${params.horizon}).summary_frame())`,
    };
  }

  // ---------------- BOX-TIAO INTERVENTION ----------------
  if (page.liveEngine === 'intervention') {
    const activeType: ModelParams['interventionType'] =
      sk === 'opt_1' ? 'pulse' : sk === 'opt_2' ? 'step' : sk === 'opt_3' ? 'ramp' : params.interventionType;
    const isTransfer = sk === 'opt_4';
    const t0 = Math.max(5, Math.min(y.length - 5, params.interventionIndex));
    const dummy = y.map((_, t) => {
      if (activeType === 'pulse') return t === t0 ? 1 : 0;
      if (activeType === 'ramp') return t >= t0 ? t - t0 + 1 : 0;
      return t >= t0 ? 1 : 0;
    });
    const yDep: number[] = [];
    const X: number[][] = [];
    for (let t = 1; t < y.length; t++) {
      yDep.push(y[t]);
      X.push([1, y[t - 1], dummy[t]]);
    }
    const ols = fitOLS(yDep, X);
    const phi = Math.max(-0.95, Math.min(0.95, ols.beta[1]));
    const omega = ols.beta[2];
    const pOmega = ols.pValues[2];
    const lrImpact = Math.abs(1 - phi) > 0.05 ? omega / (1 - phi) : omega;

    const transferPath = Array.from({ length: 16 }, (_, k) => ({
      k,
      impulse: Number((omega * phi ** k).toFixed(4)),
      cumulative: Number((omega * (Math.abs(1 - phi) > 1e-4 ? (1 - phi ** (k + 1)) / (1 - phi) : k + 1)).toFixed(4)),
    }));

    return {
      ...base,
      headlineMetrics: [
        { label: 'Intervention Date', value: dates[t0] ?? `Obs ${t0 + 1}`, detail: activeType },
        { label: 'Impact ω̂', value: fmtNum(omega, 4), detail: `p=${fmtP(pOmega)}`, tone: pOmega < 0.05 ? 'warn' : 'pass' },
        { label: 'Long-Run Impact', value: fmtNum(lrImpact, 4), detail: 'ω / (1−φ)' },
        { label: 'Model R²', value: fmtNum(ols.r2, 4) },
      ],
      verdict: {
        label: pOmega < 0.05 ? `Significant ${activeType.toUpperCase()} Intervention · Reject H₀` : `No Significant ${activeType.toUpperCase()} Effect`,
        detail: `Estimated impact ω̂ = ${fmtNum(omega, 4)} (t=${fmtNum(ols.tStats[2], 3)}, p=${fmtP(pOmega)}) at ${dates[t0] ?? t0}.`,
        tone: pOmega < 0.05 ? 'warn' : 'pass',
      },
      tables: isTransfer
        ? [
            {
              id: 'bt_transfer_tbl',
              title: `Dynamic Transfer Response (ω·φᵏ) — ${activeType.toUpperCase()}`,
              columns: [
                { key: 'k', label: 'Periods Post-Event', align: 'center', decimals: 0 },
                { key: 'impulse', label: 'Period Impact', align: 'right', decimals: 4 },
                { key: 'cumulative', label: 'Cumulative Impact', align: 'right', decimals: 4 },
              ],
              rows: transferPath,
            },
          ]
        : [
            {
              id: `bt_tbl_${activeType}`,
              title: `Box-Tiao ${activeType.toUpperCase()} Intervention Model — ${yCol}`,
              columns: [
                { key: 'term', label: 'Parameter', align: 'left' },
                { key: 'coef', label: 'Estimate', align: 'right', decimals: 4 },
                { key: 'se', label: 'Std. Error', align: 'right', decimals: 4 },
                { key: 'tStat', label: 't-stat', align: 'right', decimals: 3 },
                { key: 'pVal', label: 'p-value', align: 'right', isPValue: true },
              ],
              rows: [
                { term: 'Constant (c)', coef: ols.beta[0], se: ols.se[0], tStat: ols.tStats[0], pVal: ols.pValues[0] },
                { term: 'AR(1) φ', coef: ols.beta[1], se: ols.se[1], tStat: ols.tStats[1], pVal: ols.pValues[1] },
                { term: `Intervention ω (${activeType})`, coef: omega, se: ols.se[2], tStat: ols.tStats[2], pVal: pOmega },
              ],
            },
          ],
      charts: [
        isTransfer
          ? {
              id: 'bt_transfer_chart',
              title: `Dynamic Transfer Decay Curve (AR(1) φ=${fmtNum(phi, 3)})`,
              kind: 'line',
              xKey: 'k',
              refLineY: 0,
              series: [
                { key: 'impulse', label: 'Period Impact', color: '#1e3a8a' },
                { key: 'cumulative', label: 'Cumulative', color: '#0f766e', dashed: true },
              ],
              data: transferPath,
            }
          : {
              id: `bt_chart_${activeType}`,
              title: `${yCol} — Fitted ${activeType.toUpperCase()} Intervention vs Actual`,
              kind: 'line',
              xKey: 'date',
              series: [
                { key: 'actual', label: 'Actual', color: '#94a3b8' },
                { key: 'fitted', label: `Fitted (${activeType})`, color: '#1e3a8a' },
              ],
              data: yDep.map((v, i) => ({ date: dates[i + 1], actual: v, fitted: Number(ols.fitted[i].toFixed(4)) })),
            },
      ],
      notes: ['Adjust the intervention index above to test structural events at different dates.'],
      pythonCode: `from statsmodels.tsa.statespace.sarimax import SARIMAX\nimport numpy as np\ndummy = (np.arange(len(df)) ${activeType === 'pulse' ? '==' : '>='} ${t0}).astype(float)\nres = SARIMAX(df['${yCol}'], exog=dummy, order=(1,0,0)).fit(disp=False)\nprint(res.summary())`,
    };
  }

  // ---------------- ARIMA FAMILY FORECASTING ARENA ----------------
  const split = Math.max(15, Math.min(y.length - 6, Math.floor(y.length * params.trainRatio)));
  const yTrain = y.slice(0, split);
  const yTest = y.slice(split);
  const h = yTest.length;

  const evalMetrics = (pred: number[]) => {
    const errs = yTest.map((yt, i) => yt - pred[i]);
    const rmse = Math.sqrt(mean(errs.map((e) => e * e)));
    const mae = mean(errs.map(Math.abs));
    const mape = mean(yTest.map((yt, i) => (Math.abs(yt) > 1e-6 ? Math.abs(errs[i] / yt) * 100 : 0)));
    const rwErrs = yTest.map((yt, i) => yt - (i === 0 ? yTrain[yTrain.length - 1] : yTest[i - 1]));
    const theilU2 = rmse / (Math.sqrt(mean(rwErrs.map((e) => e * e))) || 1);
    return { errs, rmse, mae, mape, theilU2 };
  };

  const mArima = fitARMA_CSS(yTrain, params.p, params.q);
  const fcArima = forecastARFIMA(yTrain.map((v) => v - mArima.c), yTrain.map((v) => v - mArima.c), 0, mArima.ar, mArima.ma, mArima.residuals, h, mArima.c, mArima.sigma);
  const fcRW = new Array(h).fill(yTrain[yTrain.length - 1]);

  const mTr = mean(yTrain);
  const ycTr = yTrain.map((v) => v - mTr);
  const dTr = estimateGPH(ycTr).d;
  const wTr = applyFracDiff(ycTr, dTr);
  const mArfima = fitARMA_CSS(wTr, params.p, params.q);
  const fcArfima = forecastARFIMA(ycTr, wTr, dTr, mArfima.ar, mArfima.ma, mArfima.residuals, h, mTr, mArfima.sigma);

  const activeX = exogCols.length ? exogCols : dataset.numericColumns.filter((c) => c !== yCol).slice(0, 1);
  const xFull = activeX.map((c) => cleanSeries(getNumericSeries(dataset, c)));
  const XTr = Array.from({ length: split }, (_, t) => [1, ...xFull.map((col) => col[t])]);
  const olsTr = fitOLS(yTrain, XTr);
  const dXTr = estimateGPH(olsTr.residuals).d;
  const yFTr = applyFracDiff(yTrain, dXTr);
  const onesFTr = applyFracDiff(new Array(split).fill(1), dXTr);
  const xFTr = Array.from({ length: split }, (_, t) => [onesFTr[t], ...xFull.map((col) => applyFracDiff(col.slice(0, split), dXTr)[t])]);
  const fglsTr = fitOLS(yFTr.slice(6), xFTr.slice(6));
  const fcArfimaxMean = yTest.map((_, i) => fglsTr.beta[0] + activeX.reduce((s, _, j) => s + fglsTr.beta[j + 1] * xFull[j][split + i], 0));

  const e1 = evalMetrics(fcArima.mean);
  const e2 = evalMetrics(fcArfima.mean);
  const e3 = evalMetrics(fcArfimaxMean);
  const eRW = evalMetrics(fcRW);

  const pairwiseDM = (ea: number[], eb: number[]) => {
    const dLoss = ea.map((e, i) => e * e - eb[i] * eb[i]);
    const dmSe = std(dLoss) / Math.sqrt(Math.max(1, h));
    const stat = dmSe > 1e-12 ? mean(dLoss) / dmSe : 0;
    return { stat, p: tTwoSidedP(stat, Math.max(1, h - 1)) };
  };
  const dmMain = pairwiseDM(e2.errs, e1.errs);

  const board = [
    { model: `ARIMA(${params.p},0,${params.q})`, ...e1 },
    { model: `ARFIMA(${params.p},${fmtNum(dTr, 2)},${params.q})`, ...e2 },
    { model: `ARFIMAX(${params.p},${fmtNum(dXTr, 2)},${params.q})`, ...e3 },
    { model: 'Random Walk (Naive)', ...eRW },
  ].sort((a, b) => a.rmse - b.rmse);

  // Pairwise DM view
  if (sk === 'opt_2') {
    const named = [
      { label: 'ARIMA', errs: e1.errs },
      { label: 'ARFIMA', errs: e2.errs },
      { label: 'ARFIMAX', errs: e3.errs },
      { label: 'RW Naive', errs: eRW.errs },
    ];
    const dmRows: Record<string, string | number | null>[] = [];
    for (let i = 0; i < named.length; i++) {
      for (let j = i + 1; j < named.length; j++) {
        const res = pairwiseDM(named[i].errs, named[j].errs);
        dmRows.push({
          pair: `${named[i].label} vs ${named[j].label}`,
          stat: res.stat,
          p: res.p,
          winner: res.p < 0.05 ? (res.stat < 0 ? `${named[i].label} significantly better` : `${named[j].label} significantly better`) : 'Equal predictive accuracy',
        });
      }
    }
    return {
      ...base,
      headlineMetrics: [
        { label: 'ARFIMA vs ARIMA DM', value: fmtNum(dmMain.stat, 3), detail: `p=${fmtP(dmMain.p)}` },
        { label: 'Pairs Tested', value: String(dmRows.length) },
        { label: 'Holdout Horizon', value: String(h) },
        { label: 'Top RMSE Model', value: board[0].model.split('(')[0] },
      ],
      verdict: {
        label: 'Diebold-Mariano Pairwise Predictive Accuracy Matrix',
        detail: `Negative DM statistic favors the first-listed model (squared error loss).`,
        tone: 'neutral',
      },
      tables: [
        {
          id: 'dm_matrix_tbl',
          title: `Pairwise Diebold-Mariano Test (h = ${h})`,
          columns: [
            { key: 'pair', label: 'Comparison', align: 'left' },
            { key: 'stat', label: 'DM Stat', align: 'right', decimals: 3 },
            { key: 'p', label: 'p-value', align: 'right', isPValue: true },
            { key: 'winner', label: 'Conclusion (5%)', align: 'left' },
          ],
          rows: dmRows,
        },
      ],
      charts: [
        {
          id: 'dm_bar',
          title: 'Diebold-Mariano Statistics (Negative = First Better)',
          kind: 'bar_acf',
          xKey: 'pair',
          series: [{ key: 'stat', label: 'DM Stat', color: '#1e3a8a', type: 'bar' }],
          data: dmRows.map((r) => ({ pair: String(r.pair), stat: Number(Number(r.stat).toFixed(3)) })),
        },
      ],
      notes: ['H₀: Equal expected squared forecast error between pair of competing models.'],
      pythonCode: `from scipy import stats\n# Diebold-Mariano pairwise test\n# d_t = e1_t^2 - e2_t^2; DM = mean(d) / (std(d)/sqrt(h))`,
    };
  }

  // Forecast Fan & Interval Coverage view
  if (sk === 'opt_3') {
    const cov80 = (yTest.filter((yt, i) => yt >= fcArfima.lo80[i] && yt <= fcArfima.hi80[i]).length / h) * 100;
    const cov95 = (yTest.filter((yt, i) => yt >= fcArfima.lo95[i] && yt <= fcArfima.hi95[i]).length / h) * 100;
    const avgWidth95 = mean(yTest.map((_, i) => fcArfima.hi95[i] - fcArfima.lo95[i]));
    return {
      ...base,
      headlineMetrics: [
        { label: '95% PI Coverage', value: `${fmtNum(cov95, 1)}%`, tone: cov95 >= 85 ? 'pass' : 'warn', detail: 'Nominal 95%' },
        { label: '80% PI Coverage', value: `${fmtNum(cov80, 1)}%`, detail: 'Nominal 80%' },
        { label: 'Mean 95% Width', value: fmtNum(avgWidth95, 3) },
        { label: 'Holdout Points', value: String(h) },
      ],
      verdict: {
        label: `ARFIMA Empirical 95% Interval Coverage = ${fmtNum(cov95, 1)}%`,
        detail: `Mean interval width = ${fmtNum(avgWidth95, 3)} across ${h} out-of-sample steps.`,
        tone: cov95 >= 85 ? 'pass' : 'warn',
      },
      tables: [
        {
          id: 'coverage_tbl',
          title: `Forecast Interval Coverage Check — ${yCol}`,
          columns: [
            { key: 'date', label: 'Date', align: 'left' },
            { key: 'actual', label: 'Actual', align: 'right', decimals: 4 },
            { key: 'fc', label: 'ARFIMA Fc.', align: 'right', decimals: 4 },
            { key: 'lo95', label: 'Lower 95%', align: 'right', decimals: 4 },
            { key: 'hi95', label: 'Upper 95%', align: 'right', decimals: 4 },
            { key: 'in95', label: 'Inside 95%?', align: 'center' },
          ],
          rows: yTest.slice(0, 20).map((yt, i) => ({
            date: dates[split + i],
            actual: yt,
            fc: fcArfima.mean[i],
            lo95: fcArfima.lo95[i],
            hi95: fcArfima.hi95[i],
            in95: yt >= fcArfima.lo95[i] && yt <= fcArfima.hi95[i] ? 'Yes' : 'No',
          })),
        },
      ],
      charts: [
        {
          id: 'fan_cov_chart',
          title: 'ARFIMA Out-of-Sample Fan & Actual Realizations',
          kind: 'forecast',
          xKey: 'date',
          series: [
            { key: 'actual', label: 'Actual', color: '#0f172a' },
            { key: 'forecast', label: 'ARFIMA Forecast', color: '#1e3a8a' },
          ],
          data: yTest.map((yt, i) => ({
            date: dates[split + i],
            actual: yt,
            forecast: Number(fcArfima.mean[i].toFixed(4)),
            lo95: Number(fcArfima.lo95[i].toFixed(4)),
            hi95: Number(fcArfima.hi95[i].toFixed(4)),
          })),
        },
      ],
      notes: ['Well-calibrated 95% intervals should capture roughly 90–98% of realized holdout observations.'],
      pythonCode: `# Evaluate empirical 80%/95% prediction interval coverage\nin_95 = ((y_test >= lo95) & (y_test <= hi95)).mean() * 100\nprint(f'95% Coverage: {in_95:.1f}%')`,
    };
  }

  return {
    ...base,
    headlineMetrics: [
      { label: 'Best Model (RMSE)', value: board[0].model, detail: fmtNum(board[0].rmse, 4), tone: 'pass' },
      { label: 'Holdout Horizon', value: String(h), detail: `${((1 - params.trainRatio) * 100).toFixed(0)}% test split` },
      { label: 'DM (ARFIMA vs ARIMA)', value: fmtNum(dmMain.stat, 2), detail: `p=${fmtP(dmMain.p)}` },
      { label: 'Best Theil U₂', value: fmtNum(board[0].theilU2, 3), detail: board[0].theilU2 < 1 ? 'Beats naive' : '≥ Naive' },
    ],
    verdict: {
      label: `Top Out-of-Sample Performer: ${board[0].model}`,
      detail: `RMSE = ${fmtNum(board[0].rmse, 4)}, MAE = ${fmtNum(board[0].mae, 4)}, Theil U₂ = ${fmtNum(board[0].theilU2, 3)}.`,
      tone: 'pass',
    },
    tables: [
      {
        id: 'fc_arena_tbl',
        title: `Out-of-Sample Forecast Comparison — ${yCol} (h = ${h})`,
        columns: [
          { key: 'model', label: 'Model', align: 'left' },
          { key: 'rmse', label: 'RMSE', align: 'right', decimals: 4 },
          { key: 'mae', label: 'MAE', align: 'right', decimals: 4 },
          { key: 'mape', label: 'MAPE (%)', align: 'right', decimals: 2 },
          { key: 'theilU2', label: 'Theil U₂', align: 'right', decimals: 3 },
        ],
        rows: board.map(({ model, rmse, mae, mape, theilU2 }) => ({ model, rmse, mae, mape, theilU2 })),
        footnote: `Diebold-Mariano (ARFIMA vs ARIMA): stat = ${fmtNum(dmMain.stat, 3)}, p = ${fmtP(dmMain.p)}. Negative favors ARFIMA.`,
      },
    ],
    charts: [
      {
        id: 'arena_chart',
        title: `${yCol} — Holdout Actual vs Competing Forecasts`,
        kind: 'line',
        xKey: 'date',
        series: [
          { key: 'actual', label: 'Actual', color: '#0f172a' },
          { key: 'arima', label: 'ARIMA', color: '#64748b', dashed: true },
          { key: 'arfima', label: 'ARFIMA', color: '#1e3a8a' },
          { key: 'arfimax', label: 'ARFIMAX', color: '#0f766e' },
        ],
        data: yTest.map((yt, i) => ({
          date: dates[split + i],
          actual: yt,
          arima: Number(fcArima.mean[i].toFixed(4)),
          arfima: Number(fcArfima.mean[i].toFixed(4)),
          arfimax: Number(fcArfimaxMean[i].toFixed(4)),
        })),
      },
    ],
    notes: ['Adjust the Train Split slider in the parameter bar to stress-test forecast stability across different horizons.'],
    pythonCode: `from models.arfima_arfimax import compare_arima_family\nboard = compare_arima_family(df['${yCol}'], df[${JSON.stringify(activeX)}], p=${params.p}, q=${params.q}, train_ratio=${params.trainRatio})\nprint(board)`,
  };
}
