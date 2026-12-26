// Core numerical linear algebra, probability distributions, and statistical utilities

export function mean(arr: number[]): number {
  if (!arr.length) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

export function variance(arr: number[], ddof = 1): number {
  if (arr.length <= ddof) return 0;
  const m = mean(arr);
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    s += d * d;
  }
  return s / (arr.length - ddof);
}

export function std(arr: number[], ddof = 1): number {
  return Math.sqrt(Math.max(0, variance(arr, ddof)));
}

export function median(arr: number[]): number {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export function quantile(arr: number[], q: number): number {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const pos = Math.max(0, Math.min(s.length - 1, (s.length - 1) * q));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function skewness(arr: number[]): number {
  if (arr.length < 3) return 0;
  const m = mean(arr);
  const s = std(arr, 0);
  if (s === 0) return 0;
  return mean(arr.map((x) => ((x - m) / s) ** 3));
}

export function kurtosis(arr: number[]): number {
  if (arr.length < 4) return 3;
  const m = mean(arr);
  const s = std(arr, 0);
  if (s === 0) return 3;
  return mean(arr.map((x) => ((x - m) / s) ** 4));
}

export function correlation(x: number[], y: number[]): number {
  const n = Math.min(x.length, y.length);
  if (n < 3) return 0;
  const mx = mean(x.slice(0, n));
  const my = mean(y.slice(0, n));
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    const a = x[i] - mx;
    const b = y[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  const den = Math.sqrt(dx * dy);
  return den > 0 ? num / den : 0;
}

export function rankArray(arr: number[]): number[] {
  const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array(arr.length).fill(0);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].i] = r;
    i = j + 1;
  }
  return ranks;
}

export function spearmanCorr(x: number[], y: number[]): number {
  const n = Math.min(x.length, y.length);
  return correlation(rankArray(x.slice(0, n)), rankArray(y.slice(0, n)));
}

// ---------- Special functions & distributions ----------

function logGamma(z: number): number {
  const coef = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  let x = 0.99999999999980993;
  const zm = z - 1;
  for (let i = 0; i < coef.length; i++) {
    x += coef[i] / (zm + i + 1);
  }
  const t = zm + coef.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}

export function normalCdf(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

export function normalPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

export function normalInv(p: number): number {
  const clamped = Math.max(1e-10, Math.min(1 - 1e-10, p));
  // Beasley-Springer-Moro rational approximation
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  const ph = 1 - pl;
  if (clamped < pl) {
    const q = Math.sqrt(-2 * Math.log(clamped));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (clamped <= ph) {
    const q = clamped - 0.5;
    const r = q * q;
    return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const q = Math.sqrt(-2 * Math.log(1 - clamped));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

function regularizedGammaP(a: number, x: number): number {
  if (x <= 0) return 0;
  if (x < a + 1) {
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let n = 1; n <= 120; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-10) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
  }
  // Continued fraction for Q(a, x)
  let b = x + 1 - a;
  let c = 1 / 1e-30;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= 120; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = b + an / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-10) break;
  }
  return Math.max(0, Math.min(1, 1 - Math.exp(-x + a * Math.log(x) - logGamma(a)) * h));
}

export function chi2Cdf(x: number, df: number): number {
  if (x <= 0 || df <= 0) return 0;
  return regularizedGammaP(df / 2, x / 2);
}

export function chi2PValue(x: number, df: number): number {
  return Math.max(0, Math.min(1, 1 - chi2Cdf(x, df)));
}

function betaCf(a: number, b: number, x: number): number {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < 1e-30) d = 1e-30;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 120; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-10) break;
  }
  return h;
}

function regularizedBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betaCf(a, b, x)) / a;
  }
  return 1 - (bt * betaCf(b, a, 1 - x)) / b;
}

export function tCdf(t: number, df: number): number {
  if (df <= 0) return normalCdf(t);
  const x = df / (df + t * t);
  const ib = regularizedBeta(x, df / 2, 0.5);
  return t >= 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

export function tTwoSidedP(t: number, df: number): number {
  if (!Number.isFinite(t)) return 1;
  return Math.max(0, Math.min(1, 2 * (1 - tCdf(Math.abs(t), df))));
}

export function fCdf(f: number, df1: number, df2: number): number {
  if (f <= 0) return 0;
  const x = (df1 * f) / (df1 * f + df2);
  return regularizedBeta(x, df1 / 2, df2 / 2);
}

export function fPValue(f: number, df1: number, df2: number): number {
  if (!Number.isFinite(f) || f <= 0) return 1;
  return Math.max(0, Math.min(1, 1 - fCdf(f, df1, df2)));
}

export function invertCdf(cdfFn: (x: number) => number, target: number, lo: number, hi: number): number {
  let a = lo;
  let b = hi;
  for (let i = 0; i < 60; i++) {
    const mid = (a + b) / 2;
    if (cdfFn(mid) < target) a = mid;
    else b = mid;
  }
  return (a + b) / 2;
}

export function stars(p: number): string {
  if (!Number.isFinite(p)) return '';
  if (p < 0.01) return '***';
  if (p < 0.05) return '**';
  if (p < 0.1) return '*';
  return '';
}

export function fmtNum(v: number | null | undefined, dec = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(dec);
}

export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return '—';
  if (p < 0.0001) return '<0.0001';
  return p.toFixed(4);
}

// ---------- Matrix algebra ----------

export function transpose(A: number[][]): number[][] {
  if (!A.length) return [];
  const rows = A.length;
  const cols = A[0].length;
  const out: number[][] = Array.from({ length: cols }, () => new Array(rows).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[j][i] = A[i][j];
  }
  return out;
}

export function matMul(A: number[][], B: number[][]): number[][] {
  const m = A.length;
  const k = A[0].length;
  const n = B[0].length;
  const out: number[][] = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let l = 0; l < k; l++) {
      const a = A[i][l];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) out[i][j] += a * B[l][j];
    }
  }
  return out;
}

export function matVecMul(A: number[][], v: number[]): number[] {
  return A.map((row) => row.reduce((s, a, j) => s + a * v[j], 0));
}

export function invertMatrix(A: number[][]): number[][] | null {
  const n = A.length;
  const aug: number[][] = A.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(aug[col][col]);
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(aug[r][col]) > maxVal) {
        maxVal = Math.abs(aug[r][col]);
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) {
      // Ridge regularization fallback to handle near-collinear regressors cleanly
      aug[col][col] += 1e-8;
    } else if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }
    const piv = aug[col][col] || 1e-12;
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (Math.abs(factor) < 1e-15) continue;
      for (let j = 0; j < 2 * n; j++) aug[r][j] -= factor * aug[col][j];
    }
  }
  return aug.map((row) => row.slice(n));
}

export function cholesky(A: number[][]): number[][] {
  const n = A.length;
  const L: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) L[i][j] = Math.sqrt(Math.max(1e-10, sum));
      else L[i][j] = sum / L[j][j];
    }
  }
  return L;
}

export function detMatrix(A: number[][]): number {
  const n = A.length;
  const M = A.map((r) => [...r]);
  let det = 1;
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    }
    if (piv !== i) {
      [M[i], M[piv]] = [M[piv], M[i]];
      det = -det;
    }
    if (Math.abs(M[i][i]) < 1e-14) return 0;
    det *= M[i][i];
    for (let r = i + 1; r < n; r++) {
      const f = M[r][i] / M[i][i];
      for (let c = i; c < n; c++) M[r][c] -= f * M[i][c];
    }
  }
  return det;
}

// Jacobi eigenvalues for symmetric matrix
export function symmetricEigenvalues(A: number[][]): number[] {
  const n = A.length;
  const M = A.map((r) => [...r]);
  for (let iter = 0; iter < 80; iter++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (Math.abs(M[i][j]) > maxOff) {
          maxOff = Math.abs(M[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-10) break;
    const diff = M[q][q] - M[p][p];
    const t = Math.abs(M[p][q]) < 1e-14 ? 0 : (Math.sign(diff || 1) * Math.abs(M[p][q])) / (Math.abs(diff / 2) + Math.sqrt((diff / 2) ** 2 + M[p][q] ** 2));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;
    const app = M[p][p];
    const aqq = M[q][q];
    const apq = M[p][q];
    M[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    M[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    M[p][q] = 0;
    M[q][p] = 0;
    for (let i = 0; i < n; i++) {
      if (i !== p && i !== q) {
        const aip = M[i][p];
        const aiq = M[i][q];
        M[i][p] = M[p][i] = c * aip - s * aiq;
        M[i][q] = M[q][i] = s * aip + c * aiq;
      }
    }
  }
  return Array.from({ length: n }, (_, i) => M[i][i]).sort((a, b) => b - a);
}

// ---------- OLS, HAC Newey-West & Huber IRLS ----------

export interface OLSResult {
  beta: number[];
  se: number[];
  tStats: number[];
  pValues: number[];
  residuals: number[];
  fitted: number[];
  rss: number;
  tss: number;
  r2: number;
  adjR2: number;
  sigma2: number;
  sigma: number;
  aic: number;
  bic: number;
  hqic: number;
  logLik: number;
  fStat: number;
  fPValue: number;
  dw: number;
  n: number;
  k: number;
  df: number;
  cov: number[][];
  xtxInv: number[][];
}

export function fitOLS(y: number[], X: number[][], options?: { hac?: boolean; hacLag?: number; weights?: number[] }): OLSResult {
  const n = y.length;
  const k = X[0]?.length ?? 1;
  const df = Math.max(1, n - k);

  const W = options?.weights;
  const Xw = W ? X.map((row, i) => row.map((v) => v * Math.sqrt(Math.max(1e-6, W[i])))) : X;
  const yw = W ? y.map((v, i) => v * Math.sqrt(Math.max(1e-6, W[i]))) : y;

  const Xt = transpose(Xw);
  const XtX = matMul(Xt, Xw);
  const xtxInv = invertMatrix(XtX) ?? Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? 1 : 0)));
  const Xty = matVecMul(Xt, yw);
  const beta = matVecMul(xtxInv, Xty);

  const fitted = X.map((row) => row.reduce((s, v, j) => s + v * beta[j], 0));
  const residuals = y.map((yi, i) => yi - fitted[i]);
  const rss = residuals.reduce((s, e) => s + e * e, 0);
  const yMean = mean(y);
  const tss = y.reduce((s, yi) => s + (yi - yMean) ** 2, 0) || 1e-12;
  const r2 = Math.max(0, Math.min(1, 1 - rss / tss));
  const adjR2 = n > k ? 1 - ((1 - r2) * (n - 1)) / Math.max(1, n - k) : r2;
  const sigma2 = rss / df;
  const sigma = Math.sqrt(sigma2);

  let cov: number[][] = xtxInv.map((row) => row.map((v) => v * sigma2));

  if (options?.hac) {
    const L = options.hacLag ?? Math.max(1, Math.floor(4 * (n / 100) ** (2 / 9)));
    const S: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
    const score = X.map((row, i) => row.map((v) => v * residuals[i]));
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < k; i++) {
        for (let j = 0; j < k; j++) S[i][j] += score[t][i] * score[t][j];
      }
    }
    for (let lag = 1; lag <= Math.min(L, n - 2); lag++) {
      const w = 1 - lag / (L + 1);
      for (let t = lag; t < n; t++) {
        for (let i = 0; i < k; i++) {
          for (let j = 0; j < k; j++) {
            const g = score[t][i] * score[t - lag][j];
            S[i][j] += w * (g + score[t - lag][i] * score[t][j]);
          }
        }
      }
    }
    cov = matMul(matMul(xtxInv, S), xtxInv);
  }

  const se = cov.map((row, i) => Math.sqrt(Math.max(1e-14, row[i])));
  const tStats = beta.map((b, i) => b / (se[i] || 1e-12));
  const pValues = tStats.map((t) => tTwoSidedP(t, df));

  const logLik = -0.5 * n * (Math.log(2 * Math.PI) + 1 + Math.log(Math.max(1e-14, rss / n)));
  const aic = -2 * logLik + 2 * k;
  const bic = -2 * logLik + k * Math.log(Math.max(2, n));
  const hqic = -2 * logLik + 2 * k * Math.log(Math.log(Math.max(3, n)));

  const numDf = Math.max(1, k - 1);
  const fStat = k > 1 && rss > 0 ? ((tss - rss) / numDf) / (rss / df) : 0;
  const fP = k > 1 ? fPValue(fStat, numDf, df) : 1;

  let dwNum = 0;
  for (let i = 1; i < n; i++) dwNum += (residuals[i] - residuals[i - 1]) ** 2;
  const dw = rss > 0 ? dwNum / rss : 2;

  return { beta, se, tStats, pValues, residuals, fitted, rss, tss, r2, adjR2, sigma2, sigma, aic, bic, hqic, logLik, fStat, fPValue: fP, dw, n, k, df, cov, xtxInv };
}

export function fitHuberIRLS(y: number[], X: number[][], c = 1.345, maxIter = 25): OLSResult {
  let res = fitOLS(y, X);
  for (let iter = 0; iter < maxIter; iter++) {
    const absRes = res.residuals.map(Math.abs);
    const mad = median(absRes) / 0.6745 || res.sigma || 1;
    const weights = res.residuals.map((r) => {
      const u = Math.abs(r) / mad;
      return u <= c ? 1 : c / u;
    });
    const next = fitOLS(y, X, { weights });
    const delta = Math.max(...next.beta.map((b, i) => Math.abs(b - res.beta[i])));
    res = next;
    if (delta < 1e-6) break;
  }
  return res;
}

// ---------- ACF, PACF, Ljung-Box & Periodogram ----------

export function computeACF(y: number[], maxLag: number): { lag: number; acf: number; pacf: number; qStat: number; qPVal: number }[] {
  const n = y.length;
  const m = mean(y);
  const denom = y.reduce((s, v) => s + (v - m) ** 2, 0) || 1;
  const acfs: number[] = [1];
  const mLag = Math.min(maxLag, Math.floor(n / 2) - 1);
  for (let k = 1; k <= mLag; k++) {
    let num = 0;
    for (let t = k; t < n; t++) num += (y[t] - m) * (y[t - k] - m);
    acfs.push(num / denom);
  }

  // Durbin-Levinson recursion for PACF
  const pacfs: number[] = [1];
  const phi: number[][] = Array.from({ length: mLag + 1 }, () => new Array(mLag + 1).fill(0));
  for (let k = 1; k <= mLag; k++) {
    let num = acfs[k];
    let den = 1;
    for (let j = 1; j < k; j++) {
      num -= phi[k - 1][j] * acfs[k - j];
      den -= phi[k - 1][j] * acfs[j];
    }
    const val = Math.abs(den) > 1e-10 ? Math.max(-0.99, Math.min(0.99, num / den)) : 0;
    phi[k][k] = val;
    for (let j = 1; j < k; j++) {
      phi[k][j] = phi[k - 1][j] - val * phi[k - 1][k - j];
    }
    pacfs.push(val);
  }

  const out: { lag: number; acf: number; pacf: number; qStat: number; qPVal: number }[] = [];
  let qAcc = 0;
  for (let k = 1; k <= mLag; k++) {
    qAcc += (acfs[k] * acfs[k]) / Math.max(1, n - k);
    const q = n * (n + 2) * qAcc;
    out.push({
      lag: k,
      acf: acfs[k],
      pacf: pacfs[k],
      qStat: q,
      qPVal: chi2PValue(q, k),
    });
  }
  return out;
}

export function computePeriodogram(y: number[]): { freq: number; period: number; power: number }[] {
  const n = y.length;
  const m = mean(y);
  const yc = y.map((v) => v - m);
  const half = Math.floor(n / 2);
  const out: { freq: number; period: number; power: number }[] = [];
  for (let k = 1; k <= half; k++) {
    const omega = (2 * Math.PI * k) / n;
    let re = 0, im = 0;
    for (let t = 0; t < n; t++) {
      re += yc[t] * Math.cos(omega * t);
      im -= yc[t] * Math.sin(omega * t);
    }
    const power = (re * re + im * im) / (2 * Math.PI * n);
    out.push({ freq: omega, period: n / k, power });
  }
  return out;
}

export function nelderMead(fn: (x: number[]) => number, x0: number[], maxIter = 250, stepScale = 0.08): number[] {
  const n = x0.length;
  const simplex: { x: number[]; fx: number }[] = [{ x: [...x0], fx: fn(x0) }];
  for (let i = 0; i < n; i++) {
    const xi = [...x0];
    xi[i] = xi[i] !== 0 ? xi[i] * (1 + stepScale) : stepScale;
    simplex.push({ x: xi, fx: fn(xi) });
  }

  for (let iter = 0; iter < maxIter; iter++) {
    simplex.sort((a, b) => a.fx - b.fx);
    const spread = Math.abs(simplex[n].fx - simplex[0].fx);
    if (spread < 1e-7) break;

    const centroid = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) centroid[j] += simplex[i].x[j] / n;
    }

    const worst = simplex[n].x;
    const xr = centroid.map((c, j) => c + (c - worst[j]));
    const fr = fn(xr);

    if (fr >= simplex[0].fx && fr < simplex[n - 1].fx) {
      simplex[n] = { x: xr, fx: fr };
    } else if (fr < simplex[0].fx) {
      const xe = centroid.map((c, j) => c + 2 * (xr[j] - c));
      const fe = fn(xe);
      simplex[n] = fe < fr ? { x: xe, fx: fe } : { x: xr, fx: fr };
    } else {
      const xc = centroid.map((c, j) => c + 0.5 * (worst[j] - c));
      const fc = fn(xc);
      if (fc < simplex[n].fx) {
        simplex[n] = { x: xc, fx: fc };
      } else {
        for (let i = 1; i <= n; i++) {
          simplex[i].x = simplex[i].x.map((v, j) => simplex[0].x[j] + 0.5 * (v - simplex[0].x[j]));
          simplex[i].fx = fn(simplex[i].x);
        }
      }
    }
  }
  simplex.sort((a, b) => a.fx - b.fx);
  return simplex[0].x;
}

export function cleanSeries(values: (number | null)[]): number[] {
  const out: number[] = [];
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v));
  const fallback = valid.length ? mean(valid) : 0;
  let last = fallback;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || !Number.isFinite(v)) {
      out.push(last);
    } else {
      out.push(v);
      last = v;
    }
  }
  return out;
}

export function alignSeries(datasetRows: (number | null)[][]): number[][] {
  const len = datasetRows[0]?.length ?? 0;
  const cols = datasetRows.length;
  const aligned: number[][] = Array.from({ length: cols }, () => []);
  for (let i = 0; i < len; i++) {
    let ok = true;
    for (let c = 0; c < cols; c++) {
      if (datasetRows[c][i] === null || !Number.isFinite(datasetRows[c][i])) {
        ok = false;
        break;
      }
    }
    if (ok) {
      for (let c = 0; c < cols; c++) aligned[c].push(datasetRows[c][i] as number);
    }
  }
  return aligned;
}

/**
 * Parses a user-supplied comma-separated quantile list (e.g. "0.25, 0.5, 0.75"),
 * clamps values into [0.02, 0.98], deduplicates, and sorts asc/desc.
 */
export function parseQuantileGrid(
  gridStr: string | undefined,
  order: 'asc' | 'desc',
  fallback: number[] = [0.1, 0.25, 0.5, 0.75, 0.9]
): number[] {
  const parsed = (gridStr ?? '')
    .split(/[\s,;]+/)
    .map((s) => Number(s))
    .filter((v) => Number.isFinite(v) && v >= 0.02 && v <= 0.98)
    .map((v) => Number(v.toFixed(3)));
  const unique = Array.from(new Set(parsed.length >= 2 ? parsed : fallback));
  unique.sort((a, b) => (order === 'desc' ? b - a : a - b));
  return unique;
}

/**
 * Brock-Dechert-Scheinkman-LeBaron (1996) BDS independence test.
 * Returns correlation integrals C_1, C_m, standardized z-statistic, and two-sided p-value.
 */
export function computeBDSTest(
  series: number[],
  m: number,
  epsFactor = 0.7
): { m: number; eps: number; c1: number; cm: number; z: number; p: number } {
  const x = series.slice(-260); // cap for instant UI performance on very large daily samples
  const n = x.length;
  const s = std(x) || 1;
  const eps = epsFactor * s;
  const mm = Math.max(2, Math.min(5, Math.floor(m)));
  const nSub = Math.max(1, n - mm + 1);
  if (nSub < 15) {
    return { m: mm, eps, c1: 0, cm: 0, z: 0, p: 1 };
  }

  let c1Pairs = 0;
  let cmPairs = 0;
  const total1 = (n * (n - 1)) / 2;
  const totalM = (nSub * (nSub - 1)) / 2;

  // Compute C_1(eps) and K(eps) for asymptotic variance
  const counts = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(x[i] - x[j]) < eps) {
        c1Pairs++;
        counts[i]++;
        counts[j]++;
      }
    }
  }
  const c1 = c1Pairs / Math.max(1, total1);
  const kSum = counts.reduce((acc, cnt) => acc + cnt * cnt, 0);
  const kEst = Math.max(c1 * c1, kSum / Math.max(1, n * (n - 1) * (n - 2)));

  // Compute C_m(eps) using sup-norm distance
  for (let i = 0; i < nSub; i++) {
    for (let j = i + 1; j < nSub; j++) {
      let ok = true;
      for (let l = 0; l < mm; l++) {
        if (Math.abs(x[i + l] - x[j + l]) >= eps) {
          ok = false;
          break;
        }
      }
      if (ok) cmPairs++;
    }
  }
  const cm = cmPairs / Math.max(1, totalM);

  // Brock et al. (1996) asymptotic variance σ²_m
  let sumTerm = 0;
  for (let j = 1; j <= mm - 1; j++) {
    sumTerm += Math.pow(kEst, mm - j) * Math.pow(c1, 2 * j);
  }
  const sigmaSq =
    4 *
    (Math.pow(kEst, mm) +
      2 * sumTerm +
      Math.pow(mm - 1, 2) * Math.pow(c1, 2 * mm) -
      mm * mm * kEst * Math.pow(c1, 2 * mm - 2));
  const sigma = Math.sqrt(Math.max(1e-10, sigmaSq));
  const z = (Math.sqrt(nSub) * (cm - Math.pow(c1, mm))) / sigma;
  const p = Math.max(0, Math.min(1, 2 * (1 - normalCdf(Math.abs(z)))));
  return { m: mm, eps, c1, cm, z, p };
}

