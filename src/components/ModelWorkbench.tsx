import React, { useEffect, useMemo, useState } from 'react';
import { BookmarkPlus, Code2, Copy, Download, Play } from 'lucide-react';
import { AnalysisOutput, CatalogPage, Dataset, ModelParams } from '../types';
import { runAnalysisEngine } from '../math/econometrics';
import { ResultTable } from './ResultTable';
import { ChartCard } from './Charts';
import { downloadTextFile } from '../utils/exporters';

interface ModelWorkbenchProps {
  page: CatalogPage;
  dataset: Dataset;
  params: ModelParams;
  onUpdateParams: (patch: Partial<ModelParams>) => void;
  onPinOutput: (output: AnalysisOutput) => void;
  onOutputChange: (output: AnalysisOutput | null) => void;
  onOpenTransforms: () => void;
  onNotify: (msg: string) => void;
}

type OutTab = 'results' | 'charts' | 'equation' | 'python';

export const ModelWorkbench: React.FC<ModelWorkbenchProps> = ({
  page,
  dataset,
  params,
  onUpdateParams,
  onPinOutput,
  onOutputChange,
  onOpenTransforms,
  onNotify,
}) => {
  const [subOptionId, setSubOptionId] = useState(page.subOptions[0].id);
  const [activeTab, setActiveTab] = useState<OutTab>('results');
  const [output, setOutput] = useState<AnalysisOutput | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastRunTime, setLastRunTime] = useState<string>('');

  const activeSubOptionId = page.subOptions.some((o) => o.id === subOptionId)
    ? subOptionId
    : page.subOptions[0].id;

  useEffect(() => {
    setSubOptionId(page.subOptions[0].id);
    setActiveTab('results');
  }, [page.id, page.subOptions]);

  // Keep valid column selection when dataset changes
  const yCol = dataset.numericColumns.includes(params.yCol) ? params.yCol : dataset.numericColumns[0];
  const availableExog = useMemo(
    () => dataset.numericColumns.filter((c) => c !== yCol),
    [dataset.numericColumns, yCol]
  );
  const exogCols = useMemo(
    () => params.exogCols.filter((c) => availableExog.includes(c)),
    [params.exogCols, availableExog]
  );

  const allowsEmptyExog = ['markov_sw', 'ms_arx', 'tar_setar', 'mtar', 'star_lstar', 'star_estar', 'ur_classical'].includes(page.id);
  const effectiveExog = exogCols.length
    ? exogCols
    : allowsEmptyExog && params.exogCols.length === 0
    ? []
    : availableExog.slice(0, 2);
  const validNardlAsym = useMemo(
    () => params.nardlAsymCols.filter((c) => availableExog.includes(c)),
    [params.nardlAsymCols, availableExog]
  );
  const effectiveNardlAsym = validNardlAsym.length ? validNardlAsym : [effectiveExog[0]].filter(Boolean);
  const effectiveParams: ModelParams = {
    ...params,
    yCol,
    exogCols: effectiveExog,
    nardlAsymCols: effectiveNardlAsym,
  };

  const paramsKey = [
    page.id,
    activeSubOptionId,
    dataset.id,
    yCol,
    effectiveExog.join(','),
    effectiveNardlAsym.join(','),
    params.p,
    params.d,
    params.q,
    params.P,
    params.D,
    params.Q,
    params.seasonalPeriod,
    params.dMode,
    params.fixedD,
    params.exogScenario,
    params.exogShockPct,
    params.deterministic,
    params.fourierK,
    params.breakType,
    params.interventionIndex,
    params.interventionType,
    params.distribution,
    params.testStatInput,
    params.df1,
    params.horizon,
    params.trainRatio,
    params.maxLag,
    params.quantileOrder,
    params.quantileGrid,
    params.delayD,
    params.regimeCount,
    params.alpha,
    params.bootstrapReps,
    params.surface3D ? '3d' : '2d',
  ].join('|');

  const execute = (manual = false) => {
    setError(null);
    try {
      const res = runAnalysisEngine(page, activeSubOptionId, dataset, effectiveParams);
      setOutput(res);
      onOutputChange(res);
      const stamp = new Date().toLocaleTimeString([], { hour12: false });
      setLastRunTime(stamp);
      if (manual) {
        onNotify(`Updated "${res.subOptionLabel}" (${stamp}).`);
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Estimation failed. Check selected series and parameters.';
      setError(msg);
    }
  };

  // Auto-run whenever page, sub-option, dataset, or model parameters change
  useEffect(() => {
    execute(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paramsKey]);

  const handleSelectSubOption = (optId: string) => {
    setSubOptionId(optId);
    const patch: Partial<ModelParams> = {};
    if (page.id === 'arfima') {
      if (optId.endsWith('__opt_1')) patch.dMode = 'gph';
      else if (optId.endsWith('__opt_2')) patch.dMode = 'whittle';
      else if (optId.endsWith('__opt_3')) patch.dMode = 'css_grid';
      else if (optId.endsWith('__opt_4')) patch.dMode = 'fixed';
    } else if (page.id === 'arima_intervention') {
      if (optId.endsWith('__opt_1')) patch.interventionType = 'pulse';
      else if (optId.endsWith('__opt_2')) patch.interventionType = 'step';
      else if (optId.endsWith('__opt_3')) patch.interventionType = 'ramp';
    } else if (page.id === 'ref_distributions') {
      if (optId.endsWith('__opt_2')) patch.distribution = 'chi2';
      else if (optId.endsWith('__opt_3')) patch.distribution = 'adf';
    }
    if (Object.keys(patch).length > 0) {
      onUpdateParams(patch);
    }
  };

  const toggleExog = (col: string) => {
    const current = exogCols.length
      ? exogCols
      : allowsEmptyExog && params.exogCols.length === 0
      ? []
      : availableExog.slice(0, 2);
    if (current.includes(col)) {
      if (!allowsEmptyExog && current.length === 1) return;
      onUpdateParams({ exogCols: current.filter((c) => c !== col) });
    } else {
      if (page.family === 'var' && current.length >= 7) {
        onNotify('VAR systems support up to 8 total series (1 primary + 7 additional).');
        return;
      }
      if (allowsEmptyExog && page.id !== 'ur_classical' && current.length >= 6) {
        onNotify('This model supports up to 6 explanatory variables.');
        return;
      }
      onUpdateParams({ exogCols: [...current, col] });
    }
  };

  const toggleNardlAsym = (col: string) => {
    const asymSet = new Set(effectiveNardlAsym);
    const allSet = new Set(effectiveExog);
    if (asymSet.has(col)) {
      // Allow moving to excluded only if at least one other explanatory variable remains
      if (allSet.size <= 1) return;
      asymSet.delete(col);
      allSet.delete(col);
    } else {
      asymSet.add(col);
      allSet.add(col);
    }
    onUpdateParams({
      nardlAsymCols: Array.from(asymSet),
      exogCols: Array.from(allSet),
    });
  };

  const toggleNardlSym = (col: string) => {
    const asymSet = new Set(effectiveNardlAsym);
    const symSet = new Set(effectiveExog.filter((c) => !asymSet.has(c)));
    if (symSet.has(col)) {
      if (asymSet.size + symSet.size <= 1) return;
      symSet.delete(col);
    } else {
      asymSet.delete(col);
      symSet.add(col);
    }
    onUpdateParams({
      nardlAsymCols: Array.from(asymSet),
      exogCols: Array.from(new Set([...asymSet, ...symSet])),
    });
  };

  const isArfimaLike = page.liveEngine === 'arfima' || page.liveEngine === 'arfimax';
  const isArimaLike = ['arima', 'robust_arima', 'arfima', 'arfimax', 'arima_forecast'].includes(page.liveEngine ?? '');
  const isBreakOrInt = page.isIntervention || page.liveEngine === 'chow' || page.liveEngine === 'intervention';
  const isDist = page.liveEngine === 'distributions';
  const isQuantilePage =
    page.liveEngine === 'quantile_reg' ||
    page.liveEngine === 'qqr' ||
    ['ur_quantile', 'coint_quantile', 'qardl', 'qnardl', 'qqardl', 'qw_qq_krls', 'qw_wqr', 'qw_wqqr', 'caus_quantile', 'lp_quantile'].includes(page.id);
  const isWaveletPage =
    page.liveEngine === 'wavelet_coherence' ||
    ['coint_wavelet', 'qw_wqr', 'qw_wqqr', 'qw_partial_wtc', 'qw_q_coherency', 'qw_qq_krls'].includes(page.id);
  const isNardlPage = page.liveEngine === 'nardl' || page.id === 'nardl_fourier';
  const isMarkovPage = page.id === 'markov_sw' || page.id === 'ms_arx';
  const isArdlFamily = page.family === 'ardl' || ['ardl', 'nardl', 'fourier_ardl', 'robust_ardl'].includes(page.liveEngine ?? '');
  const isVolatilityFamily = page.family === 'volatility' || ['garch', 'gjr_garch', 'egarch'].includes(page.liveEngine ?? '');
  const isVarFamily =
    page.family === 'var' ||
    ['var', 'granger', 'toda_yamamoto'].includes(page.liveEngine ?? '');
  const isCausalityFamily = page.family === 'causality';
  const isUnitRootFamily = page.family === 'unit_root';
  const isCointFamily = page.family === 'cointegration';
  const isDiagLagPage = ['diag_ljung_box', 'diag_bg_lm', 'diag_dw', 'diag_arch_lm', 'diag_bds_nonlinear'].includes(page.id);
  const isLpOrMlPage = ['lp_base', 'lp_quantile', 'lp_state_dep', 'midas', 'ml_linear', 'ml_trees', 'ml_lstm'].includes(page.id);
  const isQarPage = page.id === 'qw_qar';
  const isThresholdStarPage = [
    'coint_nonlinear',
    'tar_setar',
    'mtar',
    'star_lstar',
    'star_estar',
  ].includes(page.id);
  const pMin = isVarFamily || isCausalityFamily || isLpOrMlPage || isQarPage || isDiagLagPage || (isThresholdStarPage && page.id !== 'coint_nonlinear') ? 1 : 0;
  const pMax = isDiagLagPage ? 12 : isVarFamily || isCausalityFamily || isUnitRootFamily || isLpOrMlPage || isQarPage ? 8 : isVolatilityFamily ? 3 : 6;
  const pLabel = isVarFamily
    ? 'VAR Lag Order (p)'
    : isCausalityFamily
    ? 'Causality Lag (p)'
    : isVolatilityFamily
    ? 'GARCH Order (p)'
    : isUnitRootFamily
    ? 'Test Lag Order (p)'
    : isCointFamily
    ? 'Lag / Lead Order (p)'
    : isDiagLagPage
    ? 'Test Lag Order (p)'
    : isMarkovPage
    ? 'AR Order (p)'
    : 'AR / Lag Order (p)';
  const showExogLagQ = isArdlFamily || isMarkovPage || (isThresholdStarPage && page.id !== 'coint_nonlinear') || isVolatilityFamily;
  const showLagP =
    isArimaLike ||
    isVarFamily ||
    isArdlFamily ||
    isMarkovPage ||
    isThresholdStarPage ||
    isVolatilityFamily ||
    isCausalityFamily ||
    isUnitRootFamily ||
    isCointFamily ||
    isDiagLagPage ||
    isLpOrMlPage ||
    isQarPage;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-6 py-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="font-mono text-xs text-slate-500">
            {page.code} · {page.familyLabel} ·{' '}
            <span className="text-emerald-700 font-medium">
              {page.mode === 'live' ? 'Live In-Browser Engine' : 'Live Proxy Engine + Python Spec'}
            </span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-slate-900">{page.title}</h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-600">{page.summary}</p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {page.id === 'exp_transforms' && (
            <button
              type="button"
              onClick={onOpenTransforms}
              className="rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap"
            >
              Open 99-Formula Studio
            </button>
          )}
          {output && (
            <>
              <button
                type="button"
                onClick={() => {
                  onPinOutput(output);
                  onNotify(`Pinned "${page.title}" to Empirical Notebook.`);
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap"
              >
                <BookmarkPlus className="h-3.5 w-3.5" />
                Pin to Notebook
              </button>
              <button
                type="button"
                onClick={() => {
                  downloadTextFile(`${page.id}.py`, output.pythonCode, 'text/x-python;charset=utf-8');
                  onNotify(`Downloaded ${page.id}.py`);
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5" />
                .py
              </button>
            </>
          )}
        </div>
      </div>

      {/* Sub-option segmented selector */}
      <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1">
        {page.subOptions.map((opt) => (
          <button
            key={opt.id}
            type="button"
            onClick={() => handleSelectSubOption(opt.id)}
            className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              activeSubOptionId === opt.id
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>

      {/* Parameter & Variable Binding Control Panel */}
      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <label className="block text-xs lg:col-span-2">
            <span className="font-medium text-slate-700">Target / Primary Series (y)</span>
            <select
              value={yCol}
              onChange={(e) => onUpdateParams({ yCol: e.target.value })}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs focus:border-blue-800 focus:outline-none"
            >
              {dataset.numericColumns.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>

          {isMarkovPage && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Regimes (K)</span>
              <select
                value={params.regimeCount}
                onChange={(e) => onUpdateParams({ regimeCount: Math.max(2, Math.min(5, Number(e.target.value) || 2)) })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums focus:border-blue-800 focus:outline-none"
              >
                {[2, 3, 4, 5].map((k) => (
                  <option key={k} value={k}>
                    {k} regimes
                  </option>
                ))}
              </select>
            </label>
          )}

          {showLagP && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">{pLabel}</span>
                <input
                  type="number"
                  min={pMin}
                  max={pMax}
                  value={params.p}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    const next = Number.isFinite(parsed) ? parsed : pMin;
                    onUpdateParams({ p: Math.max(pMin, Math.min(pMax, next)) });
                  }}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                />
              </label>

              {showExogLagQ && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">
                    {isVolatilityFamily ? 'ARCH Order (q)' : 'Exog Lag (q)'}
                  </span>
                  <input
                    type="number"
                    min={isVolatilityFamily ? 1 : 0}
                    max={4}
                    value={isVolatilityFamily ? Math.max(1, params.q) : params.q}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      const minQ = isVolatilityFamily ? 1 : 0;
                      onUpdateParams({ q: Math.max(minQ, Math.min(4, Number.isFinite(val) ? val : minQ)) });
                    }}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                  />
                </label>
              )}

              {isArimaLike && !isArfimaLike && !isVolatilityFamily && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">Diff Order (d)</span>
                  <input
                    type="number"
                    min={0}
                    max={2}
                    value={params.d}
                    onChange={(e) => {
                      const val = Math.max(0, Math.min(2, Number(e.target.value) || 0));
                      onUpdateParams({ d: val });
                    }}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                  />
                </label>
              )}

              {isThresholdStarPage && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">Delay (d)</span>
                  <input
                    type="number"
                    min={1}
                    max={4}
                    value={params.delayD}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      onUpdateParams({
                        delayD: Math.max(1, Math.min(4, Number.isFinite(val) ? val : 1)),
                      });
                    }}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                  />
                </label>
              )}

              {isArimaLike && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">MA Order (q)</span>
                  <input
                    type="number"
                    min={0}
                    max={5}
                    value={params.q}
                    onChange={(e) => onUpdateParams({ q: Math.max(0, Math.min(5, Number(e.target.value) || 0)) })}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                  />
                </label>
              )}

              {page.liveEngine === 'arima' && activeSubOptionId.endsWith('__opt_2') && (
                <>
                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">Seasonal AR (P)</span>
                    <input
                      type="number"
                      min={0}
                      max={2}
                      value={params.P}
                      onChange={(e) => onUpdateParams({ P: Math.max(0, Math.min(2, Number(e.target.value) || 0)) })}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                    />
                  </label>
                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">Seasonal Diff (D)</span>
                    <input
                      type="number"
                      min={0}
                      max={1}
                      value={params.D}
                      onChange={(e) => onUpdateParams({ D: Math.max(0, Math.min(1, Number(e.target.value) || 0)) })}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                    />
                  </label>
                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">Seasonal MA (Q)</span>
                    <input
                      type="number"
                      min={0}
                      max={2}
                      value={params.Q}
                      onChange={(e) => onUpdateParams({ Q: Math.max(0, Math.min(2, Number(e.target.value) || 0)) })}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                    />
                  </label>
                  <label className="block text-xs">
                    <span className="font-medium text-slate-700">Seasonal Period (s)</span>
                    <input
                      type="number"
                      min={2}
                      max={24}
                      value={params.seasonalPeriod}
                      onChange={(e) => onUpdateParams({ seasonalPeriod: Math.max(2, Math.min(24, Number(e.target.value) || 4)) })}
                      className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                    />
                  </label>
                </>
              )}
            </>
          )}

          {isArfimaLike && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Fractional d Method</span>
                <select
                  value={params.dMode}
                  onChange={(e) => onUpdateParams({ dMode: e.target.value as ModelParams['dMode'] })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="gph">GPH Log-Periodogram</option>
                  <option value="whittle">Whittle Approximation</option>
                  <option value="css_grid">Profile CSS Grid</option>
                  <option value="fixed">Fixed d</option>
                </select>
              </label>

              {params.dMode === 'fixed' && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">Fixed d (−0.45..0.48)</span>
                  <input
                    type="number"
                    min={-0.45}
                    max={0.48}
                    step={0.05}
                    value={params.fixedD}
                    onChange={(e) => onUpdateParams({ fixedD: Math.max(-0.45, Math.min(0.48, Number(e.target.value) || 0)) })}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                  />
                </label>
              )}
            </>
          )}

          {page.liveEngine === 'arfimax' && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Future X Scenario</span>
                <select
                  value={params.exogScenario}
                  onChange={(e) => onUpdateParams({ exogScenario: e.target.value as ModelParams['exogScenario'] })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="last">Hold Last Value</option>
                  <option value="mean">Revert to Mean</option>
                  <option value="drift">Linear Drift</option>
                  <option value="shock_up">Positive Shock (+{params.exogShockPct}%)</option>
                  <option value="shock_down">Negative Shock (−{params.exogShockPct}%)</option>
                </select>
              </label>
              {(params.exogScenario === 'shock_up' || params.exogScenario === 'shock_down' || activeSubOptionId.endsWith('__opt_4')) && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">Shock Size (%)</span>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    step={1}
                    value={params.exogShockPct}
                    onChange={(e) => onUpdateParams({ exogShockPct: Math.max(1, Math.min(100, Number(e.target.value) || 10)) })}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                  />
                </label>
              )}
            </>
          )}

          {(['unit_root', 'fourier_adf', 'zivot_andrews'].includes(page.liveEngine ?? '') || isVarFamily || isArdlFamily) && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Deterministic Term</span>
              <select
                value={params.deterministic}
                onChange={(e) => onUpdateParams({ deterministic: e.target.value as ModelParams['deterministic'] })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
              >
                <option value="c">Intercept (c)</option>
                <option value="ct">Intercept + Trend (ct)</option>
                <option value="none">None</option>
              </select>
            </label>
          )}

          {(isVarFamily || isArdlFamily) && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Significance (α)</span>
              <select
                value={params.alpha}
                onChange={(e) => onUpdateParams({ alpha: Number(e.target.value) || 0.05 })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
              >
                <option value={0.01}>1% (0.01)</option>
                <option value={0.05}>5% (0.05)</option>
                <option value={0.1}>10% (0.10)</option>
              </select>
            </label>
          )}

          {page.id === 'ardl_bootstrap' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Bootstrap Reps (B)</span>
              <input
                type="number"
                min={80}
                max={500}
                step={20}
                value={params.bootstrapReps}
                onChange={(e) =>
                  onUpdateParams({
                    bootstrapReps: Math.max(80, Math.min(500, Math.round(Number(e.target.value) || 200))),
                  })
                }
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
              />
            </label>
          )}

          {(page.liveEngine === 'fourier_adf' || page.liveEngine === 'fourier_ardl') && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Fourier Frequency k</span>
              <input
                type="number"
                min={0.5}
                max={5}
                step={0.5}
                value={params.fourierK}
                onChange={(e) => onUpdateParams({ fourierK: Math.max(0.5, Math.min(5, Number(e.target.value) || 1)) })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
              />
            </label>
          )}

          {page.liveEngine === 'zivot_andrews' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Break Spec</span>
              <select
                value={params.breakType}
                onChange={(e) => onUpdateParams({ breakType: e.target.value as ModelParams['breakType'] })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
              >
                <option value="c">Intercept Break (C)</option>
                <option value="t">Trend Break (T)</option>
                <option value="ct">Both (C/T)</option>
              </select>
            </label>
          )}

          {isBreakOrInt && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Break / Event Obs #</span>
                <input
                  type="number"
                  min={5}
                  max={Math.max(10, dataset.rows.length - 5)}
                  value={params.interventionIndex}
                  onChange={(e) => onUpdateParams({ interventionIndex: Number(e.target.value) || 20 })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                />
              </label>
              {page.liveEngine === 'intervention' && (
                <label className="block text-xs">
                  <span className="font-medium text-slate-700">Intervention Type</span>
                  <select
                    value={params.interventionType}
                    onChange={(e) => onUpdateParams({ interventionType: e.target.value as ModelParams['interventionType'] })}
                    className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  >
                    <option value="step">Step (Level Shift)</option>
                    <option value="pulse">Pulse (One-time)</option>
                    <option value="ramp">Ramp (Gradual)</option>
                  </select>
                </label>
              )}
            </>
          )}

          {isDist && (
            <>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Distribution</span>
                <select
                  value={params.distribution}
                  onChange={(e) => onUpdateParams({ distribution: e.target.value as ModelParams['distribution'] })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="normal">Normal (z)</option>
                  <option value="t">Student-t</option>
                  <option value="chi2">Chi-Square (χ²)</option>
                  <option value="f">F-Distribution</option>
                  <option value="adf">Dickey-Fuller (ADF)</option>
                </select>
              </label>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Statistic Value</span>
                <input
                  type="number"
                  step={0.1}
                  value={params.testStatInput}
                  onChange={(e) => onUpdateParams({ testStatInput: Number(e.target.value) || 0 })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                />
              </label>
              <label className="block text-xs">
                <span className="font-medium text-slate-700">df₁</span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={params.df1}
                  onChange={(e) => onUpdateParams({ df1: Math.max(1, Number(e.target.value) || 1) })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
                />
              </label>
            </>
          )}

          {(isArimaLike || isVarFamily || page.liveEngine === 'local_projections') && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Horizon (H)</span>
              <input
                type="number"
                min={4}
                max={36}
                value={params.horizon}
                onChange={(e) => onUpdateParams({ horizon: Math.max(4, Math.min(36, Number(e.target.value) || 12)) })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
              />
            </label>
          )}

          {page.liveEngine === 'arima_forecast' && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Train Split ({Math.round(params.trainRatio * 100)}%)</span>
              <input
                type="range"
                min={0.6}
                max={0.9}
                step={0.05}
                value={params.trainRatio}
                onChange={(e) => onUpdateParams({ trainRatio: Number(e.target.value) })}
                className="mt-2.5 w-full"
              />
            </label>
          )}

          {(['explore_autocorr', 'lag_selection'].includes(page.liveEngine ?? '')) && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Max Lag</span>
              <input
                type="number"
                min={2}
                max={24}
                value={params.maxLag}
                onChange={(e) => onUpdateParams({ maxLag: Math.max(2, Math.min(24, Number(e.target.value) || 12)) })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums"
              />
            </label>
          )}

          {isQuantilePage && (
            <>
              <label className="block text-xs lg:col-span-2">
                <span className="font-medium text-slate-700">Quantile Order</span>
                <select
                  value={params.quantileOrder}
                  onChange={(e) => onUpdateParams({ quantileOrder: e.target.value as 'asc' | 'desc' })}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="asc">Increasing quantiles (low → high)</option>
                  <option value="desc">Decreasing quantiles (high → low)</option>
                </select>
              </label>

              <div className="block text-xs lg:col-span-3">
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor="manual-quantiles-input" className="font-medium text-slate-700">
                    Manual Quantiles (τ)
                  </label>
                  <div className="flex items-center gap-1">
                    {([
                      ['3', '0.25, 0.50, 0.75'],
                      ['5', '0.10, 0.25, 0.50, 0.75, 0.90'],
                      ['7', '0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90'],
                      ['9', '0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90'],
                    ] as const).map(([label, preset]) => (
                      <button
                        key={label}
                        type="button"
                        onClick={() => onUpdateParams({ quantileGrid: preset })}
                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] transition-colors ${
                          params.quantileGrid.replace(/\s+/g, '') === preset.replace(/\s+/g, '')
                            ? 'border-blue-900 bg-blue-900 text-white'
                            : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-100'
                        }`}
                        title={`Set ${label} quantiles: ${preset}`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
                <input
                  id="manual-quantiles-input"
                  type="text"
                  value={params.quantileGrid}
                  onChange={(e) => onUpdateParams({ quantileGrid: e.target.value })}
                  placeholder="e.g. 0.25, 0.50, 0.75"
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs tabular-nums focus:border-blue-800 focus:outline-none"
                />
              </div>
            </>
          )}

          {(isQuantilePage || isWaveletPage) && (
            <label className="block text-xs">
              <span className="font-medium text-slate-700">Figure Mode</span>
              <select
                value={params.surface3D ? '3d' : '2d'}
                onChange={(e) => onUpdateParams({ surface3D: e.target.value === '3d' })}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
              >
                <option value="2d">2D Figure / Heatmap</option>
                <option value="3d">3D Surface Figure</option>
              </select>
            </label>
          )}
        </div>

        {/* NARDL Asymmetric vs Symmetric Explanatory Variable Selectors */}
        {isNardlPage && availableExog.length > 0 ? (
          <div className="space-y-2.5 border-t border-slate-200 pt-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="min-w-[195px] text-xs font-medium text-blue-900">
                Asymmetric Variables (X⁺ / X⁻):
              </span>
              {availableExog.map((col) => {
                const isAsym = effectiveNardlAsym.includes(col);
                return (
                  <button
                    key={`asym_${col}`}
                    type="button"
                    onClick={() => toggleNardlAsym(col)}
                    className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      isAsym
                        ? 'border-blue-900 bg-blue-900 text-white'
                        : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    {col}{isAsym ? ' (±)' : ''}
                  </button>
                );
              })}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="min-w-[195px] text-xs font-medium text-teal-800">
                Symmetric Variables (Linear X):
              </span>
              {availableExog.map((col) => {
                const isSym =
                  effectiveExog.includes(col) && !effectiveNardlAsym.includes(col);
                return (
                  <button
                    key={`sym_${col}`}
                    type="button"
                    onClick={() => toggleNardlSym(col)}
                    className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      isSym
                        ? 'border-teal-700 bg-teal-700 text-white'
                        : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    {col}
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          /* Multi-select Exogenous X / System variables */
          (page.needsExog || page.family === 'var' || isMarkovPage || isThresholdStarPage) && availableExog.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 border-t border-slate-200 pt-3">
              <span className="text-xs font-medium text-slate-700">
                {page.family === 'var'
                  ? `System Series (X, ${1 + effectiveParams.exogCols.length}/8 total):`
                  : page.id === 'ur_classical'
                  ? `Additional Variables in Table (${1 + effectiveParams.exogCols.length}/${dataset.numericColumns.length} tested):`
                  : allowsEmptyExog
                  ? `Explanatory Variables (X, ${effectiveParams.exogCols.length}/6 — optional):`
                  : 'Exogenous / Explanatory Series (X):'}
              </span>
              {availableExog.map((col) => {
                const active = effectiveParams.exogCols.includes(col);
                return (
                  <button
                    key={col}
                    type="button"
                    onClick={() => toggleExog(col)}
                    className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      active
                        ? 'border-blue-900 bg-blue-900 text-white'
                        : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    {col}
                  </button>
                );
              })}
              {page.id === 'ur_classical' && (
                <button
                  type="button"
                  onClick={() => onUpdateParams({ exogCols: availableExog })}
                  className="rounded-md border border-blue-200 bg-blue-50 px-2 py-1 text-[11px] font-medium text-blue-900 hover:bg-blue-100 whitespace-nowrap"
                >
                  Select All
                </button>
              )}
              {allowsEmptyExog && effectiveParams.exogCols.length > 0 && (
                <button
                  type="button"
                  onClick={() => onUpdateParams({ exogCols: [] })}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-800 whitespace-nowrap"
                >
                  {page.id === 'ur_classical' ? 'Primary Only' : 'Clear X (Pure AR)'}
                </button>
              )}
            </div>
          )
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-3">
          <div className="font-mono text-[11px] text-slate-500">
            Dataset: {dataset.name} · N={dataset.rows.length} ({dataset.frequency})
            {lastRunTime && <span className="ml-2 text-emerald-700">· Updated {lastRunTime}</span>}
          </div>
          <button
            type="button"
            onClick={() => execute(true)}
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5" />
            Run Analysis
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">{error}</div>
      )}

      {output && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-slate-500">
            <span className="font-medium text-slate-700">Active View: {output.subOptionLabel}</span>
            {lastRunTime && <span>Computed {lastRunTime}</span>}
          </div>
          {/* Headline metrics strip */}
          <div className="grid grid-cols-2 gap-4 border-y border-slate-200 py-4 lg:grid-cols-4">
            {output.headlineMetrics.map((m) => (
              <div key={`${output.pageId}:${output.subOptionId}:${m.label}`}>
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
                {m.detail && <div className="text-[11px] text-slate-500">{m.detail}</div>}
              </div>
            ))}
          </div>

          {/* Verdict line */}
          {output.verdict && (
            <div className="rounded-md border border-slate-200 bg-slate-50 px-4 py-3 text-xs">
              <span
                className={`font-semibold ${
                  output.verdict.tone === 'pass'
                    ? 'text-emerald-800'
                    : output.verdict.tone === 'warn'
                    ? 'text-amber-800'
                    : output.verdict.tone === 'fail'
                    ? 'text-red-800'
                    : 'text-slate-900'
                }`}
              >
                {output.verdict.label}
              </span>
              <span className="mx-2 text-slate-400">·</span>
              <span className="text-slate-700">{output.verdict.detail}</span>
            </div>
          )}

          {/* Output tabs */}
          <div className="flex items-center gap-6 border-b border-slate-200 text-xs font-medium">
            {([
              ['results', `Tables & Figures (${output.tables.length})`],
              ['charts', `Figures Only (${output.charts.length})`],
              ['equation', 'Equation & Notes'],
              ['python', 'Python / Streamlit Code'],
            ] as const).map(([id, lbl]) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`whitespace-nowrap border-b-2 pb-2.5 transition-colors ${
                  activeTab === id ? 'border-blue-900 text-slate-900' : 'border-transparent text-slate-500 hover:text-slate-800'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          {activeTab === 'results' && (
            <div className="space-y-8">
              {output.tables.map((t) => (
                <ResultTable key={`${output.pageId}:${output.subOptionId}:${t.id}`} table={t} onNotify={onNotify} />
              ))}
              {output.charts.length > 0 && (
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                  {output.charts.map((c) => (
                    <ChartCard key={`${output.pageId}:${output.subOptionId}:${c.id}`} chart={c} onNotify={onNotify} />
                  ))}
                </div>
              )}
              {output.notes.length > 0 && (
                <div className="border-t border-slate-200 pt-4 text-xs text-slate-600 space-y-1">
                  {output.notes.map((n, i) => (
                    <p key={i}>• {n}</p>
                  ))}
                </div>
              )}
            </div>
          )}

          {activeTab === 'charts' && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              {output.charts.length > 0 ? (
                output.charts.map((c) => (
                  <ChartCard key={`${output.pageId}:${output.subOptionId}:${c.id}`} chart={c} onNotify={onNotify} />
                ))
              ) : (
                <p className="text-xs text-slate-500">No figures generated for this specification.</p>
              )}
            </div>
          )}

          {activeTab === 'equation' && (
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 text-xs">
              <div>
                <div className="font-semibold text-slate-700">Model / Test Equation</div>
                <pre className="mt-1.5 overflow-x-auto rounded bg-slate-50 p-3 font-mono text-xs text-blue-900">
                  {page.equation}
                </pre>
              </div>
              {page.hypotheses && (
                <div>
                  <div className="font-semibold text-slate-700">Hypotheses</div>
                  <p className="mt-1 font-mono text-slate-700">{page.hypotheses}</p>
                </div>
              )}
              <div>
                <div className="font-semibold text-slate-700">Key Reference</div>
                <p className="mt-1 text-slate-600">{page.citation}</p>
              </div>
              <div>
                <div className="font-semibold text-slate-700">Python Dependencies</div>
                <p className="mt-1 font-mono text-slate-600">{page.pythonPackages.join(' · ')}</p>
              </div>
            </div>
          )}

          {activeTab === 'python' && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
              <div className="mb-2 flex items-center justify-between">
                <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                  <Code2 className="h-4 w-4" />
                  Parameterized Python / Streamlit Snippet
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(output.pythonCode);
                      onNotify('Python code copied to clipboard.');
                    } catch {
                      onNotify('Select code manually to copy.');
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-100"
                >
                  <Copy className="h-3 w-3" />
                  Copy code
                </button>
              </div>
              <pre className="overflow-x-auto rounded border border-slate-200 bg-white p-3 font-mono text-xs leading-relaxed text-slate-800">
                {output.pythonCode}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
