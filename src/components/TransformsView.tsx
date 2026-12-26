import React, { useMemo, useState } from 'react';
import { Copy, Plus, Search, Trash2 } from 'lucide-react';
import { TRANSFORM_CATEGORIES, TRANSFORMS_99 } from '../data/transforms';
import { Dataset, TransformCategory, TransformHistoryItem } from '../types';
import { getNumericSeries } from '../utils/fileParsers';
import { ChartCard } from './Charts';
import { fmtNum, mean, std } from '../math/core';

interface TransformsViewProps {
  dataset: Dataset;
  history: TransformHistoryItem[];
  onApplyTransform: (newColName: string, values: (number | null)[], entry: TransformHistoryItem) => void;
  onClearHistory: () => void;
  onNotify: (msg: string) => void;
}

export const TransformsView: React.FC<TransformsViewProps> = ({
  dataset,
  history,
  onApplyTransform,
  onClearHistory,
  onNotify,
}) => {
  const [cat, setCat] = useState<'All' | TransformCategory>('All');
  const [search, setSearch] = useState('');
  const [sourceCol, setSourceCol] = useState(dataset.numericColumns[0] ?? '');
  const [selectedId, setSelectedId] = useState(TRANSFORMS_99[0].id);
  const [paramValues, setParamValues] = useState<Record<string, number | string>>({});
  const [customName, setCustomName] = useState('');

  const effectiveSource = dataset.numericColumns.includes(sourceCol) ? sourceCol : dataset.numericColumns[0];

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return TRANSFORMS_99.filter((t) => {
      if (cat !== 'All' && t.category !== cat) return false;
      if (!q) return true;
      return (
        t.name.toLowerCase().includes(q) ||
        t.formula.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q)
      );
    });
  }, [cat, search]);

  const activeFormula = TRANSFORMS_99.find((t) => t.id === selectedId) ?? TRANSFORMS_99[0];
  const resolvedParams = useMemo(() => {
    const obj: Record<string, number | string> = {};
    for (const p of activeFormula.params) {
      obj[p.key] = paramValues[`${activeFormula.id}:${p.key}`] ?? p.default;
    }
    return obj;
  }, [activeFormula, paramValues]);

  const rawVals = useMemo(() => getNumericSeries(dataset, effectiveSource), [dataset, effectiveSource]);
  const transformedVals = useMemo(() => activeFormula.apply(rawVals, resolvedParams), [activeFormula, rawVals, resolvedParams]);

  const validRaw = rawVals.filter((v): v is number => v !== null);
  const validTr = transformedVals.filter((v): v is number => v !== null);

  const hasDomainWarn =
    (activeFormula.requiresPositive && validRaw.some((v) => v <= 0)) ||
    (activeFormula.requiresUnitInterval && validRaw.some((v) => v <= 0 || v >= 1));

  const defaultColName = `${effectiveSource}_${activeFormula.id}`;
  const pyCode = activeFormula.pythonTemplate(effectiveSource, resolvedParams);

  const previewChartData = useMemo(() => {
    return dataset.rows.map((r, i) => ({
      date: String(r[dataset.dateColumn] ?? i),
      raw: rawVals[i],
      tr: transformedVals[i],
    }));
  }, [dataset, rawVals, transformedVals]);

  const handleAdd = () => {
    const targetName = (customName.trim() || defaultColName).replace(/\s+/g, '_');
    const entry: TransformHistoryItem = {
      id: `${Date.now()}`,
      timestamp: new Date().toISOString().slice(11, 19),
      datasetId: dataset.id,
      sourceColumn: effectiveSource,
      newColumn: targetName,
      formulaId: activeFormula.id,
      formulaName: activeFormula.name,
      params: resolvedParams,
      pythonCode: pyCode,
    };
    onApplyTransform(targetName, transformedVals, entry);
    setCustomName('');
    onNotify(`Added column "${targetName}" (${validTr.length} valid values).`);
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">99-Formula Transform Studio</h1>
          <p className="mt-1 text-sm text-slate-600">
            Preview, compare, and append any of the 99 mathematical and statistical transformations directly onto your active dataset.
          </p>
        </div>
        <div className="font-mono text-xs text-slate-500 tabular-nums">
          {TRANSFORMS_99.length} formulas · 10 categories · {dataset.numericColumns.length} columns
        </div>
      </div>

      {/* Category tabs */}
      <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1">
        {(['All', ...TRANSFORM_CATEGORIES] as const).map((c) => (
          <button
            key={c}
            type="button"
            onClick={() => setCat(c)}
            className={`whitespace-nowrap rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
              cat === c ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {c}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Formula list */}
        <div className="space-y-3 lg:col-span-5">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search 99 formulas (e.g., Box-Cox, fractional, NARDL)…"
              className="w-full rounded-md border border-slate-300 bg-white py-2 pl-9 pr-3 text-xs focus:border-blue-800 focus:outline-none"
            />
          </div>

          <div className="max-h-[540px] divide-y divide-slate-100 overflow-y-auto rounded-lg border border-slate-200 bg-white">
            {filtered.map((t) => {
              const active = t.id === activeFormula.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setSelectedId(t.id)}
                  className={`block w-full px-3.5 py-2.5 text-left transition-colors ${
                    active ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <span className={`text-xs font-semibold ${active ? 'text-blue-900' : 'text-slate-900'}`}>
                      {String(t.index).padStart(2, '0')}. {t.name}
                    </span>
                    <span className="shrink-0 text-[10px] text-slate-400">{t.category.split(' ')[0]}</span>
                  </div>
                  <div className="mt-0.5 truncate font-mono text-[11px] text-slate-600">{t.formula}</div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Configurator & live preview */}
        <div className="space-y-5 lg:col-span-7">
          <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4">
            <div>
              <div className="text-xs text-slate-500">{activeFormula.category} · Formula #{activeFormula.index}</div>
              <h2 className="mt-0.5 font-display text-lg font-bold text-slate-900">{activeFormula.name}</h2>
              <p className="mt-1 font-mono text-xs text-blue-900">{activeFormula.formula}</p>
              <p className="mt-1.5 text-xs text-slate-600">{activeFormula.description}</p>
            </div>

            {hasDomainWarn && (
              <p className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                Domain warning: some values in <span className="font-mono">{effectiveSource}</span> fall outside the formula domain and will become NA.
              </p>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block text-xs">
                <span className="font-medium text-slate-700">Source column</span>
                <select
                  value={effectiveSource}
                  onChange={(e) => setSourceCol(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs focus:border-blue-800 focus:outline-none"
                >
                  {dataset.numericColumns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>

              {activeFormula.params.map((p) => (
                <label key={p.key} className="block text-xs">
                  <span className="font-medium text-slate-700">{p.label}</span>
                  <input
                    type="number"
                    min={p.min}
                    max={p.max}
                    step={p.step ?? 0.1}
                    value={String(resolvedParams[p.key])}
                    onChange={(e) =>
                      setParamValues((prev) => ({
                        ...prev,
                        [`${activeFormula.id}:${p.key}`]: e.target.value === '' ? p.default : Number(e.target.value),
                      }))
                    }
                    className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 font-mono text-xs tabular-nums focus:border-blue-800 focus:outline-none"
                  />
                </label>
              ))}

              <label className="block text-xs">
                <span className="font-medium text-slate-700">New column name</span>
                <input
                  type="text"
                  value={customName}
                  onChange={(e) => setCustomName(e.target.value)}
                  placeholder={defaultColName}
                  className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 font-mono text-xs focus:border-blue-800 focus:outline-none"
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3">
              <div className="font-mono text-[11px] text-slate-600 tabular-nums">
                Raw μ={fmtNum(mean(validRaw), 3)} (SD {fmtNum(std(validRaw), 3)}) · Transformed μ={fmtNum(mean(validTr), 3)} (SD {fmtNum(std(validTr), 3)}) · Valid {validTr.length}/{rawVals.length}
              </div>
              <button
                type="button"
                onClick={handleAdd}
                disabled={validTr.length === 0}
                className="inline-flex items-center gap-1.5 rounded-md bg-blue-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
              >
                <Plus className="h-3.5 w-3.5" />
                Append column to dataset
              </button>
            </div>
          </div>

          <ChartCard
            chart={{
              id: 'tr_preview',
              title: `Transformed Preview — ${activeFormula.name} (${effectiveSource})`,
              kind: 'line',
              xKey: 'date',
              series: [{ key: 'tr', label: activeFormula.name, color: '#1e3a8a' }],
              data: previewChartData,
            }}
            onNotify={onNotify}
          />

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-700">Python / Pandas equivalent</span>
              <button
                type="button"
                onClick={async () => {
                  try {
                    await navigator.clipboard.writeText(pyCode);
                    onNotify('Python expression copied.');
                  } catch {
                    onNotify('Copy failed — select code manually.');
                  }
                }}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-900 hover:underline"
              >
                <Copy className="h-3 w-3" />
                Copy
              </button>
            </div>
            <pre className="overflow-x-auto font-mono text-xs text-slate-800">{pyCode}</pre>
          </div>

          {history.length > 0 && (
            <div className="border-t border-slate-200 pt-4">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="font-display text-sm font-semibold text-slate-900">
                  Applied transform pipeline ({history.length})
                </h3>
                <button
                  type="button"
                  onClick={onClearHistory}
                  className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-red-700"
                >
                  <Trash2 className="h-3 w-3" />
                  Clear log
                </button>
              </div>
              <div className="divide-y divide-slate-100 border-y border-slate-200 text-xs">
                {history.map((h) => (
                  <div key={h.id} className="flex items-center justify-between py-2 gap-3">
                    <div>
                      <span className="font-mono font-semibold text-slate-900">{h.newColumn}</span>
                      <span className="mx-1.5 text-slate-400">←</span>
                      <span className="text-slate-600">
                        {h.formulaName} ({h.sourceColumn})
                      </span>
                    </div>
                    <span className="font-mono text-[10px] text-slate-400">{h.timestamp}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
