import React from 'react';
import { ArrowRight, Database, BookOpen } from 'lucide-react';
import { CATALOG_PAGES, CATALOG_STATS } from '../data/catalog';
import { TRANSFORMS_99 } from '../data/transforms';
import { Dataset } from '../types';

interface HomeViewProps {
  dataset: Dataset;
  onNavigateRoute: (route: string) => void;
  onOpenCatalog: () => void;
  onOpenTransforms: () => void;
}

export const HomeView: React.FC<HomeViewProps> = ({
  dataset,
  onNavigateRoute,
  onOpenCatalog,
  onOpenTransforms,
}) => {
  const explorePages = CATALOG_PAGES.filter((p) => p.family === 'explore');
  const arimaPages = CATALOG_PAGES.filter((p) => p.family === 'arima');
  const unitRootPages = CATALOG_PAGES.filter((p) => p.family === 'unit_root');

  const steps = [
    {
      n: '1. Load',
      desc: 'Excel (.xlsx, .xls) or CSV in browser; Stata, SPSS, R, and Parquet loaders included in Streamlit export.',
      action: () => onNavigateRoute('data'),
    },
    {
      n: '2. Choose',
      desc: 'Any model or test across 12 families — ARIMA, ARFIMA, ARFIMAX, ARDL, VAR, GARCH, unit roots, and diagnostics.',
      action: onOpenCatalog,
    },
    {
      n: '3. Run',
      desc: 'Tables, formal tests, equations, and interactive figures appear together on one clean academic page.',
      action: () => onNavigateRoute('arfimax'),
    },
    {
      n: '4. Export',
      desc: 'Excel, CSV, Word/HTML, LaTeX booktabs, print-size SVG/PNG figures, and a ready-to-deploy Streamlit ZIP.',
      action: () => onNavigateRoute('arfima'),
    },
  ];

  return (
    <div className="mx-auto max-w-6xl space-y-10 px-6 py-8">
      {/* Clean light academic hero */}
      <section className="border-b border-slate-200 pb-8">
        <h1 className="max-w-3xl font-display text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">
          Time series econometrics from first identification to final validation
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-600 sm:text-[15px]">
          Upload your dataset, apply 99 mathematical transformations, estimate live models including{' '}
          <span className="font-medium text-slate-900">ARFIMA</span> and{' '}
          <span className="font-medium text-slate-900">ARFIMAX</span>, inspect diagnostics, and export a complete
          multi-page Streamlit Python app without writing code.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-slate-500 tabular-nums">
          <span>{CATALOG_STATS.totalPages} interactive pages</span>
          <span aria-hidden="true">·</span>
          <span>{CATALOG_STATS.modelTestPages} model &amp; test pages</span>
          <span aria-hidden="true">·</span>
          <span>{CATALOG_STATS.totalOptions} sub-options</span>
          <span aria-hidden="true">·</span>
          <span>{CATALOG_STATS.uniqueMethods} unique methods</span>
          <span aria-hidden="true">·</span>
          <span>{CATALOG_STATS.explorePages} exploration pages</span>
          <span aria-hidden="true">·</span>
          <span>{TRANSFORMS_99.length} transforms</span>
        </div>

        <div className="mt-6 flex flex-wrap items-center gap-4">
          <button
            type="button"
            onClick={() => onNavigateRoute('data')}
            className="inline-flex items-center gap-2 rounded-md bg-blue-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 whitespace-nowrap"
          >
            <Database className="h-3.5 w-3.5" />
            Start with your data
          </button>
          <button
            type="button"
            onClick={() => onNavigateRoute('arfimax')}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 whitespace-nowrap"
          >
            Open ARFIMAX
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onOpenCatalog}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 underline-offset-4 hover:text-blue-900 hover:underline whitespace-nowrap"
          >
            <BookOpen className="h-3.5 w-3.5" />
            Methods and references
          </button>
        </div>

        <p className="mt-4 text-xs text-slate-500">
          Active dataset: <span className="font-medium text-slate-800">{dataset.name}</span>
          <span className="mx-1.5" aria-hidden="true">·</span>
          <span className="tabular-nums">{dataset.rows.length} observations</span>
          <span className="mx-1.5" aria-hidden="true">·</span>
          <span>{dataset.frequency}</span>
          <span className="mx-1.5" aria-hidden="true">·</span>
          <span className="tabular-nums">{dataset.numericColumns.length} numeric series</span>
        </p>
      </section>

      {/* 4-Step Workflow Strip */}
      <section>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {steps.map((s) => (
            <button
              key={s.n}
              type="button"
              onClick={s.action}
              className="group rounded-lg border border-slate-200 bg-white p-4 text-left transition-colors hover:border-slate-300 hover:bg-slate-50"
            >
              <div className="font-display text-sm font-semibold text-blue-900 group-hover:text-blue-800">
                {s.n}
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{s.desc}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Look at the series — 8 pages */}
      <section>
        <div className="mb-4 flex items-baseline justify-between">
          <h2 className="font-display text-lg font-bold text-slate-900">Look at the series</h2>
          <button
            type="button"
            onClick={onOpenTransforms}
            className="text-xs font-medium text-blue-900 hover:underline whitespace-nowrap"
          >
            Open 99-formula studio
          </button>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {explorePages.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => (p.id === 'exp_transforms' ? onOpenTransforms() : onNavigateRoute(p.id))}
              className="group rounded-lg border border-slate-200 bg-white p-4 text-left transition-colors hover:border-blue-900/40 hover:bg-slate-50"
            >
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="font-display text-sm font-semibold text-slate-900 group-hover:text-blue-900">
                  {p.title}
                </h3>
                <span className="font-mono text-[10px] text-slate-400">Live</span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{p.summary}</p>
            </button>
          ))}
        </div>
      </section>

      {/* ARIMA / ARFIMA / ARFIMAX & Unit roots quick access */}
      <section className="grid grid-cols-1 gap-8 border-t border-slate-200 pt-8 lg:grid-cols-2">
        <div>
          <h2 className="font-display text-lg font-bold text-slate-900">ARIMA, ARFIMA &amp; ARFIMAX family</h2>
          <p className="mt-1 text-xs text-slate-500">
            Short- and long-memory estimation, Box-Tiao interventions, volatility hybrids, and forecasting shootout.
          </p>
          <div className="mt-4 divide-y divide-slate-100 border-y border-slate-200">
            {arimaPages.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onNavigateRoute(p.id)}
                className="flex w-full items-center justify-between gap-3 py-2.5 text-left transition-colors hover:bg-slate-50 px-2"
              >
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-900">{p.title}</div>
                  <div className="truncate text-[11px] text-slate-500">{p.summary}</div>
                </div>
                <span className="shrink-0 font-mono text-[10px] text-slate-500">Live</span>
              </button>
            ))}
          </div>
        </div>

        <div>
          <h2 className="font-display text-lg font-bold text-slate-900">Unit roots (11 branches)</h2>
          <p className="mt-1 text-xs text-slate-500">
            Classical tests, structural breaks, Fourier &amp; wavelets, nonlinear adjustment, quantiles, and I(2) checks.
          </p>
          <div className="mt-4 divide-y divide-slate-100 border-y border-slate-200">
            {unitRootPages.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onNavigateRoute(p.id)}
                className="flex w-full items-center justify-between gap-3 py-2.5 text-left transition-colors hover:bg-slate-50 px-2"
              >
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-900">{p.title}</div>
                  <div className="truncate text-[11px] text-slate-500">{p.summary}</div>
                </div>
                <span className="shrink-0 font-mono text-[10px] text-slate-500">
                  {p.mode === 'live' ? 'Live' : 'Live+Py'}
                </span>
              </button>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
