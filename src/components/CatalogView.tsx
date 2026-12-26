import React, { useMemo, useState } from 'react';
import { ArrowRight, Search } from 'lucide-react';
import { CATALOG_PAGES, CATALOG_STATS, FAMILY_META } from '../data/catalog';
import { FamilyId } from '../types';

interface CatalogViewProps {
  onOpenPage: (pageId: string) => void;
}

export const CatalogView: React.FC<CatalogViewProps> = ({ onOpenPage }) => {
  const [family, setFamily] = useState<'all' | FamilyId>('all');
  const [mode, setMode] = useState<'all' | 'live' | 'python_ready'>('all');
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return CATALOG_PAGES.filter((p) => {
      if (family !== 'all' && p.family !== family) return false;
      if (mode !== 'all' && p.mode !== mode) return false;
      if (!q) return true;
      return (
        p.title.toLowerCase().includes(q) ||
        p.summary.toLowerCase().includes(q) ||
        p.equation.toLowerCase().includes(q) ||
        p.citation.toLowerCase().includes(q) ||
        p.subOptions.some((o) => o.label.toLowerCase().includes(q))
      );
    });
  }, [family, mode, query]);

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-6 py-8">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="font-display text-2xl font-bold text-slate-900">Complete Econometric Catalog</h1>
        <p className="mt-1 text-sm text-slate-600">
          Browse every model, test, diagnostic procedure, and sub-option mapped across the full platform.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-slate-500 tabular-nums">
          <span>{CATALOG_STATS.totalPages} pages</span>
          <span>·</span>
          <span>{CATALOG_STATS.explorePages} exploration</span>
          <span>·</span>
          <span>{CATALOG_STATS.modelTestPages} model &amp; test</span>
          <span>·</span>
          <span>{CATALOG_STATS.totalOptions} sub-options</span>
          <span>·</span>
          <span>{CATALOG_STATS.uniqueMethods} unique methods</span>
          <span>·</span>
          <span>{CATALOG_STATS.livePages} live in-browser</span>
          <span>·</span>
          <span>{CATALOG_STATS.pythonReadyPages} Python code-ready</span>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative min-w-[260px] flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search ARFIMA, ARFIMAX, NARDL, TVP-VAR, Wavelet, PCMCI, LiNGAM…"
            className="w-full rounded-md border border-slate-300 bg-white py-2 pl-9 pr-3 text-xs focus:border-blue-800 focus:outline-none"
          />
        </div>

        <select
          value={family}
          onChange={(e) => setFamily(e.target.value as 'all' | FamilyId)}
          className="rounded-md border border-slate-300 bg-white px-3 py-2 text-xs focus:border-blue-800 focus:outline-none"
        >
          <option value="all">All 12 families</option>
          {FAMILY_META.map((f) => (
            <option key={f.id} value={f.id}>
              {f.label}
            </option>
          ))}
        </select>

        <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
          {([
            ['all', 'All'],
            ['live', 'Live Engine'],
            ['python_ready', 'Python Ready'],
          ] as const).map(([val, lbl]) => (
            <button
              key={val}
              type="button"
              onClick={() => setMode(val)}
              className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                mode === val ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      <p className="text-xs text-slate-500 tabular-nums">
        Showing {filtered.length} of {CATALOG_STATS.totalPages} analytical pages
      </p>

      {/* Clean single-elevation directory table */}
      <div className="overflow-x-auto">
        <table className="booktabs text-xs">
          <thead>
            <tr>
              <th className="py-2.5 px-2.5 text-left font-semibold text-slate-800">No.</th>
              <th className="py-2.5 px-2.5 text-left font-semibold text-slate-800">Analytical Page</th>
              <th className="py-2.5 px-2.5 text-left font-semibold text-slate-800">Family</th>
              <th className="py-2.5 px-2.5 text-left font-semibold text-slate-800">Sub-Options</th>
              <th className="py-2.5 px-2.5 text-center font-semibold text-slate-800">Engine</th>
              <th className="py-2.5 px-2.5 text-right font-semibold text-slate-800">Open</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((p) => (
              <tr key={p.id}>
                <td className="py-2.5 px-2.5 font-mono text-slate-400 tabular-nums">{p.code}</td>
                <td className="py-2.5 px-2.5">
                  <div className="font-semibold text-slate-900">{p.title}</div>
                  <div className="max-w-md truncate text-[11px] text-slate-500">{p.summary}</div>
                </td>
                <td className="py-2.5 px-2.5 text-slate-600 whitespace-nowrap">{p.familyLabel}</td>
                <td className="py-2.5 px-2.5 max-w-xs truncate text-[11px] text-slate-500">
                  {p.subOptions.map((o) => o.label).join(' · ')}
                </td>
                <td className="py-2.5 px-2.5 text-center font-mono text-[11px] whitespace-nowrap">
                  <span className={p.mode === 'live' ? 'text-emerald-700' : 'text-blue-800'}>
                    {p.mode === 'live' ? 'Live' : 'Live+Py'}
                  </span>
                </td>
                <td className="py-2.5 px-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => onOpenPage(p.id)}
                    className="inline-flex items-center gap-1 font-medium text-blue-900 hover:underline whitespace-nowrap"
                  >
                    Launch
                    <ArrowRight className="h-3 w-3" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
