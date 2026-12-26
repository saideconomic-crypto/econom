import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Database, Home, Search, X } from 'lucide-react';
import { CATALOG_PAGES, FAMILY_META } from '../data/catalog';
import { FamilyId } from '../types';

export type WorkbenchRoute = 'home' | 'data' | string;

interface SidebarProps {
  activeRoute: WorkbenchRoute;
  onSelectRoute: (route: WorkbenchRoute) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeRoute,
  onSelectRoute,
  mobileOpen,
  onCloseMobile,
  collapsed,
  onToggleCollapse,
}) => {
  const [search, setSearch] = useState('');
  const [expanded, setExpanded] = useState<Record<FamilyId, boolean>>({
    explore: true,
    arima: true,
    unit_root: true,
    cointegration: false,
    ardl: false,
    var: false,
    volatility: false,
    quantile_wavelet: false,
    causality: false,
    regime_lp_ml: false,
    diagnostics: false,
    reference: false,
  });

  const filteredByFamily = useMemo(() => {
    const q = search.trim().toLowerCase();
    const map: Record<string, typeof CATALOG_PAGES> = {};
    for (const fam of FAMILY_META) {
      map[fam.id] = CATALOG_PAGES.filter((p) => {
        if (p.family !== fam.id) return false;
        if (!q) return true;
        return (
          p.title.toLowerCase().includes(q) ||
          p.summary.toLowerCase().includes(q) ||
          p.subOptions.some((o) => o.label.toLowerCase().includes(q))
        );
      });
    }
    return map;
  }, [search]);

  const handleSelect = (route: WorkbenchRoute) => {
    onSelectRoute(route);
    onCloseMobile();
  };

  const navBody = (
    <div className="flex h-full flex-col bg-slate-50">
      <div className="flex items-center justify-between border-b border-slate-200 px-3 py-2.5">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter 132 pages…"
            className="w-full rounded-md border border-slate-200 bg-white py-1.5 pl-8 pr-7 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-800 focus:outline-none"
          />
          {search && (
            <button
              type="button"
              onClick={() => setSearch('')}
              aria-label="Clear filter"
              className="absolute right-2 top-1.5 text-slate-400 hover:text-slate-700"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close menu"
          className="ml-2 rounded p-1 text-slate-500 hover:bg-slate-200 lg:hidden"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto px-2 py-2 text-xs">
        <button
          type="button"
          onClick={() => handleSelect('home')}
          className={`flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left font-medium transition-colors ${
            activeRoute === 'home' ? 'bg-white text-blue-900 shadow-xs ring-1 ring-slate-200' : 'text-slate-700 hover:bg-slate-100'
          }`}
        >
          <Home className="h-3.5 w-3.5 shrink-0" />
          <span>Home</span>
        </button>
        <button
          type="button"
          onClick={() => handleSelect('data')}
          className={`mt-0.5 flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left font-medium transition-colors ${
            activeRoute === 'data' ? 'bg-white text-blue-900 shadow-xs ring-1 ring-slate-200' : 'text-slate-700 hover:bg-slate-100'
          }`}
        >
          <Database className="h-3.5 w-3.5 shrink-0" />
          <span>Data &amp; Upload</span>
        </button>

        <div className="my-2 border-t border-slate-200" />

        {FAMILY_META.map((fam) => {
          const items = filteredByFamily[fam.id] ?? [];
          if (search.trim() && items.length === 0) return null;
          const isOpen = search.trim().length > 0 || expanded[fam.id];

          return (
            <div key={fam.id} className="mb-1">
              <button
                type="button"
                onClick={() => setExpanded((prev) => ({ ...prev, [fam.id]: !prev[fam.id] }))}
                className="flex w-full items-center justify-between rounded px-2 py-1.5 text-left text-[11px] font-semibold text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
              >
                <span className="truncate">{fam.label}</span>
                <span className="flex items-center gap-1 shrink-0 font-mono text-[10px] text-slate-400">
                  <span>{items.length}</span>
                  {isOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
                </span>
              </button>

              {isOpen && (
                <div className="mt-0.5 space-y-0.5 pl-1">
                  {items.map((page) => {
                    const active = activeRoute === page.id;
                    return (
                      <button
                        key={page.id}
                        type="button"
                        onClick={() => handleSelect(page.id)}
                        className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-left transition-colors ${
                          active
                            ? 'bg-white font-semibold text-blue-900 ring-1 ring-slate-200'
                            : 'text-slate-700 hover:bg-slate-100 hover:text-slate-900'
                        }`}
                      >
                        <span className="truncate">{page.shortTitle}</span>
                        <span className="shrink-0 font-mono text-[10px] text-slate-400">
                          {page.mode === 'live' ? 'Live' : 'Py'}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="hidden border-t border-slate-200 px-3 py-2 lg:block">
        <button
          type="button"
          onClick={onToggleCollapse}
          className="text-[11px] font-medium text-slate-500 hover:text-slate-900"
        >
          Collapse sidebar
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop rail */}
      {!collapsed ? (
        <aside className="hidden w-[264px] shrink-0 border-r border-slate-200 lg:block h-[calc(100vh-56px)] sticky top-14">
          {navBody}
        </aside>
      ) : (
        <div className="hidden border-r border-slate-200 bg-slate-50 p-1.5 lg:block">
          <button
            type="button"
            onClick={onToggleCollapse}
            title="Expand sidebar"
            className="rounded p-1.5 text-slate-600 hover:bg-slate-200"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/30" onClick={onCloseMobile} />
          <aside className="relative z-50 h-full w-72 max-w-[85vw] border-r border-slate-200 bg-slate-50 shadow-lg">
            {navBody}
          </aside>
        </div>
      )}
    </>
  );
};
