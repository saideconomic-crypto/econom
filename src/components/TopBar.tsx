import React from 'react';
import { Lock, Menu } from 'lucide-react';
import { TopView } from '../types';
import { ThemePopover } from './ThemePopover';

interface TopBarProps {
  activeView: TopView;
  onSelectView: (v: TopView) => void;
  onOpenExport: () => void;
  onOpenSecurity: () => void;
  onToggleMobileNav: () => void;
  pinnedCount: number;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeView,
  onSelectView,
  onOpenExport,
  onOpenSecurity,
  onToggleMobileNav,
  pinnedCount,
}) => {
  const navItems: { id: TopView; label: string }[] = [
    { id: 'workbench', label: 'Workbench' },
    { id: 'catalog', label: 'Catalog' },
    { id: 'transforms', label: 'Transforms' },
    { id: 'simulation', label: 'Simulation' },
    { id: 'notebook', label: pinnedCount > 0 ? `Notebook (${pinnedCount})` : 'Notebook' },
  ];

  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-8 border-b border-slate-200 bg-white px-4 lg:px-6">
      <div className="flex items-center gap-3 shrink-0">
        <button
          type="button"
          onClick={onToggleMobileNav}
          aria-label="Toggle navigation"
          className="inline-flex h-9 w-9 items-center justify-center rounded-md text-slate-600 hover:bg-slate-100 hover:text-slate-900 lg:hidden"
        >
          <Menu className="h-5 w-5" />
        </button>
        <button
          type="button"
          onClick={() => onSelectView('workbench')}
          className="whitespace-nowrap shrink-0 font-display text-base font-bold tracking-tight text-slate-900"
        >
          Econometrica Studio
        </button>
      </div>

      <nav className="hidden items-center gap-7 md:flex">
        {navItems.map((item) => {
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectView(item.id)}
              className={`whitespace-nowrap shrink-0 border-b-2 py-4 text-sm font-medium transition-colors ${
                active
                  ? 'border-blue-900 text-slate-900'
                  : 'border-transparent text-slate-600 hover:border-slate-300 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      <div className="flex items-center gap-2 shrink-0">
        <ThemePopover />
        <button
          type="button"
          onClick={onOpenSecurity}
          aria-label="Password and lock settings"
          className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-900"
        >
          <Lock className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Password</span>
        </button>
        <button
          type="button"
          onClick={onOpenExport}
          className="whitespace-nowrap shrink-0 rounded-md bg-blue-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800"
        >
          Export Streamlit
        </button>
      </div>
    </header>
  );
};
