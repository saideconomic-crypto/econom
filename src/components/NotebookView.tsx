import React from 'react';
import { Download, FileText, Trash2 } from 'lucide-react';
import { PinnedNotebookItem } from '../types';
import { downloadTextFile, notebookToHtmlWord, notebookToMarkdown } from '../utils/exporters';
import { ResultTable } from './ResultTable';

interface NotebookViewProps {
  items: PinnedNotebookItem[];
  onRemoveItem: (id: string) => void;
  onUpdateNote: (id: string, note: string) => void;
  onClearAll: () => void;
  onNotify: (msg: string) => void;
}

export const NotebookView: React.FC<NotebookViewProps> = ({
  items,
  onRemoveItem,
  onUpdateNote,
  onClearAll,
  onNotify,
}) => {
  return (
    <div className="mx-auto max-w-6xl space-y-6 px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">Empirical Notebook</h1>
          <p className="mt-1 text-sm text-slate-600">
            Pinned tables and verdicts saved locally in your browser. Export as Markdown, Word-compatible HTML, or include inside your Streamlit ZIP.
          </p>
        </div>

        {items.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                downloadTextFile('empirical_report.md', notebookToMarkdown(items), 'text/markdown;charset=utf-8');
                onNotify('Exported Empirical Report (.md).');
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              Markdown
            </button>
            <button
              type="button"
              onClick={() => {
                downloadTextFile('empirical_report.doc.html', notebookToHtmlWord(items), 'text/html;charset=utf-8');
                onNotify('Exported Word/HTML Report (.html).');
              }}
              className="inline-flex items-center gap-1.5 rounded-md bg-blue-900 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-800"
            >
              <FileText className="h-3.5 w-3.5" />
              Word / HTML
            </button>
            <button
              type="button"
              onClick={onClearAll}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-3 py-2 text-xs text-slate-600 hover:text-red-700"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear all
            </button>
          </div>
        )}
      </div>

      {items.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-800">No pinned analyses yet</p>
          <p className="mt-1 text-xs text-slate-500">
            Run any model or test in the Workbench and click <span className="font-semibold">Pin to Notebook</span> to build your empirical report.
          </p>
        </div>
      ) : (
        <div className="space-y-8">
          {items.map((item, idx) => (
            <article key={item.id} className="space-y-4 rounded-lg border border-slate-200 bg-white p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="font-mono text-[11px] text-slate-500">
                    #{idx + 1} · {item.datasetName} · y={item.output.variablesUsed.y} · {item.savedAt.slice(0, 16).replace('T', ' ')}
                  </div>
                  <h2 className="mt-0.5 font-display text-lg font-bold text-slate-900">
                    {item.output.pageTitle} — {item.output.subOptionLabel}
                  </h2>
                  {item.output.verdict && (
                    <p className="mt-1 text-xs text-slate-700">
                      <span className="font-semibold">{item.output.verdict.label}:</span> {item.output.verdict.detail}
                    </p>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => onRemoveItem(item.id)}
                  className="text-xs text-slate-400 hover:text-red-700"
                >
                  Remove
                </button>
              </div>

              <input
                type="text"
                value={item.userNote ?? ''}
                onChange={(e) => onUpdateNote(item.id, e.target.value)}
                placeholder="Add interpretation or paper section note…"
                className="w-full rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-800 focus:bg-white focus:outline-none"
              />

              {item.output.tables.slice(0, 2).map((t) => (
                <ResultTable key={t.id} table={t} onNotify={onNotify} />
              ))}
            </article>
          ))}
        </div>
      )}
    </div>
  );
};
