import React, { useMemo, useState } from 'react';
import { Copy, Download, X } from 'lucide-react';
import { AnalysisOutput, Dataset, PinnedNotebookItem, TransformHistoryItem } from '../types';
import { buildStreamlitBundleFiles, downloadStreamlitZip } from '../utils/streamlitGenerator';

interface StreamlitExportModalProps {
  open: boolean;
  onClose: () => void;
  dataset: Dataset;
  activeOutput: AnalysisOutput | null;
  transformHistory: TransformHistoryItem[];
  pinnedItems: PinnedNotebookItem[];
  onNotify: (msg: string) => void;
}

export const StreamlitExportModal: React.FC<StreamlitExportModalProps> = ({
  open,
  onClose,
  dataset,
  activeOutput,
  transformHistory,
  pinnedItems,
  onNotify,
}) => {
  const [scope, setScope] = useState<'full' | 'active'>('full');
  const [includeDataset, setIncludeDataset] = useState(true);
  const [includeNotebook, setIncludeNotebook] = useState(true);
  const [selectedFile, setSelectedFile] = useState<string>('streamlit_app.py');

  const files = useMemo(
    () =>
      buildStreamlitBundleFiles({
        scope,
        dataset,
        activeOutput,
        includeDataset,
        includeNotebook,
        transformHistory,
        pinnedItems,
      }),
    [scope, dataset, activeOutput, includeDataset, includeNotebook, transformHistory, pinnedItems]
  );

  const fileList = Object.keys(files);
  const previewPath = fileList.includes(selectedFile) ? selectedFile : fileList[0];

  if (!open) return null;

  const handleDownload = async () => {
    await downloadStreamlitZip(
      files,
      scope === 'full' ? 'econometrica_studio_streamlit.zip' : `${activeOutput?.pageId ?? 'model'}_streamlit.zip`
    );
    onNotify('Downloaded Streamlit Python ZIP bundle.');
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
      <div className="flex max-h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-lg border border-slate-200 bg-white shadow-xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div>
            <h2 className="font-display text-lg font-bold text-slate-900">Export Streamlit Python App</h2>
            <p className="text-xs text-slate-500">
              Download a ready-to-deploy ZIP for local Streamlit or Streamlit Community Cloud (includes live ARFIMA, ARFIMAX, 99 transforms, and multi-format data loaders).
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close export dialog"
            className="rounded p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 bg-slate-50 px-5 py-3 text-xs">
          <div className="flex items-center gap-1 rounded-md bg-slate-200/70 p-0.5">
            <button
              type="button"
              onClick={() => setScope('full')}
              className={`rounded px-3 py-1 font-medium ${scope === 'full' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'}`}
            >
              Full 132-Page Platform
            </button>
            <button
              type="button"
              onClick={() => setScope('active')}
              disabled={!activeOutput}
              className={`rounded px-3 py-1 font-medium disabled:opacity-40 ${scope === 'active' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'}`}
            >
              Active Model Only
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <label className="inline-flex items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={includeDataset}
                onChange={(e) => setIncludeDataset(e.target.checked)}
                className="rounded border-slate-300"
              />
              Include active CSV ({dataset.rows.length} rows)
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={includeNotebook}
                onChange={(e) => setIncludeNotebook(e.target.checked)}
                className="rounded border-slate-300"
              />
              Include notebook ({pinnedItems.length})
            </label>
          </div>
        </div>

        <div className="grid flex-1 grid-cols-1 overflow-hidden md:grid-cols-12">
          <div className="overflow-y-auto border-b border-slate-200 bg-slate-50/70 p-2 md:col-span-3 md:border-b-0 md:border-r">
            {fileList.map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setSelectedFile(f)}
                className={`block w-full truncate rounded px-2.5 py-1.5 text-left font-mono text-[11px] transition-colors ${
                  previewPath === f ? 'bg-white font-semibold text-blue-900 ring-1 ring-slate-200' : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {f}
              </button>
            ))}
          </div>

          <div className="flex flex-1 flex-col overflow-hidden md:col-span-9">
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2 text-xs">
              <span className="font-mono font-medium text-slate-800">{previewPath}</span>
              <button
                type="button"
                onClick={async () => {
                  try {
                    await navigator.clipboard.writeText(files[previewPath] ?? '');
                    onNotify(`Copied ${previewPath}.`);
                  } catch {
                    onNotify('Select text manually to copy.');
                  }
                }}
                className="inline-flex items-center gap-1 text-blue-900 hover:underline"
              >
                <Copy className="h-3 w-3" />
                Copy file
              </button>
            </div>
            <pre className="flex-1 overflow-auto bg-white p-4 font-mono text-[11px] leading-relaxed text-slate-800">
              {files[previewPath]}
            </pre>
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-200 px-5 py-3.5">
          <span className="text-xs text-slate-500">
            {fileList.length} files packaged · Run with <span className="font-mono text-slate-800">streamlit run streamlit_app.py</span>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Close
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex items-center gap-1.5 rounded-md bg-blue-900 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-800"
            >
              <Download className="h-3.5 w-3.5" />
              Download ZIP Bundle
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
