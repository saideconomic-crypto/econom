import React, { useRef, useState } from 'react';
import { Upload, CheckCircle2, AlertCircle, Download } from 'lucide-react';
import { Dataset } from '../types';
import { datasetToCsvString, getNumericSeries, parseUploadedFile } from '../utils/fileParsers';
import { downloadTextFile } from '../utils/exporters';
import { fmtNum, mean, std } from '../math/core';

interface DataViewProps {
  datasets: Dataset[];
  activeDataset: Dataset;
  onSelectDataset: (id: string) => void;
  onAddDataset: (ds: Dataset) => void;
  onNotify: (msg: string) => void;
}

export const DataView: React.FC<DataViewProps> = ({
  datasets,
  activeDataset,
  onSelectDataset,
  onAddDataset,
  onNotify,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const ds = await parseUploadedFile(file);
      onAddDataset(ds);
      onNotify(`Loaded "${ds.name}" (${ds.rows.length} rows, ${ds.numericColumns.length} numeric series).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unable to parse file.');
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">Data &amp; Upload</h1>
          <p className="mt-1 text-sm text-slate-600">
            Upload Excel (.xlsx, .xls) or CSV files directly in the browser, or switch between built-in macro and long-memory datasets.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            downloadTextFile(`${activeDataset.id}.csv`, datasetToCsvString(activeDataset), 'text/csv;charset=utf-8');
            onNotify('Active dataset exported as CSV.');
          }}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
        >
          <Download className="h-3.5 w-3.5" />
          Download active CSV
        </button>
      </div>

      {/* Upload dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFile(e.dataTransfer.files?.[0]);
        }}
        className={`rounded-lg border border-dashed p-6 text-center transition-colors ${
          dragging ? 'border-blue-800 bg-blue-50/50' : 'border-slate-300 bg-slate-50'
        }`}
      >
        <Upload className="mx-auto h-6 w-6 text-slate-500" />
        <p className="mt-2 text-sm font-medium text-slate-800">Drop a CSV or Excel workbook (.xlsx, .xls) here</p>
        <p className="mt-1 text-xs text-slate-500">
          Automatic date detection, frequency inference, and numeric parsing. Stata (.dta), SPSS (.sav), R, and Parquet loaders are included in the Streamlit Python export.
        </p>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.txt,.xlsx,.xls"
          className="hidden"
          onChange={(e) => {
            handleFile(e.target.files?.[0]);
            e.target.value = '';
          }}
        />
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="mt-4 rounded-md bg-blue-900 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-800"
        >
          Choose file
        </button>
        {error && (
          <div className="mx-auto mt-3 flex max-w-xl items-center justify-center gap-2 text-xs text-red-700">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Built-in & uploaded dataset selector */}
      <section>
        <h2 className="mb-3 font-display text-base font-semibold text-slate-900">Available datasets</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {datasets.map((ds) => {
            const selected = ds.id === activeDataset.id;
            return (
              <button
                key={ds.id}
                type="button"
                onClick={() => {
                  onSelectDataset(ds.id);
                  onNotify(`Switched dataset to ${ds.name}.`);
                }}
                className={`rounded-lg border p-4 text-left transition-colors ${
                  selected ? 'border-blue-900 bg-blue-50/30' : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="font-display text-sm font-semibold text-slate-900">{ds.name}</div>
                  {selected && <CheckCircle2 className="h-4 w-4 shrink-0 text-blue-900" />}
                </div>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">{ds.description}</p>
                <div className="mt-2 font-mono text-[11px] text-slate-500 tabular-nums">
                  {ds.rows.length} obs · {ds.frequency} · {ds.numericColumns.length} series
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Column overview table */}
      <section>
        <h2 className="mb-3 font-display text-base font-semibold text-slate-900">
          Series profile — {activeDataset.name}
        </h2>
        <div className="overflow-x-auto">
          <table className="booktabs text-xs">
            <thead>
              <tr>
                <th className="py-2 px-2.5 text-left font-semibold text-slate-800">Column</th>
                <th className="py-2 px-2.5 text-center font-semibold text-slate-800">Valid</th>
                <th className="py-2 px-2.5 text-center font-semibold text-slate-800">Missing</th>
                <th className="py-2 px-2.5 text-right font-semibold text-slate-800">Mean</th>
                <th className="py-2 px-2.5 text-right font-semibold text-slate-800">Std. Dev.</th>
                <th className="py-2 px-2.5 text-right font-semibold text-slate-800">Min</th>
                <th className="py-2 px-2.5 text-right font-semibold text-slate-800">Max</th>
              </tr>
            </thead>
            <tbody>
              {activeDataset.numericColumns.map((col) => {
                const raw = getNumericSeries(activeDataset, col);
                const valid = raw.filter((v): v is number => v !== null);
                const miss = raw.length - valid.length;
                return (
                  <tr key={col}>
                    <td className="py-2 px-2.5 font-medium text-slate-900">{col}</td>
                    <td className="py-2 px-2.5 text-center font-mono tabular-nums text-slate-700">{valid.length}</td>
                    <td className="py-2 px-2.5 text-center font-mono tabular-nums text-slate-700">{miss}</td>
                    <td className="py-2 px-2.5 text-right font-mono tabular-nums text-slate-800">{fmtNum(mean(valid), 3)}</td>
                    <td className="py-2 px-2.5 text-right font-mono tabular-nums text-slate-800">{fmtNum(std(valid), 3)}</td>
                    <td className="py-2 px-2.5 text-right font-mono tabular-nums text-slate-800">{fmtNum(Math.min(...valid), 3)}</td>
                    <td className="py-2 px-2.5 text-right font-mono tabular-nums text-slate-800">{fmtNum(Math.max(...valid), 3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* First 12 rows preview */}
      <section>
        <h2 className="mb-3 font-display text-base font-semibold text-slate-900">Data preview (first 12 rows)</h2>
        <div className="overflow-x-auto">
          <table className="booktabs text-xs">
            <thead>
              <tr>
                {activeDataset.columns.map((c) => (
                  <th key={c} className="py-2 px-2.5 text-left font-semibold text-slate-800 whitespace-nowrap">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {activeDataset.rows.slice(0, 12).map((row, idx) => (
                <tr key={idx}>
                  {activeDataset.columns.map((c) => (
                    <td key={c} className="py-1.5 px-2.5 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {row[c] === null || row[c] === undefined ? 'NA' : String(row[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
