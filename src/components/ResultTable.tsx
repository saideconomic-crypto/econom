import React from 'react';
import { Copy, Download, FileSpreadsheet } from 'lucide-react';
import { ResultTable as ResultTableType } from '../types';
import { downloadTextFile, formatCellValue, tableToCSV, tableToExcel, tableToLaTeX } from '../utils/exporters';

interface ResultTableProps {
  table: ResultTableType;
  onNotify: (msg: string) => void;
}

export const ResultTable: React.FC<ResultTableProps> = ({ table, onNotify }) => {
  const handleCopyLatex = async () => {
    try {
      await navigator.clipboard.writeText(tableToLaTeX(table));
      onNotify('LaTeX booktabs table copied to clipboard.');
    } catch {
      downloadTextFile(`${table.id}.tex`, tableToLaTeX(table));
      onNotify('Downloaded LaTeX table file.');
    }
  };

  return (
    <div className="border-t border-slate-200 pt-4">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="font-display text-sm font-semibold text-slate-900">{table.title}</h4>
          {table.subtitle && <p className="text-xs text-slate-500">{table.subtitle}</p>}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handleCopyLatex}
            className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
          >
            <Copy className="h-3 w-3" />
            LaTeX
          </button>
          <button
            type="button"
            onClick={() => {
              downloadTextFile(`${table.id}.csv`, tableToCSV(table), 'text/csv;charset=utf-8');
              onNotify('Table exported as CSV.');
            }}
            className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
          >
            <Download className="h-3 w-3" />
            CSV
          </button>
          <button
            type="button"
            onClick={() => {
              tableToExcel(table, table.id);
              onNotify('Table exported as Excel (.xlsx).');
            }}
            className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
          >
            <FileSpreadsheet className="h-3 w-3" />
            Excel
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="booktabs text-xs">
          <thead>
            <tr>
              {table.columns.map((col) => (
                <th
                  key={col.key}
                  className={`py-2 px-2.5 font-semibold text-slate-800 whitespace-nowrap ${
                    col.align === 'right' ? 'text-right' : col.align === 'center' ? 'text-center' : 'text-left'
                  }`}
                >
                  {col.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, idx) => (
              <tr key={idx}>
                {table.columns.map((col) => (
                  <td
                    key={col.key}
                    className={`py-2 px-2.5 tabular-nums whitespace-nowrap ${
                      col.align === 'right'
                        ? 'text-right font-mono text-slate-800'
                        : col.align === 'center'
                        ? 'text-center font-mono text-slate-700'
                        : 'text-left text-slate-800'
                    }`}
                  >
                    {formatCellValue(row[col.key], col)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {table.footnote && (
        <p className="mt-2 text-[11px] text-slate-500">{table.footnote}</p>
      )}
    </div>
  );
};
