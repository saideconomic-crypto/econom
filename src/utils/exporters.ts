import * as XLSX from 'xlsx';
import { PinnedNotebookItem, ResultTable } from '../types';
import { fmtNum, fmtP, stars } from '../math/core';

export function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function formatCellValue(val: string | number | null | undefined, col: ResultTable['columns'][number]): string {
  if (val === null || val === undefined || val === '') return '—';
  if (typeof val === 'string') return val;
  if (col.isPValue) {
    return `${fmtP(val)}${stars(val)}`;
  }
  return fmtNum(val, col.decimals ?? 4);
}

export function tableToCSV(table: ResultTable): string {
  const header = table.columns.map((c) => `"${c.label.replace(/"/g, '""')}"`).join(',');
  const rows = table.rows.map((r) =>
    table.columns
      .map((c) => {
        const txt = formatCellValue(r[c.key], c);
        return `"${String(txt).replace(/"/g, '""')}"`;
      })
      .join(',')
  );
  return [header, ...rows].join('\n');
}

export function tableToExcel(table: ResultTable, filename: string): void {
  const aoa: (string | number)[][] = [
    table.columns.map((c) => c.label),
    ...table.rows.map((r) =>
      table.columns.map((c) => {
        const v = r[c.key];
        if (v === null || v === undefined) return '';
        return typeof v === 'number' && !c.isPValue ? Number(v.toFixed(c.decimals ?? 4)) : formatCellValue(v, c);
      })
    ),
  ];
  const ws = XLSX.utils.aoa_to_sheet(aoa);
  const wb = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(wb, ws, 'Results');
  XLSX.writeFile(wb, `${filename}.xlsx`);
}

export function tableToLaTeX(table: ResultTable): string {
  const alignSpec = table.columns.map((c) => (c.align === 'right' ? 'r' : c.align === 'center' ? 'c' : 'l')).join('');
  const header = table.columns.map((c) => c.label.replace(/%/g, '\\%').replace(/_/g, '\\_')).join(' & ') + ' \\\\';
  const body = table.rows
    .map((r) =>
      table.columns
        .map((c) => {
          const raw = formatCellValue(r[c.key], c);
          return String(raw).replace(/%/g, '\\%').replace(/_/g, '\\_').replace(/&/g, '\\&');
        })
        .join(' & ') + ' \\\\'
    )
    .join('\n');
  const note = table.footnote ? `\n\\multicolumn{${table.columns.length}}{l}{\\footnotesize \\textit{Note:} ${table.footnote.replace(/_/g, '\\_')}} \\\\` : '';
  return `\\begin{table}[htbp]\n\\centering\n\\caption{${table.title.replace(/_/g, '\\_')}}\n\\begin{tabular}{${alignSpec}}\n\\toprule\n${header}\n\\midrule\n${body}\n\\bottomrule${note}\n\\end{tabular}\n\\end{table}`;
}

export function notebookToMarkdown(items: PinnedNotebookItem[]): string {
  const lines: string[] = [
    '# Econometrica Studio — Empirical Results Report',
    `Generated: ${new Date().toISOString().slice(0, 19).replace('T', ' ')}`,
    '',
  ];
  items.forEach((item, idx) => {
    const o = item.output;
    lines.push(`## ${idx + 1}. ${o.pageTitle} — ${o.subOptionLabel}`);
    lines.push(`Dataset: **${item.datasetName}** · Target: \`${o.variablesUsed.y}\` · Mode: ${o.mode === 'live' ? 'Live Estimation' : 'Python Specification'}`);
    if (o.verdict) lines.push(`> **Verdict:** ${o.verdict.label} — ${o.verdict.detail}`);
    if (item.userNote) lines.push(`\n*Researcher note:* ${item.userNote}`);
    lines.push('');
    o.tables.forEach((t) => {
      lines.push(`### ${t.title}`);
      lines.push('| ' + t.columns.map((c) => c.label).join(' | ') + ' |');
      lines.push('| ' + t.columns.map(() => '---').join(' | ') + ' |');
      t.rows.forEach((r) => {
        lines.push('| ' + t.columns.map((c) => formatCellValue(r[c.key], c)).join(' | ') + ' |');
      });
      if (t.footnote) lines.push(`\n*Note:* ${t.footnote}`);
      lines.push('');
    });
  });
  return lines.join('\n');
}

export function notebookToHtmlWord(items: PinnedNotebookItem[]): string {
  const body = items
    .map((item, idx) => {
      const o = item.output;
      const tablesHtml = o.tables
        .map(
          (t) => `
        <h3 style="margin-top:16px;font-size:14px;">${t.title}</h3>
        <table style="border-collapse:collapse;width:100%;font-size:12px;">
          <thead>
            <tr style="border-top:2px solid #0f172a;border-bottom:1px solid #0f172a;">
              ${t.columns.map((c) => `<th style="padding:6px;text-align:${c.align ?? 'left'};">${c.label}</th>`).join('')}
            </tr>
          </thead>
          <tbody>
            ${t.rows
              .map(
                (r) => `<tr style="border-bottom:1px solid #e2e8f0;">
              ${t.columns.map((c) => `<td style="padding:5px;text-align:${c.align ?? 'left'};">${formatCellValue(r[c.key], c)}</td>`).join('')}
            </tr>`
              )
              .join('')}
          </tbody>
        </table>
        ${t.footnote ? `<p style="font-size:11px;color:#475569;margin-top:4px;"><em>Note:</em> ${t.footnote}</p>` : ''}
      `
        )
        .join('');
      return `<section style="margin-bottom:28px;">
        <h2 style="font-size:17px;border-bottom:1px solid #cbd5e1;padding-bottom:4px;">${idx + 1}. ${o.pageTitle} (${o.subOptionLabel})</h2>
        <p style="font-size:12px;color:#475569;">Dataset: <strong>${item.datasetName}</strong> · Variable: ${o.variablesUsed.y}</p>
        ${o.verdict ? `<p style="font-size:12px;"><strong>${o.verdict.label}:</strong> ${o.verdict.detail}</p>` : ''}
        ${item.userNote ? `<p style="font-size:12px;"><em>Note:</em> ${item.userNote}</p>` : ''}
        ${tablesHtml}
      </section>`;
    })
    .join('');

  return `<!doctype html><html><head><meta charset="utf-8"><title>Econometrica Studio Report</title></head><body style="font-family:Georgia,serif;max-width:900px;margin:32px auto;color:#0f172a;"><h1>Econometrica Studio — Empirical Report</h1>${body}</body></html>`;
}

export function exportChartContainerSVG(containerEl: HTMLElement | null, filename: string): boolean {
  if (!containerEl) return false;
  const svg = containerEl.querySelector('svg');
  if (!svg) return false;
  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  const data = new XMLSerializer().serializeToString(clone);
  downloadTextFile(`${filename}.svg`, data, 'image/svg+xml;charset=utf-8');
  return true;
}

export function exportChartContainerPNG(containerEl: HTMLElement | null, filename: string): boolean {
  if (!containerEl) return false;
  const svg = containerEl.querySelector('svg');
  if (!svg) return false;
  const rect = svg.getBoundingClientRect();
  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  const xml = new XMLSerializer().serializeToString(clone);
  const img = new Image();
  const blob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  img.onload = () => {
    const scale = 2;
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(600, Math.round(rect.width * scale));
    canvas.height = Math.max(320, Math.round(rect.height * scale));
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const a = document.createElement('a');
      a.download = `${filename}.png`;
      a.href = canvas.toDataURL('image/png');
      a.click();
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
  return true;
}
