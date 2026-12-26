import Papa from 'papaparse';
import * as XLSX from 'xlsx';
import { Dataset, DataRow, Frequency } from '../types';

function inferFrequency(dates: string[]): Frequency {
  if (dates.length < 3) return 'Index';
  const sample = dates[0];
  if (/^\d{4}$/.test(sample.trim())) return 'Annual';
  if (/^\d{4}[-/]?Q[1-4]$/i.test(sample.trim())) return 'Quarterly';
  if (/^\d{4}[-/]\d{2}$/.test(sample.trim())) return 'Monthly';
  const parsed = dates
    .slice(0, 12)
    .map((d) => Date.parse(d))
    .filter((t) => !Number.isNaN(t));
  if (parsed.length >= 3) {
    const diffs = [];
    for (let i = 1; i < parsed.length; i++) {
      diffs.push((parsed[i] - parsed[i - 1]) / 86400000);
    }
    diffs.sort((a, b) => a - b);
    const med = diffs[Math.floor(diffs.length / 2)];
    if (med >= 300) return 'Annual';
    if (med >= 75) return 'Quarterly';
    if (med >= 24) return 'Monthly';
    if (med >= 6) return 'Weekly';
    if (med >= 0.8) return 'Daily';
  }
  return 'Index';
}

function buildDatasetFromRaw(
  rawRows: Record<string, unknown>[],
  fileName: string
): Dataset {
  if (!rawRows.length) {
    throw new Error('The uploaded file contains no rows.');
  }

  const rawCols = Object.keys(rawRows[0]).filter((c) => c && c.trim().length > 0);
  if (rawCols.length < 2) {
    throw new Error('Expected at least 2 columns (a date/time column and one numeric series).');
  }

  // Detect numeric columns (>60% parseable finite numbers)
  const numericColumns: string[] = [];
  const rows: DataRow[] = rawRows
    .filter((r) => Object.values(r).some((v) => v !== null && v !== undefined && String(v).trim() !== ''))
    .map((r) => {
      const out: DataRow = {};
      for (const col of rawCols) {
        const val = r[col];
        if (val === null || val === undefined || String(val).trim() === '') {
          out[col] = null;
        } else if (typeof val === 'number' && Number.isFinite(val)) {
          out[col] = val;
        } else {
          const str = String(val).trim();
          const cleaned = str.replace(/,/g, '');
          const num = Number(cleaned);
          if (cleaned !== '' && Number.isFinite(num) && !/^\d{4}-\d{2}/.test(str)) {
            out[col] = num;
          } else {
            out[col] = str;
          }
        }
      }
      return out;
    });

  for (const col of rawCols) {
    let numCount = 0;
    let nonNull = 0;
    for (const r of rows) {
      if (r[col] !== null) {
        nonNull++;
        if (typeof r[col] === 'number') numCount++;
      }
    }
    if (nonNull > 0 && numCount / nonNull >= 0.65) {
      // Ensure numeric columns strictly hold number | null
      for (const r of rows) {
        if (typeof r[col] !== 'number') r[col] = null;
      }
      numericColumns.push(col);
    }
  }

  if (numericColumns.length === 0) {
    throw new Error('No numeric columns detected. Please ensure time series columns contain numbers.');
  }

  // Pick date column: first column named date/time/year/period, else first non-numeric column, else add Index
  const dateRegex = /(date|time|period|year|month|quarter|obs|t)/i;
  let dateColumn =
    rawCols.find((c) => dateRegex.test(c) && !numericColumns.includes(c)) ??
    rawCols.find((c) => !numericColumns.includes(c)) ??
    rawCols.find((c) => dateRegex.test(c)) ??
    '';

  let finalCols = [...rawCols];
  let finalNumeric = [...numericColumns];

  if (!dateColumn) {
    dateColumn = 'Index';
    finalCols = ['Index', ...rawCols];
    rows.forEach((r, idx) => {
      r.Index = String(idx + 1);
    });
  } else {
    finalNumeric = numericColumns.filter((c) => c !== dateColumn);
    if (finalNumeric.length === 0) {
      finalNumeric = [...numericColumns];
    }
    rows.forEach((r) => {
      r[dateColumn] = r[dateColumn] === null ? '' : String(r[dateColumn]);
    });
  }

  const dates = rows.map((r) => String(r[dateColumn] ?? ''));
  const frequency = inferFrequency(dates);
  const cleanName = fileName.replace(/\.(csv|xlsx|xls)$/i, '');

  return {
    id: `upload_${Date.now()}`,
    name: cleanName,
    description: `Uploaded dataset (${rows.length} observations, ${finalNumeric.length} numeric series, detected frequency: ${frequency}).`,
    sourceLabel: `Uploaded File (${fileName})`,
    frequency,
    dateColumn,
    columns: finalCols,
    numericColumns: finalNumeric,
    rows,
    isUploaded: true,
  };
}

export async function parseUploadedFile(file: File): Promise<Dataset> {
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.csv') || lower.endsWith('.txt')) {
    const text = await file.text();
    const parsed = Papa.parse<Record<string, unknown>>(text, {
      header: true,
      skipEmptyLines: true,
      dynamicTyping: true,
    });
    if (parsed.errors.length && parsed.data.length === 0) {
      throw new Error(`CSV parse error: ${parsed.errors[0].message}`);
    }
    return buildDatasetFromRaw(parsed.data, file.name);
  }

  if (lower.endsWith('.xlsx') || lower.endsWith('.xls')) {
    const buffer = await file.arrayBuffer();
    const workbook = XLSX.read(buffer, { type: 'array', cellDates: false });
    const firstSheetName = workbook.SheetNames[0];
    if (!firstSheetName) {
      throw new Error('The Excel workbook has no worksheets.');
    }
    const sheet = workbook.Sheets[firstSheetName];
    const jsonRows = XLSX.utils.sheet_to_json<Record<string, unknown>>(sheet, {
      defval: null,
      raw: true,
    });
    return buildDatasetFromRaw(jsonRows, file.name);
  }

  throw new Error('Unsupported file format in browser preview. Upload CSV (.csv) or Excel (.xlsx, .xls). Stata/SPSS/R/Parquet loaders are included in the Streamlit Python export.');
}

export function datasetToCsvString(dataset: Dataset): string {
  return Papa.unparse({
    fields: dataset.columns,
    data: dataset.rows.map((r) => dataset.columns.map((c) => r[c] ?? '')),
  });
}

export function getNumericSeries(dataset: Dataset, col: string): (number | null)[] {
  return dataset.rows.map((r) => {
    const v = r[col];
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  });
}
