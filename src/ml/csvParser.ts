import {
  DATA1_EXTRA_3,
  DATA1_FEATURES_9,
  DATA2_EXTRA_3,
  DATA2_FEATURES_9,
  DatasetId,
  FeatureSpec,
} from '../types/fatigue';

export interface RawCsvDataset {
  datasetId: DatasetId;
  headers: string[];
  rows: Record<string, string>[];
}

function splitCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

export function parseCsvText(csvText: string, datasetId: DatasetId): RawCsvDataset {
  const lines = csvText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((line) => line.trim().length > 0);

  if (lines.length < 2) {
    throw new Error(`Dataset ${datasetId} contains no tabular rows.`);
  }

  const headers = splitCsvLine(lines[0]).map((h) => h.trim().toLowerCase());
  const rows: Record<string, string>[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cells = splitCsvLine(lines[i]);
    if (cells.length !== headers.length) {
      continue;
    }
    let hasEmpty = false;
    const rowObj: Record<string, string> = {};
    for (let j = 0; j < headers.length; j++) {
      const val = cells[j];
      if (val === '' || val.toLowerCase() === 'nan' || val.toLowerCase() === 'null') {
        hasEmpty = true;
        break;
      }
      rowObj[headers[j]] = val;
    }
    if (!hasEmpty) {
      rows.push(rowObj);
    }
  }

  return { datasetId, headers, rows };
}

export async function fetchCsvDataset(datasetId: DatasetId): Promise<RawCsvDataset> {
  const url =
    datasetId === 'data2'
      ? '/assets/aistudio/Data2_19a75953.csv'
      : '/assets/aistudio/Data1_a59f935b.csv';

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to load ${url} (${response.status})`);
  }
  const text = await response.text();
  return parseCsvText(text, datasetId);
}

export function getFeatureSpecs(datasetId: DatasetId): {
  features9: FeatureSpec[];
  features12: FeatureSpec[];
} {
  if (datasetId === 'data2') {
    return {
      features9: DATA2_FEATURES_9,
      features12: [...DATA2_FEATURES_9, ...DATA2_EXTRA_3],
    };
  }
  return {
    features9: DATA1_FEATURES_9,
    features12: [...DATA1_FEATURES_9, ...DATA1_EXTRA_3],
  };
}
