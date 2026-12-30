import { currentLocale, intlLocale } from "../i18n/locale.ts";
import { csvCell } from "../../lib/csv.ts";

export interface ParsedBatchCsv {
  columns: string[];
  rows: string[][];
  rowErrors: Record<number, string>;
}

export const MAX_BATCH_CSV_ROWS = 10_000;

export interface BatchCsvExportRow {
  prediction: string;
  classProbabilities: string;
  status: "success" | "failed" | "not run";
  error: string;
}

function createCsvParser(maxRows: number) {
  const records: string[][] = [];
  let row: string[] = [];
  let value = "";
  let quoted = false;
  let afterQuote = false;
  let pendingQuote = false;
  let skipLineFeed = false;
  let hasInput = false;
  let lastWasLineBreak = false;

  const finishField = () => {
    row.push(value);
    value = "";
    afterQuote = false;
  };
  const finishRow = () => {
    finishField();
    records.push(row);
    row = [];
    if (records.length > maxRows + 1) {
      throw new Error(`The CSV contains more than ${maxRows.toLocaleString(intlLocale(currentLocale()))} data rows.`);
    }
  };

  const write = (text: string) => {
    if (!text) return;
    let startIndex = 0;
    if (pendingQuote) {
      pendingQuote = false;
      if (text.startsWith('"')) {
        value += '"';
        startIndex = 1;
      } else {
        quoted = false;
        afterQuote = true;
      }
    }

    for (let index = startIndex; index < text.length; index += 1) {
      const character = text[index];
      if (!hasInput && character === "\uFEFF") continue;
      hasInput = true;
      lastWasLineBreak = false;

      if (skipLineFeed) {
        skipLineFeed = false;
        if (character === "\n") {
          lastWasLineBreak = true;
          continue;
        }
      }
      if (quoted) {
        if (character === '"') {
          if (index + 1 >= text.length) {
            pendingQuote = true;
          } else if (text[index + 1] === '"') {
            value += '"';
            index += 1;
          } else {
            quoted = false;
            afterQuote = true;
          }
        } else {
          value += character;
        }
        continue;
      }

      if (afterQuote && character !== "," && character !== "\n" && character !== "\r") {
        throw new Error("The CSV contains unexpected characters after a quoted field.");
      }
      if (character === '"') {
        if (value.length > 0 || afterQuote) throw new Error("The CSV contains a quote inside an unquoted field.");
        quoted = true;
      } else if (character === ",") {
        finishField();
      } else if (character === "\n" || character === "\r") {
        finishRow();
        lastWasLineBreak = true;
        if (character === "\r") skipLineFeed = true;
      } else {
        value += character;
      }
    }
  };

  const finish = (): ParsedBatchCsv => {
    if (pendingQuote) {
      pendingQuote = false;
      quoted = false;
      afterQuote = true;
    }
    if (quoted) throw new Error("The CSV ends inside a quoted field.");
    if (value.length > 0 || row.length > 0 || (hasInput && !lastWasLineBreak)) finishRow();
    if (records.length === 0) throw new Error("The CSV is empty.");

    const header = records[0];
    if (header.length === 0 || header.some((column) => !column.trim())) {
      throw new Error("CSV headers must be non-empty.");
    }
    if (new Set(header).size !== header.length) {
      throw new Error("CSV headers must be unique.");
    }

    const dataRows = records.slice(1);
    const maxWidth = Math.max(header.length, ...dataRows.map((record) => record.length));
    const columns = [...header];
    let syntheticColumn = 1;
    while (columns.length < maxWidth) {
      let name = `Unheaded column ${syntheticColumn}`;
      while (header.includes(name)) {
        syntheticColumn += 1;
        name = `Unheaded column ${syntheticColumn}`;
      }
      columns.push(name);
      syntheticColumn += 1;
    }

    const rowErrors: Record<number, string> = {};
    const rows = dataRows.map((record, rowIndex) => {
      if (record.length !== header.length) {
        rowErrors[rowIndex] = "This row has a different number of cells than the CSV header.";
      }
      return [...record, ...Array(Math.max(0, maxWidth - record.length)).fill("")];
    });
    return { columns, rows, rowErrors };
  };

  return { write, finish };
}

export function parseBatchCsv(source: string, maxRows = MAX_BATCH_CSV_ROWS): ParsedBatchCsv {
  const parser = createCsvParser(maxRows);
  parser.write(source);
  return parser.finish();
}

export async function parseBatchCsvFile(file: File): Promise<ParsedBatchCsv> {
  const parser = createCsvParser(MAX_BATCH_CSV_ROWS);
  const reader = file.stream().getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.write(decoder.decode(value, { stream: true }));
    }
    parser.write(decoder.decode());
    return parser.finish();
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    throw error;
  } finally {
    reader.releaseLock();
  }
}

export function buildBatchPredictionCsv(
  columns: string[],
  rows: string[][],
  results: BatchCsvExportRow[],
): string {
  const outputColumn = (base: string) => {
    let candidate = base;
    let suffix = 2;
    while (columns.includes(candidate)) {
      candidate = `${base} (${suffix})`;
      suffix += 1;
    }
    return candidate;
  };
  const rowNumberColumn = outputColumn("Row number");
  const predictionColumn = outputColumn("Prediction");
  const probabilitiesColumn = outputColumn("Class probabilities");
  const statusColumn = outputColumn("Prediction status");
  const errorColumn = outputColumn("Prediction error");

  const output = [
    [...columns, rowNumberColumn, predictionColumn, probabilitiesColumn, statusColumn, errorColumn],
  ];
  rows.forEach((row, index) => {
    const result = results[index];
    output.push([
      ...columns.map((_, columnIndex) => row[columnIndex] ?? ""),
      String(index + 1),
      result?.prediction ?? "",
      result?.classProbabilities ?? "",
      result?.status ?? "not run",
      result?.error ?? "No prediction result was returned.",
    ]);
  });
  return `${output.map((record) => record.map(csvCell).join(",")).join("\r\n")}\r\n`;
}
