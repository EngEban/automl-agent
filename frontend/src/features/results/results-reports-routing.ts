export const RESULTS_REPORTS_PATH = "/workspace/results";

export type ResultsReportsSection = "results" | "reports";
export type ResultsReportsSearchParams = Record<string, string | string[] | undefined>;

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function resultsReportsSection(value: string | string[] | undefined): ResultsReportsSection {
  const candidate = Array.isArray(value) ? value[0] : value;
  return candidate === "reports" ? "reports" : "results";
}

export function validResultsReportsId(value: string | null): string | null {
  return value && UUID_PATTERN.test(value) ? value : null;
}

export function resultsReportsHref(
  params: URLSearchParams | ResultsReportsSearchParams,
  section: ResultsReportsSection,
): string {
  const query = params instanceof URLSearchParams
    ? new URLSearchParams(params)
    : new URLSearchParams();

  if (!(params instanceof URLSearchParams)) {
    for (const [key, value] of Object.entries(params)) {
      for (const entry of Array.isArray(value) ? value : [value]) {
        if (entry !== undefined) query.append(key, entry);
      }
    }
  }

  query.set("view", section);
  return `${RESULTS_REPORTS_PATH}?${query.toString()}`;
}
