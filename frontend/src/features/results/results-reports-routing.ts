export const RESULTS_REPORTS_PATH = "/workspace/results";
import { UUID_PATTERN } from "../../lib/shared.ts";

export type ResultsReportsSearchParams = Record<string, string | string[] | undefined>;


export function validResultsReportsId(value: string | null): string | null {
  return value && UUID_PATTERN.test(value) ? value : null;
}

export function resultsReportsHref(
  params: URLSearchParams | ResultsReportsSearchParams,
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

  query.delete("view");
  const serialized = query.toString();
  return `${RESULTS_REPORTS_PATH}${serialized ? `?${serialized}` : ""}`;
}
