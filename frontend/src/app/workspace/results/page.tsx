import type { Metadata } from "next";
import { ResultsReportsPage } from "@/features/results/results-reports-page";
import { UUID_PATTERN } from "../../../lib/shared.ts";
import { redirect } from "next/navigation";
import { resultsReportsHref } from "@/features/results/results-reports-routing";

type SearchParams = Record<string, string | string[] | undefined>;


function validatedQueryValue(value: string | string[] | undefined): { id: string | null; invalid: boolean } {
  const candidate = Array.isArray(value) ? value[0] : value;
  if (!candidate) return { id: null, invalid: false };
  return UUID_PATTERN.test(candidate)
    ? { id: candidate, invalid: false }
    : { id: null, invalid: true };
}

export const metadata: Metadata = { title: "Results & reports" };

export default async function WorkspaceResultsRoute({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  if (params.view !== undefined) redirect(resultsReportsHref(params));
  const session = validatedQueryValue(params.session_id);
  const run = validatedQueryValue(params.run_id);
  const invalidSelection = session.invalid || run.invalid;

  return (
    <>
      <ResultsReportsPage
        initialSessionId={invalidSelection ? null : session.id}
        initialRunId={invalidSelection ? null : run.id}
        resultsSelectionError={invalidSelection ? "The session or run link contains an invalid identifier. Select a session to continue." : ""}
        reportsSelectionError={invalidSelection ? "The session or run link contains an invalid identifier. Showing reports across your sessions instead." : ""}
      />
    </>
  );
}
