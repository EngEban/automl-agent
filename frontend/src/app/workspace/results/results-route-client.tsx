"use client";

import { useEffect } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { ResultsReportsPage } from "@/features/results/results-reports-page";
import { resultsReportsHref } from "@/features/results/results-reports-routing";
import { UUID_PATTERN } from "@/lib/shared";

function validatedQueryValue(value: string | null): { id: string | null; invalid: boolean } {
  if (!value) return { id: null, invalid: false };
  return UUID_PATTERN.test(value)
    ? { id: value, invalid: false }
    : { id: null, invalid: true };
}

export function ResultsRouteClient() {
  const params = useSearchParams();
  const router = useRouter();
  const hasLegacyView = params.get("view") !== null;
  useEffect(() => {
    if (hasLegacyView) {
      router.replace(resultsReportsHref(new URLSearchParams(params.toString())));
    }
  }, [hasLegacyView, params, router]);
  if (hasLegacyView) return null;
  const session = validatedQueryValue(params.get("session_id"));
  const run = validatedQueryValue(params.get("run_id"));
  const invalidSelection = session.invalid || run.invalid;
  return (
    <ResultsReportsPage
      initialSessionId={invalidSelection ? null : session.id}
      initialRunId={invalidSelection ? null : run.id}
      resultsSelectionError={invalidSelection ? "The session or run link contains an invalid identifier. Select a session to continue." : ""}
      reportsSelectionError={invalidSelection ? "The session or run link contains an invalid identifier. Showing reports across your sessions instead." : ""}
    />
  );
}
