"use client";

import { useCallback } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { AppShell } from "@/components/layout/app-shell";
import { ReportsPage } from "@/features/reports/reports-page";
import { ResultsPage } from "@/features/results/results-page";
import { resultsReportsHref, validResultsReportsId } from "@/features/results/results-reports-routing";

interface ResultsReportsPageProps {
  initialSessionId: string | null;
  initialRunId: string | null;
  resultsSelectionError: string;
  reportsSelectionError: string;
}

export function ResultsReportsPage({
  initialSessionId,
  initialRunId,
  resultsSelectionError,
  reportsSelectionError,
}: ResultsReportsPageProps) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const sessionId = searchParams.has("session_id")
    ? validResultsReportsId(searchParams.get("session_id"))
    : initialSessionId;
  const runId = searchParams.has("run_id")
    ? validResultsReportsId(searchParams.get("run_id"))
    : initialRunId;

  const updateContext = useCallback((nextSessionId: string | null, nextRunId: string | null) => {
    const params = new URLSearchParams(window.location.search);
    if (nextSessionId) params.set("session_id", nextSessionId);
    else params.delete("session_id");
    if (nextRunId) params.set("run_id", nextRunId);
    else params.delete("run_id");
    const href = resultsReportsHref(params);
    router.replace(`${href}${window.location.hash}`, { scroll: false });
  }, [router]);

  return (
    <AppShell
      title="Results"
      eyebrow="ANALYSIS WORKSPACE"
      description="Review a run, its evaluation, visualizations, reports, and downloadable artifacts."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Results" }]}
      activeItem="Results"
      homeHref="/workspace"
      statusLabel="Private workspace"
    >
      <div className="results-reports-workspace">
        <ResultsPage
          key={`${sessionId ?? ""}:${runId ?? ""}`}
          initialSessionId={sessionId}
          initialRunId={runId}
          selectionError={resultsSelectionError}
          onContextChange={updateContext}
          embedded
        />
        <section aria-label="Reports and exports">
          <ReportsPage
            key={`${sessionId ?? ""}:${runId ?? ""}`}
            initialSessionId={sessionId}
            contextRunId={runId}
            selectionError={reportsSelectionError}
            onContextChange={updateContext}
            embedded
          />
        </section>
      </div>
    </AppShell>
  );
}
