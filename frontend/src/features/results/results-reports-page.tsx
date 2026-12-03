"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { AppShell } from "@/components/layout/app-shell";
import { Button } from "@/components/ui/button";
import { ReportsPage } from "@/features/reports/reports-page";
import { ResultsPage } from "@/features/results/results-page";
import {
  resultsReportsHref,
  resultsReportsSection,
  validResultsReportsId,
  type ResultsReportsSection,
} from "@/features/results/results-reports-routing";

interface ResultsReportsPageProps {
  initialSection: ResultsReportsSection;
  initialSessionId: string | null;
  initialRunId: string | null;
  resultsSelectionError: string;
  reportsSelectionError: string;
}

export function ResultsReportsPage({
  initialSection,
  initialSessionId,
  initialRunId,
  resultsSelectionError,
  reportsSelectionError,
}: ResultsReportsPageProps) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const section = resultsReportsSection(searchParams.has("view")
    ? searchParams.get("view") ?? undefined
    : initialSection);
  const sessionId = searchParams.has("session_id")
    ? validResultsReportsId(searchParams.get("session_id"))
    : initialSessionId;
  const runId = searchParams.has("run_id")
    ? validResultsReportsId(searchParams.get("run_id"))
    : initialRunId;
  const [visitedSections, setVisitedSections] = useState<Record<ResultsReportsSection, boolean>>({
    results: initialSection === "results",
    reports: initialSection === "reports",
  });

  useEffect(() => {
    const syncFromHistory = () => {
      const params = new URLSearchParams(window.location.search);
      const nextSection = params.get("view") === "reports" ? "reports" : "results";
      setVisitedSections((current) => ({ ...current, [nextSection]: true }));
    };
    window.addEventListener("popstate", syncFromHistory);
    return () => window.removeEventListener("popstate", syncFromHistory);
  }, []);

  const selectSection = useCallback((nextSection: ResultsReportsSection) => {
    setVisitedSections((current) => ({ ...current, [nextSection]: true }));
    const href = resultsReportsHref(new URLSearchParams(window.location.search), nextSection);
    router.push(`${href}${window.location.hash}`, { scroll: false });
  }, [router]);

  const updateContext = useCallback((nextSessionId: string | null, nextRunId: string | null) => {
    const params = new URLSearchParams(window.location.search);
    const activeSection = resultsReportsSection(params.get("view") ?? undefined);
    if (nextSessionId) params.set("session_id", nextSessionId);
    else params.delete("session_id");
    if (nextRunId) params.set("run_id", nextRunId);
    else params.delete("run_id");
    const href = resultsReportsHref(params, activeSection);
    router.replace(`${href}${window.location.hash}`, { scroll: false });
  }, [router]);

  return (
    <AppShell
      title="Results & Reports"
      eyebrow="ANALYSIS WORKSPACE"
      description="Review analysis results, evaluate models, generate reports, and download session artifacts."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Results & Reports" }]}
      activeItem="Results & Reports"
      homeHref="/workspace"
      statusLabel="Private workspace"
      actions={section === "results" ? (
        <Button type="button" variant="outline" onClick={() => selectSection("reports")}>
          Open Reports
        </Button>
      ) : undefined}
    >
      <div className="results-reports-workspace">
        <div className="results-reports-switcher" role="group" aria-label="Results and reports sections">
          <Button
            type="button"
            variant={section === "results" ? "primary" : "outline"}
            aria-pressed={section === "results"}
            onClick={() => selectSection("results")}
          >
            Results
          </Button>
          <Button
            type="button"
            variant={section === "reports" ? "primary" : "outline"}
            aria-pressed={section === "reports"}
            onClick={() => selectSection("reports")}
          >
            Reports
          </Button>
        </div>

        {visitedSections.results && (
          <section aria-label="Results" hidden={section !== "results"}>
            <ResultsPage
              key={`${sessionId ?? ""}:${runId ?? ""}`}
              initialSessionId={sessionId}
              initialRunId={runId}
              selectionError={resultsSelectionError}
              onContextChange={updateContext}
              embedded
            />
          </section>
        )}
        {visitedSections.reports && (
          <section aria-label="Reports" hidden={section !== "reports"}>
            <ReportsPage
              key={`${sessionId ?? ""}:${runId ?? ""}`}
              initialSessionId={sessionId}
              contextRunId={runId}
              selectionError={reportsSelectionError}
              embedded
            />
          </section>
        )}
      </div>
    </AppShell>
  );
}
