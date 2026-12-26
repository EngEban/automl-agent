"use client";

import { useCallback, useState } from "react";
import dynamic from "next/dynamic";
import { useRouter, useSearchParams } from "next/navigation";
import { AppShell } from "@/components/layout/app-shell";
import { Skeleton } from "@/components/ui/feedback";

// CR4-15: code-split the two heavy panels. PUX-13: they live behind
// tabs instead of one stacked page, and Reports mounts only when its
// tab is opened, so opening Results does not fetch report data.
const ResultsPage = dynamic(
  () => import("@/features/results/results-page").then((m) => m.ResultsPage),
  { loading: () => <Skeleton /> },
);
const ReportsPage = dynamic(
  () => import("@/features/reports/reports-page").then((m) => m.ReportsPage),
  { loading: () => <Skeleton /> },
);
import { resultsReportsHref, validResultsReportsId } from "@/features/results/results-reports-routing";

interface ResultsReportsPageProps {
  initialSessionId: string | null;
  initialRunId: string | null;
  resultsSelectionError: string;
  reportsSelectionError: string;
}

type ResultsTab = "results" | "reports";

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
  const tab: ResultsTab = searchParams.get("tab") === "reports" ? "reports" : "results";
  const [reportsEverOpened, setReportsEverOpened] = useState(false);
  const reportsMounted = reportsEverOpened || tab === "reports";

  const updateContext = useCallback((nextSessionId: string | null, nextRunId: string | null) => {
    const params = new URLSearchParams(window.location.search);
    if (nextSessionId) params.set("session_id", nextSessionId);
    else params.delete("session_id");
    if (nextRunId) params.set("run_id", nextRunId);
    else params.delete("run_id");
    const href = resultsReportsHref(params);
    router.replace(`${href}${window.location.hash}`, { scroll: false });
  }, [router]);

  const selectTab = (next: ResultsTab) => {
    if (next === "reports") setReportsEverOpened(true);
    const params = new URLSearchParams(window.location.search);
    if (next === "reports") params.set("tab", "reports");
    else params.delete("tab");
    router.replace(resultsReportsHref(params), { scroll: false });
  };

  return (
    <AppShell
      title="Results & reports"
      eyebrow="ANALYSIS WORKSPACE"
      description="Review a run and its evaluation, then open reports and downloadable artifacts."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Results & reports" }]}
      activeItem="Results & reports"
      homeHref="/workspace"
    >
      <div className="results-reports-workspace">
        <div className="tab-list results-reports-tabs" role="tablist" aria-label="Results and reports">
          {(["results", "reports"] as const).map((value) => (
            <button
              key={value}
              type="button"
              role="tab"
              id={`results-tab-${value}`}
              aria-selected={tab === value}
              aria-controls={`results-panel-${value}`}
              className="tab"
              onClick={() => selectTab(value)}
            >
              {value === "results" ? "Results" : "Reports & exports"}
            </button>
          ))}
        </div>
        <section
          role="tabpanel"
          id="results-panel-results"
          aria-labelledby="results-tab-results"
          hidden={tab !== "results"}
        >
          <ResultsPage
            key={`${sessionId ?? ""}:${runId ?? ""}`}
            initialSessionId={sessionId}
            initialRunId={runId}
            selectionError={resultsSelectionError}
            onContextChange={updateContext}
            embedded
          />
        </section>
        <section
          role="tabpanel"
          id="results-panel-reports"
          aria-labelledby="results-tab-reports"
          hidden={tab !== "reports"}
        >
          {reportsMounted && (
            <ReportsPage
              key={`${sessionId ?? ""}:${runId ?? ""}`}
              initialSessionId={sessionId}
              contextRunId={runId}
              selectionError={reportsSelectionError}
              onContextChange={updateContext}
              embedded
            />
          )}
        </section>
      </div>
    </AppShell>
  );
}
