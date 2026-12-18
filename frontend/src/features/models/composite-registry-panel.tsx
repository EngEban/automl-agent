"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { listRunHistory } from "@/features/runs/runs-history-api";
import { compositeHistoryNavigation } from "@/features/runs/runs-history-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { RunHistoryPage } from "@/types/api";

const PAGE_SIZE = 10;

export function CompositeRegistryPanel({ token, sessionId, runId, onUnauthorized }: {
  token: string; sessionId?: string; runId?: string; onUnauthorized: () => void;
}) {
  const [page, setPage] = useState(1);
  const [generation, setGeneration] = useState(0);
  const key = `${sessionId ?? ""}:${runId ?? ""}:${page}:${generation}`;
  const [result, setResult] = useState<{ key: string; data?: RunHistoryPage; error?: string } | null>(null);
  const current = result?.key === key ? result : null;
  useEffect(() => {
    const controller = new AbortController();
    listRunHistory(token, {
      page, pageSize: PAGE_SIZE, status: "", dateFrom: "", dateTo: "", search: "",
      sortBy: "created_at", sortOrder: "desc", taskType: "targetless_composition",
      hasTargetlessModel: true, sessionId, runId,
    }, controller.signal).then((data) => {
      if (!controller.signal.aborted) setResult({ key, data });
    }).catch((error: unknown) => {
      if (controller.signal.aborted || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401 || error.status === 403)) onUnauthorized();
      else setResult({ key, error: error instanceof ApiError ? error.message : "Composite models could not be loaded." });
    });
    return () => controller.abort();
  }, [token, sessionId, runId, page, key, onUnauthorized]);
  return <Card className="model-registry-targetless-artifacts">
    <div className="model-registry-experiment-heading"><div>
      <span className="section-overline">COMPOSITE MODELS</span><h2>Reduction and Clustering</h2>
      <p>Models linked to their recorded composite runs.</p>
    </div></div>
    {!current && <p role="status">Loading composite models…</p>}
    {current?.error && <><Alert tone="error" title="Composite models unavailable">{current.error}</Alert>
      <Button type="button" variant="outline" onClick={() => setGeneration((value) => value + 1)}>Try again</Button></>}
    {current?.data?.items.length === 0 && <p>No composite models in this selection.</p>}
    {current?.data && <ul className="results-artifact-list">{current.data.items.map((run) => {
      const summary = run.composition_summary;
      if (!summary || summary.run_id !== run.id || summary.session_id !== run.session_id) return null;
      const links = compositeHistoryNavigation(run);
      return <li key={run.id}><div>
        <strong>{summary.stages.map((stage) => stage.estimator_id).join(" + ")}</strong>
        <small>{run.dataset_name} · Run <code>{run.id}</code> · {run.status}</small>
        <Badge tone={summary.prediction_available && !run.session_archived ? "green" : "amber"}>
          {run.session_archived ? "Dataset archived" : summary.prediction_available ? "Prediction available" : "Prediction unavailable"}
        </Badge>
        <details><summary>Model metadata</summary>
          {summary.stages.map((stage) => <p key={stage.stage}>{stage.stage} · {stage.status}
            <br />Model <code>{stage.artifacts.model_artifact_id ?? "Unavailable"}</code>
            <br />Result <code>{stage.artifacts.result_artifact_id ?? "Unavailable"}</code>
            {!stage.artifacts_available && <><br />Stage artifacts unavailable</>}</p>)}
          <p>Input schema · {Object.entries(summary.input_schema).map(([name, type]) => `${name}: ${type}`).join(", ") || "Unavailable"}{summary.input_schema_truncated ? " · Preview" : ""}</p>
          <p>Components · {summary.component_names.join(", ") || "Unavailable"} ({summary.component_count ?? "?"} total)</p>
          <p>Reduction operations · {summary.dr_operations.join(", ") || "None"}</p>
          <p>Clustering operations · {summary.clustering_operations.join(", ") || "None"}</p>
          <p>Dependencies · {summary.dependency_compatibility}</p>
        </details>
      </div><div className="runs-history-row-actions">
        <Link className="button button-outline" href={links.resultsHref}>Results</Link>
        {summary.status === "completed" && <Link className="button button-outline" href={links.visualizationHref}>Visualization Lab</Link>}
        {summary.prediction_available && !run.session_archived && <Link className="button button-outline" href={links.playgroundHref}>Playground</Link>}
      </div></li>;
    })}</ul>}
    {current?.data && current.data.total_pages > 1 && <nav className="model-registry-pagination" aria-label="Composite model pages">
      <span>Page {page} of {current.data.total_pages}</span><div>
        <Button type="button" variant="outline" disabled={page <= 1} leadingIcon={<ChevronLeft size={14} />} onClick={() => setPage((value) => value - 1)}>Previous</Button>
        <Button type="button" variant="outline" disabled={page >= current.data.total_pages} onClick={() => setPage((value) => value + 1)}>Next <ChevronRight size={14} /></Button>
      </div>
    </nav>}
  </Card>;
}
