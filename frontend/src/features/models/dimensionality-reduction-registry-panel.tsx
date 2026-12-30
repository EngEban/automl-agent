"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { listRunHistory } from "@/features/runs/runs-history-api";
import { listSessionArtifacts } from "@/features/results/results-api";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { dimensionalityReductionRegistryEntry } from "./dimensionality-reduction-state";
import { dimensionalityReductionNavigation } from "@/features/runs/runs-history-state";
import type { RunHistoryPage, SessionArtifact } from "@/types/api";

const PAGE_SIZE = 10;

interface RegistryPage {
  page: RunHistoryPage;
  artifacts: Record<string, SessionArtifact[] | null>;
}

export function DimensionalityReductionRegistryPanel({ token, sessionId, runId, onUnauthorized }: {
  token: string;
  sessionId?: string;
  runId?: string;
  onUnauthorized: () => void;
}) {
  const [page, setPage] = useState(1);
  const [generation, setGeneration] = useState(0);
  const [result, setResult] = useState<{ key: string; data?: RegistryPage; error?: string } | null>(null);
  const key = `${sessionId ?? ""}:${runId ?? ""}:${page}:${generation}`;
  const current = result?.key === key ? result : null;

  useEffect(() => {
    if (!token) return;
    const controller = new AbortController();
    listRunHistory(token, {
      page, pageSize: PAGE_SIZE, status: "", dateFrom: "", dateTo: "", search: "",
      sortBy: "created_at", sortOrder: "desc", taskType: "dimensionality_reduction",
      hasTargetlessModel: true, sessionId, runId,
    }, controller.signal).then(async (history) => {
      const sessions = [...new Set(history.items.map((item) => item.session_id))];
      const entries = await Promise.all(sessions.map(async (id): Promise<[string, SessionArtifact[] | null]> => {
        try { return [id, await listSessionArtifacts(token, id, controller.signal)]; }
        catch (error) {
          if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
          return [id, null];
        }
      }));
      if (!controller.signal.aborted) setResult({ key, data: { page: history, artifacts: Object.fromEntries(entries) } });
    }).catch((error: unknown) => {
      if (controller.signal.aborted || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
      else setResult({ key, error: error instanceof ApiError ? error.message : "Reduction models could not be loaded." });
    });
    return () => controller.abort();
  }, [token, sessionId, runId, page, key, onUnauthorized]);

  const data = current?.data;
  return <Card className="model-registry-targetless-artifacts">
    <div className="model-registry-experiment-heading"><div>
      <span className="section-overline">TARGETLESS MODELS</span><h2>Dimensionality Reduction</h2>
      <p>Fitted transformation artifacts from recorded runs. These models do not produce supervised predictions.</p>
    </div></div>
    {!current && <p role="status">Loading reduction models…</p>}
    {current?.error && <><Alert tone="error" title="Reduction models unavailable">{current.error}</Alert><Button type="button" variant="outline" onClick={() => setGeneration((value) => value + 1)}>Try again</Button></>}
    {data && data.page.items.length === 0 && <p>No reduction models are registered in this selection.</p>}
    {data && <ul className="results-artifact-list">{data.page.items.map((run) => {
      const artifacts = data.artifacts[run.session_id];
      const entry = dimensionalityReductionRegistryEntry(run, artifacts ?? []);
      const summary = run.dimensionality_reduction_summary;
      const model = entry.model;
      const navigation = dimensionalityReductionNavigation(run.session_id, run.id, entry.compatible ? model?.id : null);
      const inverseHref = entry.inverse ? dimensionalityReductionNavigation(run.session_id, run.id, model?.id, true).playgroundHref : null;
      return <li key={run.id}><div>
        <strong>{summary?.estimator_name ?? run.estimator_id ?? "Reduction model"}</strong>
        <small>{run.dataset_name} · {run.estimator_id} · {new Date(run.created_at).toLocaleString(intlLocale(currentLocale()))}</small>
        <small>Run <code>{run.id}</code> · Model <code>{summary?.model_artifact_id ?? "Unavailable"}</code></small>
        <Badge tone={entry.compatible && !run.session_archived ? "green" : "amber"}>{!artifacts ? "Artifact listing unavailable" : !model ? "Artifact unavailable" : run.session_archived ? "Dataset archived" : model.dependency_compatibility === "incompatible" ? "Dependency mismatch" : entry.compatible ? "Compatible" : "Operation unavailable"}</Badge>
        {model && <details><summary>Model metadata</summary>
          <p>Owner · {model.owner_id ?? "Unavailable"} · Manifest V{model.manifest_schema_version ?? "?"}</p>
          <p>Input · {Object.keys(model.feature_schema ?? {}).join(", ")}</p>
          <p>Prepared features · {(model.prepared_feature_names ?? []).join(", ")} ({model.prepared_feature_count ?? "?"} total)</p>
          <p>Components · {(model.output_feature_names ?? []).join(", ")} ({model.output_feature_count ?? "?"} total)</p>
          <p>Operations · {(model.new_row_operations ?? []).join(", ") || "None"}{model.inverse_transform_available ? ", inverse transform" : ""}</p>
          {model.compatibility_message && <p>{model.compatibility_message}</p>}
        </details>}
      </div><div className="runs-history-row-actions">
        <Link className="button button-outline" href={navigation.resultsHref}>Results</Link>
        {summary?.result_artifact_id && <Link className="button button-outline" href={navigation.visualizationHref}>Visualization Lab</Link>}
        {entry.compatible && !run.session_archived && navigation.playgroundHref && <Link className="button button-outline" href={navigation.playgroundHref}>Transform</Link>}
        {inverseHref && !run.session_archived && <Link className="button button-outline" href={inverseHref}>Inverse transform</Link>}
        <Link className="button button-ghost" href={`/workspace/agent?session_id=${encodeURIComponent(run.session_id)}&run_id=${encodeURIComponent(run.id)}`}>Run details</Link>
      </div></li>;
    })}</ul>}
    {data && data.page.total_pages > 1 && <nav className="model-registry-pagination" aria-label="Reduction model pages">
      <span>Page {page} of {data.page.total_pages}</span><div>
        <Button type="button" variant="outline" disabled={page <= 1} leadingIcon={<ChevronLeft size={14} />} onClick={() => setPage((value) => value - 1)}>Previous</Button>
        <Button type="button" variant="outline" disabled={page >= data.page.total_pages} leadingIcon={<ChevronRight size={14} />} onClick={() => setPage((value) => value + 1)}>Next</Button>
      </div>
    </nav>}
  </Card>;
}
