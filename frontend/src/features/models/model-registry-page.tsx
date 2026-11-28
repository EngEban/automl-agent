"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight, RefreshCw, Search } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { listModelRegistry } from "@/features/models/model-registry-api";
import {
  groupModelVersionsByExperiment,
  isCurrentModelRegistryRequest,
  modelArtifactLabel,
  modelRegistryContentState,
  modelRegistryFailureMessage,
  modelMetricSummary,
  modelVersionDetailHref,
  reconcileModelRegistryPage,
  type ModelRegistryLoadState,
  type ModelRegistryQuery,
} from "@/features/models/model-registry-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryItem, ModelRegistryPage } from "@/types/api";

const PAGE_SIZE = 20;

interface RegistryResult {
  key: string;
  state: ModelRegistryLoadState;
  data?: ModelRegistryPage;
  error?: string;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date unavailable"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function ModelVersionRow({ model }: { model: ModelRegistryItem }) {
  return (
    <tr>
      <th scope="row">
        <Link href={modelVersionDetailHref(model.id)} className="model-registry-name">
          {model.model_name ?? "Model name unavailable"}
        </Link>
        <span className="model-registry-subline">Version {model.version}</span>
      </th>
      <td>{model.task_type ?? "Task type unavailable"}</td>
      <td>{model.target_column ?? "Target unavailable"}</td>
      <td>{modelMetricSummary(model.metrics)}</td>
      <td><Badge tone="neutral">{model.lifecycle_status}</Badge></td>
      <td><time dateTime={model.created_at}>{formatDate(model.created_at)}</time></td>
      <td>
        <Badge tone={model.artifact_available ? "green" : "amber"}>{modelArtifactLabel(model.artifact_available)}</Badge>
      </td>
      <td><Link className="button button-ghost" href={modelVersionDetailHref(model.id)}>View version</Link></td>
    </tr>
  );
}

function RegistrySkeleton() {
  return (
    <div className="model-registry-skeleton" role="status" aria-label="Loading model registry">
      {Array.from({ length: 5 }, (_, index) => <Skeleton key={index} />)}
    </div>
  );
}

export function ModelRegistryPage({ initialRunId }: { initialRunId?: string }) {
  const { accessToken, user, logout } = useAuth();
  const [filters, setFilters] = useState<ModelRegistryQuery>({
    page: 1,
    pageSize: PAGE_SIZE,
    search: "",
    taskType: "",
    ...(initialRunId ? { runId: initialRunId } : {}),
    sortBy: "created_at",
    sortOrder: "desc",
  });
  const [searchDraft, setSearchDraft] = useState("");
  const [reloadGeneration, setReloadGeneration] = useState(0);
  const [result, setResult] = useState<RegistryResult | null>(null);
  const requestGeneration = useRef(0);
  const query = useMemo(() => filters, [filters]);
  const requestKey = `${user?.id ?? ""}:${reloadGeneration}:${JSON.stringify(query)}`;
  const currentResult = result?.key === requestKey ? result : null;
  const data = currentResult?.state === "ready" ? currentResult.data ?? null : null;
  const loadState: ModelRegistryLoadState = currentResult?.state ?? "loading";
  const contentState = modelRegistryContentState(loadState, Boolean(data?.items.length));

  useEffect(() => {
    if (!accessToken) return;
    const requestId = ++requestGeneration.current;
    let active = true;
    const controller = new AbortController();
    listModelRegistry(accessToken, query, controller.signal)
      .then((response) => {
        if (!isCurrentModelRegistryRequest(active, requestId, requestGeneration.current)) return;
        const validPage = reconcileModelRegistryPage(query.page, response.total_pages);
        if (validPage !== query.page) {
          setFilters((current) => ({ ...current, page: validPage }));
          return;
        }
        setResult({ key: requestKey, state: "ready", data: response });
      })
      .catch((error: unknown) => {
        if (!isCurrentModelRegistryRequest(active, requestId, requestGeneration.current)) return;
        if (isApiCancelled(error)) {
          setResult({ key: requestKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
          void logout();
          return;
        }
        setResult({ key: requestKey, state: "error", error: modelRegistryFailureMessage(error) });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [accessToken, logout, query, requestKey]);

  const groups = useMemo(() => groupModelVersionsByExperiment(data?.items ?? []), [data?.items]);
  const pageCount = Math.max(1, data?.total_pages ?? 1);

  function updateFilter<Key extends keyof ModelRegistryQuery>(key: Key, value: ModelRegistryQuery[Key]) {
    setFilters((current) => ({ ...current, [key]: value, page: 1 }));
  }

  function applySearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    updateFilter("search", searchDraft.trim());
  }

  return (
    <AppShell
      title="Model Registry"
      eyebrow="MODEL LIBRARY"
      description="Browse saved model versions by their recorded training experiment. Each version keeps its own configuration, metrics, and artifact status."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Models" }]}
      activeItem="Models"
      homeHref="/workspace"
      statusLabel="Private workspace"
      actions={<Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} disabled={loadState === "loading"} onClick={() => setReloadGeneration((value) => value + 1)}>Refresh models</Button>}
    >
      <div className="model-registry-page">
        {filters.runId && (
          <Alert tone="info" title="Filtered to one analysis run">
            Only model versions related to run <code>{filters.runId}</code> are shown.
            <Button type="button" variant="ghost" onClick={() => updateFilter("runId", undefined)}>Clear run filter</Button>
          </Alert>
        )}
        <Card className="model-registry-toolbar">
          <form className="model-registry-search" onSubmit={applySearch}>
            <TextInput
              label="Search models"
              type="search"
              maxLength={100}
              value={searchDraft}
              onChange={(event) => setSearchDraft(event.currentTarget.value)}
              placeholder="Model, experiment, or dataset"
            />
            <Button type="submit" leadingIcon={<Search size={14} aria-hidden="true" />}>Search</Button>
          </form>
          <div className="model-registry-filters">
            <SelectField
              label="Task type"
              value={filters.taskType}
              options={[
                { label: "All task types", value: "" },
                { label: "Classification", value: "classification" },
                { label: "Regression", value: "regression" },
              ]}
              onChange={(event) => updateFilter("taskType", event.currentTarget.value as ModelRegistryQuery["taskType"])}
            />
            <SelectField
              label="Sort models"
              value={`${filters.sortBy}:${filters.sortOrder}`}
              options={[
                { label: "Newest created", value: "created_at:desc" },
                { label: "Oldest created", value: "created_at:asc" },
                { label: "Model name A to Z", value: "model_name:asc" },
                { label: "Model name Z to A", value: "model_name:desc" },
                { label: "Version newest first", value: "version:desc" },
                { label: "Version oldest first", value: "version:asc" },
              ]}
              onChange={(event) => {
                const [sortBy, sortOrder] = event.currentTarget.value.split(":");
                if (["created_at", "model_name", "version"].includes(sortBy) && ["asc", "desc"].includes(sortOrder)) {
                  setFilters((current) => ({ ...current, page: 1, sortBy: sortBy as ModelRegistryQuery["sortBy"], sortOrder: sortOrder as ModelRegistryQuery["sortOrder"] }));
                }
              }}
            />
          </div>
        </Card>

        {currentResult?.state === "error" && (
          <div className="model-registry-error-row">
            <Alert tone="error" title="Model registry unavailable">{currentResult.error ?? "The model registry could not be loaded."}</Alert>
            <Button type="button" variant="outline" onClick={() => setReloadGeneration((value) => value + 1)}>Try again</Button>
          </div>
        )}
        {contentState === "cancelled" && (
          <div className="model-registry-error-row">
            <Alert tone="info" title="Model registry request cancelled">No changes were made. Refresh to load the registry.</Alert>
            <Button type="button" variant="outline" onClick={() => setReloadGeneration((value) => value + 1)}>Refresh models</Button>
          </div>
        )}

        {contentState === "loading" && <RegistrySkeleton />}
        {contentState === "empty" && (
          <Card><EmptyState
            title={filters.search || filters.taskType ? "No models match these filters" : "No registered models yet"}
            description={filters.search || filters.taskType
              ? "Try a different search or task type."
              : "Models appear here after a training run registers a version."}
            action={(filters.search || filters.taskType) ? <Button type="button" variant="outline" onClick={() => { setSearchDraft(""); setFilters((current) => ({ ...current, page: 1, search: "", taskType: "" })); }}>Clear filters</Button> : undefined}
          /></Card>
        )}
        {contentState === "ready" && data && (
          <>
            <p className="model-registry-count">
              Showing {(data.page - 1) * data.page_size + 1}–{Math.min(data.page * data.page_size, data.total)} of {data.total.toLocaleString()} model versions
            </p>
            {groups.map((group) => (
              <Card className="model-registry-experiment" key={group.experimentId}>
                <div className="model-registry-experiment-heading">
                  <div>
                    <span className="section-overline">TRAINING EXPERIMENT</span>
                    <h2>{group.experimentName ?? "Experiment name unavailable"}</h2>
                    <p>{group.models[0]?.dataset_name ?? "Dataset name unavailable"}</p>
                    <code>{group.experimentId}</code>
                  </div>
                  <span>{group.models.length} version{group.models.length === 1 ? "" : "s"} on this page</span>
                </div>
                <div className="model-registry-table-scroll">
                  <table className="model-registry-table">
                    <thead><tr><th scope="col">Model version</th><th scope="col">Task</th><th scope="col">Target</th><th scope="col">Evaluation</th><th scope="col">Status</th><th scope="col">Created</th><th scope="col">Artifact</th><th scope="col"><span className="sr-only">Details</span></th></tr></thead>
                    <tbody>{group.models.map((model) => <ModelVersionRow key={model.id} model={model} />)}</tbody>
                  </table>
                </div>
              </Card>
            ))}
            <nav className="model-registry-pagination" aria-label="Model registry pages">
              <span>Page {data.page} of {pageCount}</span>
              <div>
                <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={data.page <= 1 || loadState === "loading"} onClick={() => setFilters((current) => ({ ...current, page: Math.max(1, current.page - 1) }))}>Previous</Button>
                <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={data.page >= pageCount || loadState === "loading"} onClick={() => setFilters((current) => ({ ...current, page: Math.min(pageCount, current.page + 1) }))}>Next</Button>
              </div>
            </nav>
          </>
        )}
      </div>
    </AppShell>
  );
}
