"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useRef, useState } from "react";
import { currentLocale, formatDate as formatDateForLocale } from "../i18n/locale.ts";
import type { FormEvent } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight, Database, RefreshCw, Search } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { ModalitySwitch } from "@/features/image/modality-switch";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { DatasetPicker } from "@/features/datasets/dataset-picker";
import {
  archiveModelVersion,
  listModelRegistry,
  promoteModelVersion,
  restoreModelVersion,
} from "@/features/models/model-registry-api";
import { RegistryComparisonPanel } from "@/features/models/registry-comparison-panel";
import { DimensionalityReductionRegistryPanel } from "@/features/models/dimensionality-reduction-registry-panel";
import { CompositeRegistryPanel } from "@/features/models/composite-registry-panel";
import { listSessionArtifacts } from "@/features/results/results-api";
import {
  removeRegistryComparisonSelection,
  toggleRegistryComparisonSelection,
} from "@/features/models/registry-comparison-state";
import {
  groupModelVersionsByExperiment,
  isCurrentModelRegistryRequest,
  modelArtifactLabel,
  modelLifecycleActions,
  modelLifecycleStatusLabel,
  modelLifecycleStatusTone,
  modelRegistryContentState,
  modelRegistryFailureMessage,
  modelMetricSummary,
  modelResultsHref,
  modelVersionDetailHref,
  reconcileModelRegistryPage,
  type ModelRegistryLoadState,
  type ModelRegistryQuery,
  type ModelLifecycleAction,
} from "@/features/models/model-registry-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryItem, ModelRegistryPage, SessionArtifact, SessionListItem } from "@/types/api";
import styles from "./model-registry-page.module.css";

const PAGE_SIZE = 20;

interface RegistryResult {
  key: string;
  state: ModelRegistryLoadState;
  data?: ModelRegistryPage;
  error?: string;
}

type TargetlessArtifactState =
  | { key: string; state: "ready"; items: SessionArtifact[] }
  | { key: string; state: "error"; error: string }
  | { key: string; state: "cancelled" }

interface ModelVersionRowProps {
  model: ModelRegistryItem;
  selected: boolean;
  onToggle: (model: ModelRegistryItem) => void;
  pendingModelId: string | null;
  onLifecycleAction: (model: ModelRegistryItem, action: ModelLifecycleAction) => void;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date unavailable"
    : formatDateForLocale(currentLocale(), date, { dateStyle: "medium", timeStyle: "short" });
}

function ModelVersionRow({
  model,
  selected,
  onToggle,
  pendingModelId,
  onLifecycleAction,
}: ModelVersionRowProps) {
  return (
    <tr>
      <td data-label="Compare">
        <input
          className="model-comparison-checkbox"
          type="checkbox"
          checked={selected}
          aria-label={`Select ${model.model_name ?? "model"} version ${model.version} for comparison`}
          onChange={() => onToggle(model)}
        />
      </td>
      <th scope="row">
        <Link href={modelVersionDetailHref(model.id)} className="model-registry-name">
          {model.model_name ?? "Model name unavailable"}
        </Link>
        <span className="model-registry-subline">Version {model.version} · {model.version_count} total</span>
      </th>
      <td data-label="Algorithm">
        <code className="model-registry-estimator" title={model.estimator_id ? "Estimator ID" : "Legacy model identity"}>
          {model.modality === "image"
            ? model.image_architecture ?? "Image architecture unavailable"
            : model.estimator_id ?? model.legacy_model_name ?? "Estimator identity unavailable"}
        </code>
      </td>
      <td data-label="Task">{model.task_type ?? "Task type unavailable"}</td>
      <td data-label="Target">{model.modality === "image"
        ? model.image_class_names.join(", ") || "Classes unavailable"
        : model.target_column ?? "Target unavailable"}</td>
      <td data-label="Source run"><Link href={modelResultsHref(model)}>{model.run_id}</Link></td>
      <td data-label="Evaluation">{modelMetricSummary(model.metrics)}</td>
      <td data-label="Status"><Badge tone={modelLifecycleStatusTone(model.lifecycle_status)}>{modelLifecycleStatusLabel(model.lifecycle_status)}</Badge></td>
      <td data-label="Created"><time dateTime={model.created_at}>{formatDate(model.created_at)}</time></td>
      <td data-label="Artifact">
        <div className="model-registry-artifact-status">
          <Badge tone={model.artifact_available ? "green" : "amber"}>{modelArtifactLabel(model.artifact_available)}</Badge>
          <Badge tone={model.dependency_compatibility === "verified" ? "green" : model.dependency_compatibility === "incompatible" ? "red" : "amber"}>
            {model.dependency_compatibility === "verified" ? "Dependencies verified" : model.dependency_compatibility === "incompatible" ? "Incompatible" : "Compatibility unverified"}
          </Badge>
          <Badge tone={model.modality === "image" ? "brand" : "neutral"}>
            {model.modality === "image" ? "Image" : "Tabular"}
          </Badge>
          <Badge tone={model.new_row_inference ? "green" : "neutral"}>
            {model.new_row_inference ? "New-row inference" : "New-row inference unavailable"}
          </Badge>
          {model.task_type === "classification" && model.probability_available !== null && (
            <Badge tone={model.probability_available ? "green" : "neutral"}>
              {model.probability_available ? "Probabilities available" : "No probability output"}
            </Badge>
          )}
        </div>
      </td>
      <td data-label="Details"><Link className="button button-ghost" href={modelVersionDetailHref(model.id)}>View version</Link></td>
      <td data-label="Actions" className="model-registry-lifecycle-actions">
        {modelLifecycleActions(model.lifecycle_status).map((action) => (
          <Button
            key={action}
            type="button"
            variant="ghost"
            disabled={pendingModelId !== null}
            onClick={() => onLifecycleAction(model, action)}
          >
            {pendingModelId === model.id
              ? "Updating..."
              : action[0].toUpperCase() + action.slice(1)}
          </Button>
        ))}
      </td>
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
    modality: "",
    activeOnly: false,
    ...(initialRunId ? { runId: initialRunId } : {}),
    sortBy: "created_at",
    sortOrder: "desc",
  });
  const [selectedDataset, setSelectedDataset] = useState<SessionListItem | null>(null);
  const [searchDraft, setSearchDraft] = useState("");
  const [reloadGeneration, setReloadGeneration] = useState(0);
  const [result, setResult] = useState<RegistryResult | null>(null);
  const [selectedModels, setSelectedModels] = useState<ModelRegistryItem[]>([]);
  const [pendingLifecycleId, setPendingLifecycleId] = useState<string | null>(null);
  const [lifecycleError, setLifecycleError] = useState("");
  const [lifecycleNotice, setLifecycleNotice] = useState("");
  const [pendingConfirm, setPendingConfirm] = useState<{ model: ModelRegistryItem; action: ModelLifecycleAction } | null>(null);
  const [targetlessArtifactState, setTargetlessArtifactState] = useState<TargetlessArtifactState | null>(null);
  const requestGeneration = useRef(0);
  const query = useMemo(() => filters, [filters]);
  const requestKey = `${user?.id ?? ""}:${reloadGeneration}:${JSON.stringify(query)}`;
  const currentResult = result?.key === requestKey ? result : null;
  const targetlessArtifactKey = `${accessToken ?? ""}:${filters.sessionId ?? ""}`;
  const currentTargetlessArtifactState = targetlessArtifactState?.key === targetlessArtifactKey
    ? targetlessArtifactState
    : null;
  const targetlessArtifacts = currentTargetlessArtifactState?.state === "ready"
    ? currentTargetlessArtifactState.items
    : [];
  const targetlessArtifactsError = currentTargetlessArtifactState?.state === "error"
    ? currentTargetlessArtifactState.error
    : "";
  const targetlessArtifactsLoading = Boolean(accessToken && filters.sessionId) && currentTargetlessArtifactState === null;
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
        if (error instanceof ApiError && (error.status === 401)) {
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

  useEffect(() => {
    if (!accessToken || !filters.sessionId) return;
    const controller = new AbortController();
    listSessionArtifacts(accessToken, filters.sessionId, controller.signal)
      .then((items) => {
        if (controller.signal.aborted) return;
        setTargetlessArtifactState({
          key: targetlessArtifactKey,
          state: "ready",
          items: items.filter((item) => item.operation_kind === "targetless" && item.artifact_kind != null && item.task_type !== "dimensionality_reduction" && !item.composition_stage),
        });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          setTargetlessArtifactState({ key: targetlessArtifactKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          setTargetlessArtifactState({ key: targetlessArtifactKey, state: "cancelled" });
          logout();
        } else setTargetlessArtifactState({
          key: targetlessArtifactKey,
          state: "error",
          error: error instanceof ApiError ? error.message : "Clustering artifacts could not be loaded.",
        });
      });
    return () => controller.abort();
  }, [accessToken, filters.sessionId, logout, targetlessArtifactKey]);

  const groups = useMemo(() => groupModelVersionsByExperiment(data?.items ?? []), [data?.items]);
  const pageCount = Math.max(1, data?.total_pages ?? 1);

  function updateFilter<Key extends keyof ModelRegistryQuery>(key: Key, value: ModelRegistryQuery[Key]) {
    setFilters((current) => ({ ...current, [key]: value, page: 1 }));
  }

  function applySearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    updateFilter("search", searchDraft.trim());
  }

  function clearDatasetFilter() {
    setSelectedDataset(null);
    updateFilter("sessionId", undefined);
  }

  function toggleModelSelection(model: ModelRegistryItem) {
    setSelectedModels((current) => toggleRegistryComparisonSelection(current, model));
  }

  async function executeLifecycleAction(
    model: ModelRegistryItem,
    action: ModelLifecycleAction,
  ) {
    const name = `${model.model_name ?? "Model"} version ${model.version}`;
    if (!accessToken) return;

    setPendingLifecycleId(model.id);
    setLifecycleError("");
    setLifecycleNotice("");
    try {
      if (action === "promote") await promoteModelVersion(accessToken, model.id);
      else if (action === "archive") await archiveModelVersion(accessToken, model.id);
      else await restoreModelVersion(accessToken, model.id);
      setLifecycleNotice(
        action === "promote"
          ? `${name} is now promoted.`
          : action === "archive"
            ? `${name} was archived and remains available in history.`
            : `${name} was restored as a candidate and was not promoted.`,
      );
      setReloadGeneration((value) => value + 1);
    } catch (error) {
      if (error instanceof ApiError && (error.status === 401)) {
        void logout();
        return;
      }
      setLifecycleError(
        error instanceof ApiError && error.status === 409
          ? "The model version state changed before this action completed. Refresh and try again."
          : modelRegistryFailureMessage(error),
      );
    } finally {
      setPendingLifecycleId(null);
    }
  }

  function performLifecycleAction(model: ModelRegistryItem, action: ModelLifecycleAction) {
    setPendingConfirm({ model, action });
  }

  return (
    <AppShell
      title="Model Registry"
      eyebrow="MODEL LIBRARY"
      description="Browse saved model versions by their recorded training experiment. Each version keeps its own configuration, metrics, and artifact status."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Models" }]}
      activeItem="Models"
      homeHref="/workspace"
      actions={<Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} disabled={loadState === "loading"} onClick={() => setReloadGeneration((value) => value + 1)}>Refresh models</Button>}
    >
      <div className={`model-registry-page ${styles.page}`}>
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
            <ModalitySwitch
              label="Model modality"
              value={filters.modality === "image" ? "image" : filters.modality === "tabular" ? "tabular" : "all"}
              onChange={(modality) => updateFilter("modality", modality === "all" ? "" : modality)}
            />
            <SelectField
              label="Task type"
              value={filters.taskType}
              options={[
                { label: "All task types", value: "" },
                { label: "Classification", value: "classification" },
                { label: "Regression", value: "regression" },
                { label: "Image classification", value: "image_classification" },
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
            <Button
              type="button"
              variant={filters.activeOnly ? "primary" : "outline"}
              aria-pressed={Boolean(filters.activeOnly)}
              onClick={() => updateFilter("activeOnly", filters.activeOnly ? false : true)}
            >Hide archived</Button>
          </div>
          <DatasetPicker
            accessToken={accessToken ?? ""}
            value={filters.sessionId ?? null}
            selectedSession={selectedDataset}
            label="Filter models by dataset"
            hint="Choose a Dataset Session to show model versions trained from it."
            onChange={(session) => {
              setSelectedDataset(session);
              updateFilter("sessionId", session.id);
            }}
          />
          {filters.sessionId && <Button type="button" variant="ghost" onClick={clearDatasetFilter}>Clear dataset filter</Button>}
        </Card>

        {accessToken && <DimensionalityReductionRegistryPanel
          key={`${filters.sessionId ?? ""}:${initialRunId ?? ""}`}
          token={accessToken} sessionId={filters.sessionId} runId={initialRunId} onUnauthorized={logout}
        />}
        {accessToken && <CompositeRegistryPanel key={`${filters.sessionId ?? ""}:${initialRunId ?? ""}`}
          token={accessToken} sessionId={filters.sessionId} runId={initialRunId} onUnauthorized={logout} />}

        {filters.sessionId && <Card className="model-registry-targetless-artifacts">
          <div className="model-registry-experiment-heading"><div><span className="section-overline">UNSUPERVISED ARTIFACTS</span><h2>Clustering and Anomaly Detection</h2><p>These fitted artifacts are managed separately from supervised ModelVersions and cannot be used in supervised comparison or prediction.</p></div></div>
          {targetlessArtifactsLoading && <p role="status">Loading owner-scoped unsupervised artifacts…</p>}
          {targetlessArtifactsError && <Alert tone="error" title="Unsupervised artifacts unavailable">{targetlessArtifactsError}</Alert>}
          {!targetlessArtifactsLoading && !targetlessArtifactsError && targetlessArtifacts.length === 0 && <p className="model-registry-count">No clustering or anomaly artifacts are registered for this dataset.</p>}
          {targetlessArtifacts.length > 0 && <ul className="results-artifact-list">{targetlessArtifacts.map((artifact) => <li key={artifact.id}>
            <span className="results-artifact-icon"><Database size={16} aria-hidden="true" /></span>
            <div><strong>{artifact.artifact_kind === "fitted_model" ? `Fitted ${artifact.task_type === "anomaly_detection" ? "anomaly" : "clustering"} model` : artifact.artifact_kind === "fitted_dataset_results" ? "Fitted-row results" : artifact.artifact_kind === "clustering_report" ? "Clustering report" : artifact.artifact_kind === "clustering_reproduction_notebook" ? "Clustering notebook" : artifact.artifact_kind === "anomaly_report" ? "Anomaly detection report" : artifact.artifact_kind === "anomaly_reproduction_notebook" ? "Anomaly reproduction notebook" : "Targetless artifact"}</strong>
              <small>{[artifact.estimator_id, artifact.task_type, artifact.output_scope, artifact.supported_operations?.join(", "), `${Object.keys(artifact.feature_schema ?? {}).length}${artifact.feature_schema_truncated ? "+" : ""} features`, artifact.dependency_compatibility ?? "compatibility unavailable"].filter(Boolean).join(" · ")}</small>
              {artifact.anomaly_output_contract && <small>{[String(artifact.anomaly_output_contract.primary_raw_score_method ?? "score method unavailable"), String(artifact.anomaly_output_contract.raw_score_direction ?? "score direction unavailable").replaceAll("_", " "), String(artifact.anomaly_output_contract.threshold_semantics ?? "threshold unavailable"), `parameters ${JSON.stringify(artifact.effective_parameters ?? {})}`].join(" · ")}</small>}
              {artifact.compatibility_message && <small>{artifact.compatibility_message}</small>}
            </div>
            {artifact.run_id && <Link className="button button-outline" href={`/workspace/results?session_id=${encodeURIComponent(filters.sessionId ?? "")}&run_id=${encodeURIComponent(artifact.run_id)}`}>Open run files</Link>}
          </li>)}</ul>}
        </Card>}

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
        {lifecycleError && <Alert tone="error" title="Model lifecycle action failed">{lifecycleError}</Alert>}
        {lifecycleNotice && <Alert tone="success" title="Model lifecycle updated">{lifecycleNotice}</Alert>}

        {contentState === "loading" && <RegistrySkeleton />}
        {contentState === "empty" && (
          <Card><EmptyState
            title={filters.search || filters.taskType || filters.sessionId || filters.activeOnly ? "No models match these filters" : "No registered models yet"}
            description={filters.search || filters.taskType || filters.sessionId || filters.activeOnly
              ? "Try a different search, task type, dataset, or archived-model setting."
              : "Models appear here after a training run registers a version."}
            action={(filters.search || filters.taskType || filters.sessionId || filters.activeOnly) ? <Button type="button" variant="outline" onClick={() => { setSearchDraft(""); setSelectedDataset(null); setFilters((current) => ({ ...current, page: 1, search: "", taskType: "", sessionId: undefined, activeOnly: false })); }}>Clear filters</Button> : undefined}
          /></Card>
        )}
        {contentState === "ready" && data && (
          <>
            <p className="model-registry-count">
              Showing {(data.page - 1) * data.page_size + 1}–{Math.min(data.page * data.page_size, data.total)} of {data.total.toLocaleString(intlLocale(currentLocale()))} model versions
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
                  <span>{group.models.length} model version{group.models.length === 1 ? "" : "s"} shown</span>
                </div>
                <div className="model-registry-table-scroll">
                  <table className="model-registry-table">
                    <thead><tr><th scope="col"><span className="sr-only">Compare</span></th><th scope="col">Model version</th><th scope="col">Algorithm</th><th scope="col">Task</th><th scope="col">Target</th><th scope="col">Source run</th><th scope="col">Evaluation</th><th scope="col">Status</th><th scope="col">Created</th><th scope="col">Artifact</th><th scope="col"><span className="sr-only">Details</span></th><th scope="col">Actions</th></tr></thead>
                    <tbody>{group.models.map((model) => (
                      <ModelVersionRow
                        key={model.id}
                        model={model}
                        selected={selectedModels.some((item) => item.id === model.id)}
                        onToggle={toggleModelSelection}
                        pendingModelId={pendingLifecycleId}
                        onLifecycleAction={(version, action) => void performLifecycleAction(version, action)}
                      />
                    ))}</tbody>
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
        <RegistryComparisonPanel
          accessToken={accessToken}
          selectedModels={selectedModels}
          onRemove={(id) => setSelectedModels((current) => removeRegistryComparisonSelection(current, id))}
          onClear={() => setSelectedModels([])}
        />
      </div>
      <ConfirmDialog
        open={pendingConfirm !== null}
        title={pendingConfirm ? `${pendingConfirm.action === "promote" ? "Promote" : pendingConfirm.action === "archive" ? "Archive" : "Restore"} ${pendingConfirm.model.model_name ?? "Model"} version ${pendingConfirm.model.version}?` : ""}
        confirmLabel={pendingConfirm?.action === "promote" ? "Promote" : pendingConfirm?.action === "archive" ? "Archive" : "Restore"}
        destructive={pendingConfirm?.action === "archive"}
        busy={pendingLifecycleId !== null}
        onClose={() => setPendingConfirm(null)}
        onConfirm={() => {
          if (!pendingConfirm) return;
          const { model, action } = pendingConfirm;
          setPendingConfirm(null);
          void executeLifecycleAction(model, action);
        }}
      >
        <p>{pendingConfirm?.action === "promote"
          ? "This replaces the promoted version in this model family. Other versions stay in history."
          : pendingConfirm?.action === "archive"
            ? "It will remain in history with its metrics and artifact, but will no longer be active for prediction."
            : "It returns to candidate status. It will not be promoted automatically."}</p>
      </ConfirmDialog>
    </AppShell>
  );
}
