"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { getModelRegistryDetail, listModelRegistry } from "@/features/models/model-registry-api";
import { predictSingleRecord } from "@/features/models/model-playground-api";
import { createPredictionHistory } from "@/features/models/prediction-history-api";
import { buildComparisonHistoryInput, historyErrorCodeFrom, historyResultFromPlayground } from "@/features/models/prediction-history-state";
import { elapsedPredictionMilliseconds, startPredictionTimer } from "@/features/models/prediction-timing";
import {
  compareModelCompatibility,
  createSharedPredictionJobs,
  hasCompatibleClassProbabilityLabels,
  isCurrentComparisonRequest,
  modelSelectionName,
  runIndependentPredictions,
} from "@/features/models/model-comparison-state";
import {
  emptyPlaygroundValues,
  formatPlaygroundResult,
  formatRegressionPrediction,
  getFeatureInputFields,
  modelSelectionLabel,
  playgroundFailureMessage,
  PredictionSubmissionGate,
  supportsNewRowPrediction,
  validatePlaygroundInput,
  type PlaygroundResult,
} from "@/features/models/model-playground-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryDetail, ModelRegistryPage } from "@/types/api";
import { currentLocale, formatNumber } from "../i18n/locale.ts";

const PAGE_SIZE = 100;

interface ListResult {
  key: string;
  state: "ready" | "error" | "cancelled";
  data?: ModelRegistryPage;
  error?: string;
}

type DetailState =
  | { state: "loading" }
  | { state: "ready"; model: ModelRegistryDetail }
  | { state: "error"; error: string }
  | { state: "cancelled" };

type PredictionRow =
  | { state: "loading" }
  | { state: "success"; result: PlaygroundResult; requestMs: number }
  | { state: "error"; error: string; errorCode?: "invalid_result" | "invalid_input" | "model_unavailable" | "prediction_failed" | "batch_rows_failed"; requestMs?: number }
  | { state: "cancelled"; requestMs?: number };

interface ModelComparisonPanelProps {
  accessToken: string | null;
  userId: string;
  sessionId: string | null;
  onUnauthorized: () => void;
  onHistorySaveError: (message: string) => void;
}

function formatRequestTime(requestMs?: number): string {
  if (requestMs === undefined || !Number.isFinite(requestMs)) return "Unavailable";
  return `${formatNumber(currentLocale(), requestMs, { maximumFractionDigits: 1 })} ms`;
}

function formatProbability(probability: number): string {
  return formatNumber(currentLocale(), probability, {
    style: "percent",
    maximumFractionDigits: 2,
  });
}

function modelNameFromList(page: ModelRegistryPage | undefined, modelId: string): string {
  const model = page?.items.find((item) => item.id === modelId);
  return model ? modelSelectionLabel(model) : `Model version ${modelId}`;
}

export function ModelComparisonPanel({
  accessToken,
  userId,
  sessionId,
  onUnauthorized,
  onHistorySaveError,
}: ModelComparisonPanelProps) {
  const [modelsPage, setModelsPage] = useState(1);
  const [searchDraft, setSearchDraft] = useState("");
  const [search, setSearch] = useState("");
  const [listResult, setListResult] = useState<ListResult | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [details, setDetails] = useState<Record<string, DetailState>>({});
  const [selectionNotice, setSelectionNotice] = useState("");
  const [addingModelId, setAddingModelId] = useState("");
  const [refreshingSchemas, setRefreshingSchemas] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState("");
  const [rowResults, setRowResults] = useState<Record<string, PredictionRow>>({});
  const [comparisonPhase, setComparisonPhase] = useState<"idle" | "running" | "completed" | "cancelled">("idle");
  const selectedIdsRef = useRef<string[]>([]);
  const listGeneration = useRef(0);
  const selectionGeneration = useRef(0);
  const comparisonGeneration = useRef(0);
  const detailControllers = useRef(new Map<string, AbortController>());
  const predictionControllers = useRef(new Map<string, AbortController>());
  const predictionGate = useRef(new PredictionSubmissionGate());
  const cancelRequested = useRef(false);
  const mounted = useRef(false);

  const listKey = `${userId}:${modelsPage}:${search}:${sessionId ?? ""}`;
  const currentList = listResult?.key === listKey ? listResult : null;
  const modelPage = currentList?.state === "ready" ? currentList.data : undefined;
  const query = useMemo(() => ({
    page: modelsPage,
    pageSize: PAGE_SIZE,
    search,
    sessionId: sessionId ?? undefined,
    taskType: "" as const,
    activeOnly: true,
    sortBy: "created_at" as const,
    sortOrder: "desc" as const,
  }), [modelsPage, search, sessionId]);

  useEffect(() => {
    mounted.current = true;
    const mountedDetailControllers = detailControllers.current;
    const mountedPredictionControllers = predictionControllers.current;
    const mountedPredictionGate = predictionGate.current;
    return () => {
      mounted.current = false;
      listGeneration.current += 1;
      selectionGeneration.current += 1;
      comparisonGeneration.current += 1;
      mountedDetailControllers.forEach((controller) => controller.abort());
      mountedPredictionControllers.forEach((controller) => controller.abort());
      mountedPredictionControllers.clear();
      mountedPredictionGate.release();
    };
  }, []);

  useEffect(() => {
    if (!accessToken) return;
    const requestId = ++listGeneration.current;
    let active = true;
    const controller = new AbortController();
    listModelRegistry(accessToken, query, controller.signal)
      .then((response) => {
        if (!active || requestId !== listGeneration.current) return;
        setListResult({ key: listKey, state: "ready", data: response });
      })
      .catch((error: unknown) => {
        if (!active || requestId !== listGeneration.current) return;
        if (isApiCancelled(error)) {
          setListResult({ key: listKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          onUnauthorized();
          return;
        }
        setListResult({ key: listKey, state: "error", error: "Registered model versions could not be loaded." });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [accessToken, listKey, onUnauthorized, query]);

  const updateSelectedIds = (nextIds: string[]) => {
    selectedIdsRef.current = nextIds;
    setSelectedIds(nextIds);
  };

  const invalidateComparison = (clearResults = true) => {
    comparisonGeneration.current += 1;
    predictionControllers.current.forEach((controller) => controller.abort());
    predictionControllers.current.clear();
    predictionGate.current.release();
    cancelRequested.current = false;
    setComparisonPhase("idle");
    if (clearResults) setRowResults({});
  };

  const loadModelDetail = async (modelId: string): Promise<ModelRegistryDetail | null> => {
    if (!accessToken) return null;
    detailControllers.current.get(modelId)?.abort();
    const controller = new AbortController();
    detailControllers.current.set(modelId, controller);
    setDetails((current) => ({ ...current, [modelId]: { state: "loading" } }));
    try {
      const model = await getModelRegistryDetail(accessToken, modelId, controller.signal);
      if (!mounted.current || detailControllers.current.get(modelId) !== controller) return null;
      setDetails((current) => ({ ...current, [modelId]: { state: "ready", model } }));
      return model;
    } catch (error: unknown) {
      if (!mounted.current || detailControllers.current.get(modelId) !== controller) return null;
      if (isApiCancelled(error)) {
        setDetails((current) => ({ ...current, [modelId]: { state: "cancelled" } }));
        return null;
      }
      if (error instanceof ApiError && (error.status === 401)) {
        onUnauthorized();
      }
      setDetails((current) => ({
        ...current,
        [modelId]: { state: "error", error: "This model version’s schema could not be loaded." },
      }));
      return null;
    } finally {
      if (detailControllers.current.get(modelId) === controller) {
        detailControllers.current.delete(modelId);
      }
    }
  };

  const handleModelToggle = async (modelId: string, checked: boolean) => {
    if (addingModelId || refreshingSchemas || comparisonPhase === "running") return;
    selectionGeneration.current += 1;
    const generation = selectionGeneration.current;
    invalidateComparison();
    setFieldErrors({});
    setFormError("");
    setValues({});
    setSelectionNotice("");

    const currentIds = selectedIdsRef.current;
    if (!checked) {
      const nextIds = currentIds.filter((id) => id !== modelId);
      updateSelectedIds(nextIds);
      return;
    }
    if (currentIds.includes(modelId)) return;

    const summary = modelPage?.items.find((item) => item.id === modelId);
    if (summary && summary.task_type !== "classification" && summary.task_type !== "regression") {
      setSelectionNotice(`${modelSelectionLabel(summary)} cannot be selected because its task type is unavailable or unsupported.`);
      return;
    }
    if (summary && !summary.artifact_available) {
      setSelectionNotice(`${modelSelectionLabel(summary)} cannot be selected because its registered artifact is unavailable.`);
      return;
    }
    if (currentIds.length === 0) {
      updateSelectedIds([modelId]);
      void loadModelDetail(modelId);
      return;
    }

    const currentModels = currentIds.map((id) => {
      const detail = details[id];
      return detail?.state === "ready" ? detail.model : undefined;
    });
    if (currentModels.some((model) => model === undefined)) {
      setSelectionNotice("Wait for the selected model schemas to load before adding another version.");
      return;
    }
    const unsupportedCurrent = (currentModels as ModelRegistryDetail[])
      .map((model) => ({ model, form: getFeatureInputFields(model.feature_schema, model.feature_metadata) }))
      .find(({ form }) => !form.supported);
    if (unsupportedCurrent) {
      setSelectionNotice(`${modelSelectionLabel(unsupportedCurrent.model)} cannot be compared because its schema is unsupported: ${unsupportedCurrent.form.reason}`);
      return;
    }

    setAddingModelId(modelId);
    const candidate = await loadModelDetail(modelId);
    if (generation !== selectionGeneration.current || selectedIdsRef.current.join("\u0000") !== currentIds.join("\u0000")) return;
    setAddingModelId("");
    if (!candidate) {
      setSelectionNotice(`${modelSelectionName(summary ?? { model_name: null, version: 0 })} could not be selected because its schema is unavailable.`);
      return;
    }
    if (!supportsNewRowPrediction(candidate)) {
      setSelectionNotice(`${modelSelectionLabel(candidate)} cannot be selected because it does not support prediction for new rows.`);
      return;
    }
    if (!candidate.artifact_available) {
      setSelectionNotice(`${modelSelectionLabel(candidate)} cannot be selected because its registered artifact is unavailable.`);
      return;
    }
    const candidateForm = getFeatureInputFields(candidate.feature_schema, candidate.feature_metadata);
    if (!candidateForm.supported) {
      setSelectionNotice(`${modelSelectionLabel(candidate)} cannot be selected because its schema is unsupported: ${candidateForm.reason}`);
      return;
    }
    const compatibility = compareModelCompatibility([
      ...(currentModels as ModelRegistryDetail[]),
      candidate,
    ]);
    if (!compatibility.compatible) {
      setSelectionNotice(`${modelSelectionName(candidate)} cannot be selected: ${compatibility.reasons.join(" ")}`);
      return;
    }
    updateSelectedIds([...currentIds, modelId]);
  };

  const removeSelectedModel = (modelId: string) => {
    if (comparisonPhase === "running") invalidateComparison();
    selectionGeneration.current += 1;
    detailControllers.current.get(modelId)?.abort();
    updateSelectedIds(selectedIdsRef.current.filter((id) => id !== modelId));
    setSelectionNotice("");
    setValues({});
    setFieldErrors({});
    setFormError("");
    setComparisonPhase("idle");
    setRowResults({});
  };

  const refreshSelectedSchemas = async () => {
    if (!selectedIdsRef.current.length || refreshingSchemas || comparisonPhase === "running") return;
    const requestIds = [...selectedIdsRef.current];
    const generation = ++selectionGeneration.current;
    setRefreshingSchemas(true);
    setAddingModelId("");
    setSelectionNotice("");
    setValues({});
    setFieldErrors({});
    setFormError("");
    invalidateComparison();
    await Promise.all(requestIds.map((id) => loadModelDetail(id)));
    if (generation === selectionGeneration.current && mounted.current) setRefreshingSchemas(false);
  };

  const selectedDetails = selectedIds.map((id) => {
    const detail = details[id];
    return detail?.state === "ready" ? detail.model : undefined;
  });
  const allSchemasReady = selectedIds.length > 0 && selectedDetails.every((model) => model !== undefined);
  const readyDetails = selectedDetails.filter(
    (model): model is ModelRegistryDetail => model !== undefined,
  );
  const compatibility = allSchemasReady && selectedIds.length >= 2
    ? compareModelCompatibility(readyDetails)
    : null;
  const firstDetail = readyDetails[0];
  const featureForm = compatibility?.compatible && firstDetail
    ? getFeatureInputFields(firstDetail.feature_schema, firstDetail.feature_metadata)
    : null;
  const canCompare = Boolean(
    accessToken
      && selectedIds.length >= 2
      && allSchemasReady
      && readyDetails.every(supportsNewRowPrediction)
      && readyDetails.every((model) => model.artifact_available)
      && compatibility?.compatible
      && featureForm?.supported
      && comparisonPhase !== "running"
      && !addingModelId
      && !refreshingSchemas,
  );
  const selectedSchemaLoading = selectedIds.some((id) => details[id]?.state === "loading");
  const selectedSchemaErrors = selectedIds.flatMap((id) => {
    const state = details[id];
    return state?.state === "error" ? [`${modelNameFromList(modelPage, id)}: ${state.error}`] : [];
  });
  const unavailableArtifactModels = readyDetails.filter((model) => !model.artifact_available);

  const submitComparison = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canCompare || !firstDetail || !accessToken || predictionGate.current.isActive()) return;
    const validation = validatePlaygroundInput(
      firstDetail.feature_schema,
      values,
      firstDetail.feature_metadata,
    );
    setFieldErrors(validation.errors);
    if (!validation.ok) {
      setFormError(validation.reason ?? "Review the highlighted feature values.");
      return;
    }
    if (!predictionGate.current.tryStart()) return;

    const requestModelIds = [...selectedIdsRef.current];
    const generation = ++comparisonGeneration.current;
    const operationStartedAt = startPredictionTimer();
    const historyRows = new Map<string, PredictionRow>();
    cancelRequested.current = false;
    onHistorySaveError("");
    setFormError("");
    setRowResults(Object.fromEntries(requestModelIds.map((id) => [id, { state: "loading" as const }])));
    setComparisonPhase("running");
    const jobs = createSharedPredictionJobs(requestModelIds, validation.record);

    await runIndependentPredictions(
      jobs,
      async (modelId, record) => {
        const controller = new AbortController();
        predictionControllers.current.set(modelId, controller);
        const startedAt = startPredictionTimer();
        try {
          const response = await predictSingleRecord(accessToken, modelId, record, controller.signal);
          const model = details[modelId];
          if (model?.state !== "ready") throw new Error("Selected model schema is unavailable.");
          if (response.model_version_id !== modelId) throw new Error("Prediction response model did not match the selected version.");
          const result = formatPlaygroundResult(model.model, response);
          const requestMs = elapsedPredictionMilliseconds(startedAt);
          return result.kind === "invalid"
            ? { state: "error" as const, error: result.message, errorCode: "invalid_result" as const, requestMs }
            : { state: "success" as const, result, requestMs };
        } catch (error: unknown) {
          const requestMs = elapsedPredictionMilliseconds(startedAt);
          return isApiCancelled(error)
            ? { state: "cancelled" as const, requestMs }
            : { state: "error" as const, error: playgroundFailureMessage(error), errorCode: historyErrorCodeFrom(error), requestMs };
        } finally {
          if (predictionControllers.current.get(modelId) === controller) {
            predictionControllers.current.delete(modelId);
          }
        }
      },
      (modelId, outcome) => {
        const row: PredictionRow = outcome.status === "fulfilled"
          ? outcome.value
          : { state: "error", error: playgroundFailureMessage(outcome.reason), errorCode: historyErrorCodeFrom(outcome.reason) };
        historyRows.set(modelId, row);
        if (!isCurrentComparisonRequest(
          generation,
          comparisonGeneration.current,
          requestModelIds,
          selectedIdsRef.current,
        )) return;
        setRowResults((current) => ({ ...current, [modelId]: row }));
      },
    );

    const historyModels = requestModelIds.map((modelId) => {
      const row = historyRows.get(modelId);
      if (!row || row.state === "loading") {
        return { model_version_id: modelId, status: "cancelled" as const };
      }
      if (row.state === "success") {
        const result = historyResultFromPlayground(row.result);
        if (!result) {
          return {
            model_version_id: modelId,
            status: "failed" as const,
            duration_ms: Math.round(row.requestMs),
            error_code: "invalid_result" as const,
          };
        }
        return {
          model_version_id: modelId,
          status: "success" as const,
          duration_ms: Math.round(row.requestMs),
          result,
        };
      }
      if (row.state === "error") {
        return {
          model_version_id: modelId,
          status: "failed" as const,
          duration_ms: row.requestMs === undefined ? undefined : Math.round(row.requestMs),
          error_code: row.errorCode ?? "prediction_failed" as const,
        };
      }
      return {
        model_version_id: modelId,
        status: "cancelled" as const,
        duration_ms: "requestMs" in row && row.requestMs !== undefined ? Math.round(row.requestMs) : undefined,
      };
    });
    const historyPayload = buildComparisonHistoryInput(
      historyModels,
      Math.round(elapsedPredictionMilliseconds(operationStartedAt)),
    );
    if (historyPayload) {
      try {
        await createPredictionHistory(accessToken, historyPayload);
        onHistorySaveError("");
      } catch {
        onHistorySaveError("The comparison completed, but its history record could not be saved.");
      }
    }

    if (isCurrentComparisonRequest(
      generation,
      comparisonGeneration.current,
      requestModelIds,
      selectedIdsRef.current,
    )) {
      setComparisonPhase(cancelRequested.current ? "cancelled" : "completed");
      predictionGate.current.release();
    }
  };

  const cancelComparison = () => {
    if (comparisonPhase !== "running") return;
    cancelRequested.current = true;
    predictionControllers.current.forEach((controller) => controller.abort());
  };

  const probabilityResults = selectedIds.map((id) => rowResults[id])
    .filter((row): row is Extract<PredictionRow, { state: "success" }> => row?.state === "success")
    .map((row) => row.result);
  const canAlignProbabilities = selectedIds.length >= 2
    && readyDetails.every((model) => model.probability_available === true)
    && selectedIds.every((id) => rowResults[id]?.state === "success")
    && hasCompatibleClassProbabilityLabels(probabilityResults);
  const probabilityRows = canAlignProbabilities && probabilityResults[0]?.kind === "classification"
    ? probabilityResults[0].classProbabilities?.map((item) => ({
      label: item.label,
      identity: item.identity,
      values: probabilityResults.map((result) => result.kind === "classification"
        ? result.classProbabilities?.find((probability) => probability.identity === item.identity)?.probability
        : undefined),
    })) ?? []
    : [];

  return (
    <div className="playground-comparison">
      <Card className="playground-model-picker">
        <form className="playground-model-search" onSubmit={(event) => {
          event.preventDefault();
          setSearch(searchDraft.trim());
          setModelsPage(1);
        }}>
          <TextInput
            label="Find model versions"
            type="search"
            maxLength={100}
            value={searchDraft}
            onChange={(event) => setSearchDraft(event.currentTarget.value)}
            placeholder="Model, experiment, or dataset"
          />
          <Button type="submit">Search</Button>
        </form>
        {currentList?.state === "error" && <Alert tone="error" title="Model list unavailable">{currentList.error}</Alert>}
        {currentList?.state === "cancelled" && <Alert tone="info" title="Model list request cancelled">Search again to continue.</Alert>}
        {!currentList && <div className="playground-loading" role="status" aria-label="Loading model versions"><Skeleton /><Skeleton /></div>}
        {modelPage && modelPage.total === 0 && <p className="playground-hint">No registered model versions match this search.</p>}
        {modelPage && modelPage.items.some(supportsNewRowPrediction) && (
          <div className="playground-comparison-model-list" aria-label="Registered model versions">
            {modelPage.items.filter(supportsNewRowPrediction).map((model) => {
              const selected = selectedIds.includes(model.id);
              const unavailableArtifact = !model.artifact_available;
              return (
                <label className="playground-comparison-model-option" key={model.id}>
                  <input
                    type="checkbox"
                    checked={selected}
                    disabled={Boolean(addingModelId || refreshingSchemas || comparisonPhase === "running" || unavailableArtifact)}
                    onChange={(event) => { void handleModelToggle(model.id, event.currentTarget.checked); }}
                  />
                  <span>
                    <strong>{modelSelectionLabel(model)}</strong>
                    <small>{model.dataset_name ?? "Dataset unavailable"} · {model.target_column ?? "Target unavailable"}</small>
                    {unavailableArtifact && <small className="playground-comparison-option-warning">Cannot select: registered model artifact is unavailable.</small>}
                  </span>
                </label>
              );
            })}
          </div>
        )}
        {modelPage && modelPage.items.length > 0 && !modelPage.items.some(supportsNewRowPrediction) && <p className="playground-hint">No prediction-compatible model versions are available on this page.</p>}
        {modelPage && modelPage.total_pages > 1 && (
          <div className="playground-model-pagination">
            <span>Model page {modelPage.page} of {modelPage.total_pages} · {modelPage.total.toLocaleString(intlLocale(currentLocale()))} versions</span>
            <div>
              <Button type="button" variant="outline" disabled={modelPage.page <= 1} onClick={() => setModelsPage((page) => Math.max(1, page - 1))}>Previous</Button>
              <Button type="button" variant="outline" disabled={!modelPage.has_more} onClick={() => setModelsPage((page) => Math.min(modelPage.total_pages, page + 1))}>Next</Button>
            </div>
          </div>
        )}
      </Card>

      <Card className="playground-comparison-selection">
        <div className="playground-section-heading">
          <div><span className="section-overline">MODEL COMPARISON</span><h2>Selected versions</h2></div>
          <Button
            type="button"
            variant="outline"
            disabled={!selectedIds.length || refreshingSchemas || addingModelId !== "" || comparisonPhase === "running"}
            loading={refreshingSchemas}
            onClick={() => { void refreshSelectedSchemas(); }}
          >Refresh schemas</Button>
        </div>
        {selectedIds.length === 0
          ? <p className="playground-hint">Select at least two compatible registered model versions to compare predictions.</p>
          : (
            <ul className="playground-comparison-selected-list">
              {selectedIds.map((id) => {
                const detail = details[id];
                const label = detail?.state === "ready"
                  ? modelSelectionLabel(detail.model)
                  : modelNameFromList(modelPage, id);
                return (
                  <li key={id}>
                    <span>{label}</span>
                    {detail?.state === "loading" && <Badge tone="amber">Loading schema</Badge>}
                    {detail?.state === "ready" && <Badge tone="green">Schema ready</Badge>}
                    {detail?.state === "error" && <Badge tone="amber">Schema error</Badge>}
                    {detail?.state === "cancelled" && <Badge tone="amber">Schema cancelled</Badge>}
                    <Button type="button" variant="outline" disabled={comparisonPhase === "running"} onClick={() => removeSelectedModel(id)}>Remove</Button>
                  </li>
                );
              })}
            </ul>
          )}
        {selectedIds.length > 0 && (
          <p className="playground-hint">Compatibility uses stored task, feature schema, and target columns; regression versions must also share a registered dataset name. Class probabilities align only when prediction responses confirm matching typed labels. Registry details do not include regression units.</p>
        )}
        {selectionNotice && <Alert tone="warning" title="Model cannot be selected">{selectionNotice}</Alert>}
        {selectedSchemaLoading && <p className="playground-hint" role="status">Loading selected model schemas…</p>}
        {selectedSchemaErrors.length > 0 && (
          <Alert tone="error" title="A model schema could not be loaded">
            <ul>{selectedSchemaErrors.map((error) => <li key={error}>{error}</li>)}</ul>
          </Alert>
        )}
        {unavailableArtifactModels.length > 0 && (
          <Alert tone="warning" title="A selected model artifact is unavailable">
            {unavailableArtifactModels.map(modelSelectionLabel).join(" · ")} Remove unavailable versions before comparing.
          </Alert>
        )}
        {selectedIds.length === 1 && allSchemasReady && firstDetail && (
          <p className="playground-hint">Select one more version with the same task, feature schema, logical metadata, and target column.</p>
        )}
        {selectedIds.length === 1 && allSchemasReady && firstDetail && !getFeatureInputFields(firstDetail.feature_schema, firstDetail.feature_metadata).supported && (
          <Alert tone="warning" title="Model cannot be compared">{getFeatureInputFields(firstDetail.feature_schema, firstDetail.feature_metadata).reason}</Alert>
        )}
        {compatibility && !compatibility.compatible && (
          <Alert tone="warning" title="Selected models are incompatible">
            <ul>{compatibility.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
          </Alert>
        )}
        {compatibility?.compatible && featureForm && !featureForm.supported && (
          <Alert tone="warning" title="Shared input schema is unsupported">{featureForm.reason}</Alert>
        )}
        {canCompare && <Badge tone="green">Ready to compare</Badge>}
      </Card>

      {canCompare && firstDetail && featureForm?.supported && (
        <Card className="playground-input-card">
          <div className="playground-section-heading">
            <div><span className="section-overline">SHARED INPUT</span><h2>Prediction features</h2></div>
            <span>{featureForm.fields.length} shared feature{featureForm.fields.length === 1 ? "" : "s"}</span>
          </div>
          <p className="playground-hint">One record will be sent unchanged to every selected model version. Each version uses its own saved preprocessing pipeline.</p>
          <form onSubmit={submitComparison} noValidate>
            <div className="playground-feature-grid">
              {featureForm.fields.map((field) => field.kind === "boolean" ? (
                <SelectField
                  key={field.name}
                  label={`${field.name} · ${field.dtype}`}
                  hint={field.hint}
                  error={fieldErrors[field.name]}
                  value={values[field.name] ?? ""}
                  disabled={comparisonPhase === "running"}
                  options={[{ label: "Choose true or false", value: "" }, { label: "True", value: "true" }, { label: "False", value: "false" }]}
                  onChange={(event) => {
                    setValues((current) => ({ ...current, [field.name]: event.currentTarget.value }));
                    setFieldErrors((current) => ({ ...current, [field.name]: "" }));
                    setFormError("");
                    setRowResults({});
                    setComparisonPhase("idle");
                  }}
                />
              ) : (
                <TextInput
                  key={field.name}
                  label={`${field.name} · ${field.dtype}`}
                  hint={field.hint}
                  error={fieldErrors[field.name]}
                  type={field.kind === "number" ? "number" : "text"}
                  step={field.kind === "number" ? "any" : undefined}
                  maxLength={field.kind === "text" || field.kind === "date_text" ? 4096 : undefined}
                  value={values[field.name] ?? ""}
                  disabled={comparisonPhase === "running"}
                  onChange={(event) => {
                    setValues((current) => ({ ...current, [field.name]: event.currentTarget.value }));
                    setFieldErrors((current) => ({ ...current, [field.name]: "" }));
                    setFormError("");
                    setRowResults({});
                    setComparisonPhase("idle");
                  }}
                />
              ))}
            </div>
            {formError && <Alert tone="error" title="Input needs attention">{formError}</Alert>}
            <div className="playground-actions">
              <Button type="submit" disabled={comparisonPhase === "running"} loading={comparisonPhase === "running"}>Compare predictions</Button>
              {comparisonPhase === "running" && <Button type="button" variant="outline" onClick={cancelComparison}>Cancel comparison</Button>}
              <Button
                type="button"
                variant="outline"
                disabled={comparisonPhase === "running"}
                onClick={() => {
                  setValues(emptyPlaygroundValues(firstDetail.feature_schema));
                  setFieldErrors({});
                  setFormError("");
                  setRowResults({});
                  setComparisonPhase("idle");
                }}
              >Reset input</Button>
            </div>
          </form>
        </Card>
      )}

      {comparisonPhase === "completed" && <Alert tone="info" title="Comparison completed">Predictions are shown independently. No model is ranked as best from a single input.</Alert>}
      {comparisonPhase === "cancelled" && <Alert tone="info" title="Comparison cancelled">Completed model results remain available; pending requests were stopped.</Alert>}
      {comparisonPhase !== "idle" && selectedIds.some((id) => rowResults[id]?.state === "loading") && <p role="status" className="playground-hint">Waiting for model predictions…</p>}

      {probabilityResults.length > 0 && !canAlignProbabilities && (
        <p className="playground-hint">Class probability distributions are shown with each model’s own labels; they are not aligned across versions because mappings differ or a result is unavailable.</p>
      )}
      {canAlignProbabilities && probabilityRows.length > 0 && (
        <Card className="playground-probability-comparison">
          <span className="section-overline">ALIGNED CLASS PROBABILITIES</span>
          <div className="playground-comparison-table-wrap">
            <table className="playground-comparison-table">
              <thead><tr><th scope="col">Class</th>{selectedIds.map((id) => <th scope="col" key={id}>{modelNameFromList(modelPage, id)}</th>)}</tr></thead>
              <tbody>
                {probabilityRows.map((row) => (
                  <tr key={row.identity}>
                    <th scope="row">{row.label}</th>
                    {row.values.map((probability, index) => (
                      <td key={`${row.label}-${selectedIds[index]}`} data-label={modelNameFromList(modelPage, selectedIds[index])}>{probability === undefined ? "Unavailable" : formatProbability(probability)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {selectedIds.some((id) => rowResults[id] !== undefined) && (
        <section className="playground-comparison-results" aria-label="Per-model prediction results" aria-live="polite">
          <div className="playground-section-heading"><div><span className="section-overline">PREDICTION RESULTS</span><h2>Model outputs</h2></div></div>
          {selectedIds.map((id) => {
            const row = rowResults[id];
            const detail = details[id];
            const label = detail?.state === "ready" ? modelSelectionLabel(detail.model) : modelNameFromList(modelPage, id);
            return (
              <Card className="playground-comparison-result" key={id}>
                <div className="playground-comparison-result-heading">
                  <h3>{label}</h3>
                  {row?.state === "success" && <Badge tone="green">Success</Badge>}
                  {row?.state === "loading" && <Badge tone="amber">Loading</Badge>}
                  {row?.state === "error" && <Badge tone="amber">Failed</Badge>}
                  {row?.state === "cancelled" && <Badge tone="amber">Cancelled</Badge>}
                </div>
                {row?.state === "loading" && <p role="status" className="playground-hint">Prediction is running for this model.</p>}
                {row?.state === "error" && <Alert tone="error" title="Prediction failed">{row.error}</Alert>}
                {row?.state === "cancelled" && <p className="playground-hint">This model prediction was cancelled.</p>}
                {(row?.state === "error" || row?.state === "cancelled") && <p className="playground-hint">Client-observed request time: {formatRequestTime(row.requestMs)}</p>}
                {row?.state === "success" && row.result.kind === "classification" && (
                  <>
                    <p className="playground-comparison-prediction"><span>Predicted class</span><strong>{row.result.label}</strong></p>
                    {row.result.classProbabilities?.length ? (
                      <ul className="playground-model-class-probabilities">
                        {row.result.classProbabilities.map((item, index) => (
                          <li key={`${item.label}-${index}`}>
                            <span>{item.label}{item.predicted && <Badge tone="green">Predicted</Badge>}</span>
                            <strong>{formatProbability(item.probability)}</strong>
                          </li>
                        ))}
                      </ul>
                    ) : <p className="playground-hint">Class probabilities are unavailable for this model.</p>}
                    <p className="playground-hint">Client-observed request time: {formatRequestTime(row.requestMs)}</p>
                  </>
                )}
                {row?.state === "success" && row.result.kind === "regression" && (
                  <>
                    <p className="playground-comparison-prediction"><span>Predicted value</span><strong>{formatRegressionPrediction(row.result.value)}</strong></p>
                    <p className="playground-hint">Target: {detail?.state === "ready" ? detail.model.target_column : "Unavailable"} · Client-observed request time: {formatRequestTime(row.requestMs)}</p>
                  </>
                )}
                {row?.state === "success" && row.result.kind === "invalid" && <Alert tone="error" title="Prediction result unavailable">{row.result.message}</Alert>}
              </Card>
            );
          })}
        </section>
      )}
    </div>
  );
}
