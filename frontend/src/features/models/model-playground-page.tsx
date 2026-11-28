"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ChevronLeft, ChevronRight, Play, RotateCcw } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { getModelRegistryDetail, listModelRegistry } from "@/features/models/model-registry-api";
import { predictSingleRecord } from "@/features/models/model-playground-api";
import {
  emptyPlaygroundValues,
  formatPlaygroundResult,
  getFeatureInputFields,
  isCurrentPlaygroundRequest,
  modelSelectionLabel,
  playgroundFailureMessage,
  PredictionSubmissionGate,
  validatePlaygroundInput,
  type PlaygroundResult,
} from "@/features/models/model-playground-state";
import { modelRegistryFailureMessage } from "@/features/models/model-registry-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryDetail, ModelRegistryPage, PredictResponse } from "@/types/api";

const SELECTOR_PAGE_SIZE = 100;

interface AsyncResult<T> {
  key: string;
  state: "ready" | "error" | "cancelled";
  data?: T;
  error?: string;
}

interface PredictionState {
  state: "idle" | "loading" | "success" | "error" | "cancelled";
  modelId: string;
  result?: PlaygroundResult;
  error?: string;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date);
}

function PlaygroundResultCard({ result }: { result: PlaygroundResult }) {
  if (result.kind === "invalid") return <Alert tone="error" title="Prediction result unavailable">{result.message}</Alert>;
  if (result.kind === "classification") {
    return (
      <Card className="playground-result-card" aria-live="polite">
        <span className="section-overline">CLASSIFICATION PREDICTION</span>
        <h2>{result.label}</h2>
        {result.confidence !== null
          ? <p>Probability for the predicted class: <strong>{new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 }).format(result.confidence)}</strong></p>
          : <p>Class probability was not available from this model.</p>}
      </Card>
    );
  }
  return (
    <Card className="playground-result-card" aria-live="polite">
      <span className="section-overline">REGRESSION PREDICTION</span>
      <h2>{new Intl.NumberFormat(undefined, { maximumFractionDigits: 12 }).format(result.value)}</h2>
      <p>Predicted numeric value</p>
    </Card>
  );
}

export function ModelPlaygroundPage({ initialModelId = "", selectionError = "" }: { initialModelId?: string; selectionError?: string }) {
  const { accessToken, user, logout } = useAuth();
  const [selectedModelId, setSelectedModelId] = useState(initialModelId);
  const [modelsPage, setModelsPage] = useState(1);
  const [searchDraft, setSearchDraft] = useState("");
  const [search, setSearch] = useState("");
  const [modelsResult, setModelsResult] = useState<AsyncResult<ModelRegistryPage> | null>(null);
  const [detailResult, setDetailResult] = useState<AsyncResult<ModelRegistryDetail> | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState("");
  const [prediction, setPrediction] = useState<PredictionState>({ state: "idle", modelId: initialModelId });
  const listGeneration = useRef(0);
  const detailGeneration = useRef(0);
  const predictionGeneration = useRef(0);
  const predictionController = useRef<AbortController | null>(null);
  const predictionGate = useRef(new PredictionSubmissionGate());

  const listKey = `${user?.id ?? ""}:${modelsPage}:${search}`;
  const currentModelsResult = modelsResult?.key === listKey ? modelsResult : null;
  const modelPage = currentModelsResult?.state === "ready" ? currentModelsResult.data : undefined;
  const query = useMemo(() => ({
    page: modelsPage,
    pageSize: SELECTOR_PAGE_SIZE,
    search,
    taskType: "" as const,
    sortBy: "created_at" as const,
    sortOrder: "desc" as const,
  }), [modelsPage, search]);
  const detailKey = `${user?.id ?? ""}:${selectedModelId}`;
  const currentDetailResult = detailResult?.key === detailKey ? detailResult : null;
  const selectedModel = currentDetailResult?.state === "ready" ? currentDetailResult.data : undefined;
  const featureForm = selectedModel ? getFeatureInputFields(selectedModel.feature_schema) : null;
  const canPredict = Boolean(
    accessToken
      && selectedModel
      && selectedModel.artifact_available
      && featureForm?.supported
      && (selectedModel.task_type === "classification" || selectedModel.task_type === "regression"),
  );

  useEffect(() => {
    if (!accessToken) return;
    const requestId = ++listGeneration.current;
    let active = true;
    const controller = new AbortController();
    listModelRegistry(accessToken, query, controller.signal)
      .then((response) => {
        if (!isCurrentPlaygroundRequest(active, requestId, listGeneration.current, "models", "models")) return;
        setModelsResult({ key: listKey, state: "ready", data: response });
      })
      .catch((error: unknown) => {
        if (!isCurrentPlaygroundRequest(active, requestId, listGeneration.current, "models", "models")) return;
        if (isApiCancelled(error)) {
          setModelsResult({ key: listKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
          void logout();
          return;
        }
        setModelsResult({ key: listKey, state: "error", error: modelRegistryFailureMessage(error) });
      });
    return () => { active = false; controller.abort(); };
  }, [accessToken, listKey, logout, query]);

  useEffect(() => {
    if (!accessToken || !selectedModelId) return;
    const requestId = ++detailGeneration.current;
    let active = true;
    const controller = new AbortController();
    getModelRegistryDetail(accessToken, selectedModelId, controller.signal)
      .then((model) => {
        if (!isCurrentPlaygroundRequest(active, requestId, detailGeneration.current, selectedModelId, selectedModelId)) return;
        setDetailResult({ key: detailKey, state: "ready", data: model });
      })
      .catch((error: unknown) => {
        if (!isCurrentPlaygroundRequest(active, requestId, detailGeneration.current, selectedModelId, selectedModelId)) return;
        if (isApiCancelled(error)) {
          setDetailResult({ key: detailKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
          void logout();
          return;
        }
        setDetailResult({ key: detailKey, state: "error", error: modelRegistryFailureMessage(error, { detail: true }) });
      });
    return () => { active = false; controller.abort(); };
  }, [accessToken, detailKey, logout, selectedModelId]);

  useEffect(() => () => {
    predictionGeneration.current += 1;
    predictionGate.current.release();
    predictionController.current?.abort();
  }, []);

  function changeSelection(modelId: string) {
    predictionController.current?.abort();
    predictionController.current = null;
    predictionGate.current.release();
    predictionGeneration.current += 1;
    setSelectedModelId(modelId);
    setValues({});
    setFieldErrors({});
    setFormError("");
    setPrediction({ state: "idle", modelId });
  }

  function updateValue(name: string, value: string) {
    setValues((current) => ({ ...current, [name]: value }));
    setFieldErrors((current) => ({ ...current, [name]: "" }));
    setFormError("");
    setPrediction({ state: "idle", modelId: selectedModelId });
  }

  function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSearch(searchDraft.trim());
    setModelsPage(1);
  }

  function resetForm() {
    predictionController.current?.abort();
    predictionController.current = null;
    predictionGate.current.release();
    predictionGeneration.current += 1;
    setValues(selectedModel ? emptyPlaygroundValues(selectedModel.feature_schema) : {});
    setFieldErrors({});
    setFormError("");
    setPrediction({ state: "idle", modelId: selectedModelId });
  }

  async function submitPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canPredict || !selectedModel || !accessToken || predictionGate.current.isActive()) return;
    const validation = validatePlaygroundInput(selectedModel.feature_schema, values);
    setFieldErrors(validation.errors);
    if (!validation.ok) {
      setFormError(validation.reason ?? "Review the highlighted feature values.");
      return;
    }

    if (!predictionGate.current.tryStart()) return;
    const requestId = ++predictionGeneration.current;
    const requestModelId = selectedModel.id;
    const controller = new AbortController();
    predictionController.current = controller;
    setFormError("");
    setPrediction({ state: "loading", modelId: requestModelId });
    try {
      const response: PredictResponse = await predictSingleRecord(accessToken, requestModelId, validation.record, controller.signal);
      if (!isCurrentPlaygroundRequest(true, requestId, predictionGeneration.current, requestModelId, selectedModelId)) return;
      const formatted = formatPlaygroundResult(selectedModel, response);
      if (formatted.kind === "invalid") {
        setPrediction({ state: "error", modelId: requestModelId, error: formatted.message });
      } else {
        setPrediction({ state: "success", modelId: requestModelId, result: formatted });
      }
    } catch (error: unknown) {
      if (!isCurrentPlaygroundRequest(true, requestId, predictionGeneration.current, requestModelId, selectedModelId)) return;
      if (isApiCancelled(error)) {
        setPrediction({ state: "cancelled", modelId: requestModelId });
      } else {
        setPrediction({ state: "error", modelId: requestModelId, error: playgroundFailureMessage(error) });
      }
    } finally {
      if (predictionController.current === controller) predictionController.current = null;
      if (requestId === predictionGeneration.current) predictionGate.current.release();
    }
  }

  const options = useMemo(() => {
    const items = modelPage?.items ?? [];
    const selectedFromList = items.some((model) => model.id === selectedModelId);
    const result = [{ label: "Select a model version", value: "" }];
    if (selectedModel && !selectedFromList) result.push({ label: modelSelectionLabel(selectedModel), value: selectedModel.id });
    result.push(...items.map((model) => ({ label: modelSelectionLabel(model), value: model.id })));
    return result;
  }, [modelPage?.items, selectedModel, selectedModelId]);

  const predictionCurrent = prediction.modelId === selectedModelId ? prediction : { state: "idle" as const, modelId: selectedModelId };

  return (
    <AppShell
      title="Model Playground"
      eyebrow="INTERACTIVE PREDICTION"
      description="Choose one of your registered model versions, enter a single record using its stored feature schema, and run a prediction."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Playground" }]}
      activeItem="Playground"
      homeHref="/workspace"
      statusLabel="Private workspace"
    >
      <div className="model-playground-page">
        {selectionError && <Alert tone="error" title="Invalid model selection">{selectionError}</Alert>}
        <Card className="playground-model-picker">
          <form className="playground-model-search" onSubmit={handleSearch}>
            <TextInput label="Find a model" type="search" maxLength={100} value={searchDraft} onChange={(event) => setSearchDraft(event.currentTarget.value)} placeholder="Model, experiment, or dataset" />
            <Button type="submit">Search</Button>
          </form>
          <SelectField
            label="Registered model version"
            value={selectedModelId}
            options={options}
            onChange={(event) => changeSelection(event.currentTarget.value)}
            disabled={currentModelsResult?.state === "error"}
          />
          {currentModelsResult?.state === "error" && <Alert tone="error" title="Model list unavailable">{currentModelsResult.error ?? "Registered models could not be loaded."}</Alert>}
          {currentModelsResult?.state === "cancelled" && <Alert tone="info" title="Model list request cancelled">Search or refresh the list to continue.</Alert>}
          {currentModelsResult?.state === "ready" && modelPage?.total === 0 && <p className="playground-hint">No registered model versions are available for this account.</p>}
          {modelPage && modelPage.total_pages > 1 && (
            <div className="playground-model-pagination">
              <span>Model page {modelPage.page} of {modelPage.total_pages} · {modelPage.total.toLocaleString()} versions</span>
              <div>
                <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={modelPage.page <= 1} onClick={() => setModelsPage((page) => Math.max(1, page - 1))}>Previous</Button>
                <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={!modelPage.has_more} onClick={() => setModelsPage((page) => Math.min(modelPage.total_pages, page + 1))}>Next</Button>
              </div>
            </div>
          )}
        </Card>

        {selectedModelId && currentDetailResult?.state === "error" && <Alert tone="error" title="Model version unavailable">{currentDetailResult.error ?? "This model version could not be loaded."}</Alert>}
        {selectedModelId && currentDetailResult?.state === "cancelled" && <Alert tone="info" title="Model details request cancelled">Select the model again to reload its feature schema.</Alert>}
        {selectedModelId && !currentDetailResult && <div className="playground-loading" role="status" aria-label="Loading model schema"><Skeleton /><Skeleton /></div>}

        {selectedModel && (
          <>
            <Card className="playground-selected-model">
              <div>
                <span className="section-overline">SELECTED MODEL</span>
                <h2>{modelSelectionLabel(selectedModel)}</h2>
                <p>{selectedModel.dataset_name ?? "Dataset name unavailable"} · {selectedModel.target_column ?? "Target unavailable"} · Created {formatDate(selectedModel.created_at)}</p>
              </div>
              <Badge tone={selectedModel.artifact_available ? "green" : "amber"}>{selectedModel.artifact_available ? "Artifact available" : "Artifact unavailable"}</Badge>
            </Card>

            {!selectedModel.artifact_available && <Alert tone="warning" title="Model artifact unavailable">This registered version’s artifact is missing or outside its approved storage location. Select another version or restore the artifact.</Alert>}
            {selectedModel.task_type !== "classification" && selectedModel.task_type !== "regression" && <Alert tone="warning" title="Unsupported task type">This model version does not have a supported classification or regression task recorded.</Alert>}
            {featureForm && !featureForm.supported && <Alert tone="warning" title="Unsupported input schema">{featureForm.reason} Choose a model version with a supported stored feature schema.</Alert>}

            {selectedModel.artifact_available && featureForm?.supported && (selectedModel.task_type === "classification" || selectedModel.task_type === "regression") && (
              <Card className="playground-input-card">
                <div className="playground-section-heading">
                  <div><span className="section-overline">ONE INPUT RECORD</span><h2>Prediction features</h2></div>
                  <span>{featureForm.fields.length} required feature{featureForm.fields.length === 1 ? "" : "s"}</span>
                </div>
                <p className="playground-hint">Every feature name is required by the model schema. Leave a value blank to send it as missing; the fitted preprocessing pipeline will impute it when supported.</p>
                <form onSubmit={submitPrediction} noValidate>
                  <div className="playground-feature-grid">
                    {featureForm.fields.map((field) => field.kind === "boolean" ? (
                      <SelectField
                        key={field.name}
                        label={`${field.name} · ${field.dtype}`}
                        hint={field.hint}
                        error={fieldErrors[field.name]}
                        value={values[field.name] ?? ""}
                        disabled={predictionCurrent.state === "loading"}
                        options={[{ label: "Choose true or false", value: "" }, { label: "True", value: "true" }, { label: "False", value: "false" }]}
                        onChange={(event) => updateValue(field.name, event.currentTarget.value)}
                      />
                    ) : (
                      <TextInput
                        key={field.name}
                        label={`${field.name} · ${field.dtype}`}
                        hint={field.hint}
                        error={fieldErrors[field.name]}
                        type={field.kind === "number" ? "number" : "text"}
                        step={field.kind === "number" ? "any" : undefined}
                        maxLength={field.kind === "text" ? 4096 : undefined}
                        value={values[field.name] ?? ""}
                        disabled={predictionCurrent.state === "loading"}
                        onChange={(event) => updateValue(field.name, event.currentTarget.value)}
                      />
                    ))}
                  </div>
                  {formError && <Alert tone="error" title="Input needs attention">{formError}</Alert>}
                  {predictionCurrent.state === "cancelled" && <Alert tone="info" title="Prediction cancelled">The request was stopped. Submit again when ready.</Alert>}
                  {predictionCurrent.state === "error" && <Alert tone="error" title="Prediction failed">{predictionCurrent.error ?? "Prediction could not be completed."}</Alert>}
                  <div className="playground-actions">
                    <Button type="submit" leadingIcon={<Play size={14} aria-hidden="true" />} disabled={!canPredict || predictionCurrent.state === "loading"} loading={predictionCurrent.state === "loading"}>Predict one record</Button>
                    <Button type="button" variant="outline" leadingIcon={<RotateCcw size={14} aria-hidden="true" />} disabled={predictionCurrent.state === "loading"} onClick={resetForm}>Reset input</Button>
                  </div>
                </form>
              </Card>
            )}

            {predictionCurrent.state === "success" && predictionCurrent.result && <PlaygroundResultCard result={predictionCurrent.result} />}
          </>
        )}
      </div>
    </AppShell>
  );
}
