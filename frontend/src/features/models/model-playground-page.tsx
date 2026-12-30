"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useRef, useState } from "react";
import { currentLocale, formatNumber, formatDate as formatDateForLocale } from "../i18n/locale.ts";
import type { FormEvent } from "react";
import { ChevronLeft, ChevronRight, CircleHelp, Play, RotateCcw } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { DatasetPicker } from "@/features/datasets/dataset-picker";
import { getModelRegistryDetail, listModelRegistry } from "@/features/models/model-registry-api";
import {
  explainSinglePrediction,
  predictSingleRecord,
  type LocalExplanationContribution,
  type LocalPredictionExplanation,
} from "@/features/models/model-playground-api";
import { topLocalContributions } from "@/features/models/local-explanation-state";
import dynamic from "next/dynamic";
import { ModalitySwitch } from "@/features/image/modality-switch";
// FE-16: comparison and image panels load on demand, not with the
// playground's initial bundle.
const ModelComparisonPanel = dynamic(
  () => import("@/features/models/model-comparison-panel").then((m) => m.ModelComparisonPanel),
  { loading: () => <Skeleton /> },
);
const ImagePlaygroundPanel = dynamic(
  () => import("@/features/image/image-panels").then((m) => m.ImagePlaygroundPanel),
  { loading: () => <Skeleton /> },
);
import { BatchCsvPredictionPanel } from "@/features/models/batch-csv-prediction-panel";
import { ClusterAssignmentPanel } from "@/features/models/cluster-assignment-panel";
import { AnomalyScoringPanel } from "@/features/models/anomaly-scoring-panel";
import { DimensionalityReductionPlaygroundPanel } from "@/features/models/dimensionality-reduction-playground-panel";
import { CompositePlaygroundPanel } from "@/features/models/composite-playground-panel";
import { PredictionHistoryPanel } from "@/features/models/prediction-history-panel";
import { createPredictionHistory } from "@/features/models/prediction-history-api";
import { buildSingleHistoryInput, historyErrorCodeFrom } from "@/features/models/prediction-history-state";
import { elapsedPredictionMilliseconds, startPredictionTimer } from "@/features/models/prediction-timing";
import {
  emptyPlaygroundValues,
  formatPlaygroundResult,
  formatRegressionPrediction,
  getFeatureInputFields,
  isCurrentPlaygroundRequest,
  modelSelectionLabel,
  playgroundFailureMessage,
  PredictionSubmissionGate,
  supportsNewRowPrediction,
  validatePlaygroundInput,
  type PlaygroundResult,
} from "@/features/models/model-playground-state";
import { modelRegistryFailureMessage } from "@/features/models/model-registry-state";
import {
  featureSelectionDisplay,
  playgroundBadgeLabel,
  playgroundFeatureSelectionBadges,
  truncationNote,
} from "@/features/models/feature-selection-registry-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryDetail, ModelRegistryPage, PredictResponse, SessionListItem } from "@/types/api";
import styles from "./model-playground-page.module.css";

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
  inputRecord?: Record<string, unknown>;
  error?: string;
  elapsedMs?: number;
}

interface ExplanationState {
  state: "idle" | "loading" | "ready" | "error";
  modelId: string;
  data?: LocalPredictionExplanation;
  error?: string;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : formatDateForLocale(currentLocale(), date, { dateStyle: "medium" });
}

function formatRequestTime(elapsedMs?: number): string {
  if (elapsedMs === undefined || !Number.isFinite(elapsedMs)) return "Unavailable";
  return `${formatNumber(currentLocale(), elapsedMs, { maximumFractionDigits: 1 })} ms`;
}

function formatProbability(probability: number): string {
  return formatNumber(currentLocale(), probability, {
    style: "percent",
    maximumFractionDigits: 2,
  });
}

function PlaygroundResultCard({
  result,
  modelLabel,
  elapsedMs,
}: {
  result: PlaygroundResult;
  modelLabel: string;
  elapsedMs?: number;
}) {
  if (result.kind === "invalid") return <Alert tone="error" title="Prediction result unavailable">{result.message}</Alert>;
  const resultDetails = (
    <dl className="playground-result-meta">
      <div><dt>Model</dt><dd>{modelLabel}</dd></div>
      <div><dt>Status</dt><dd><Badge tone="green">Completed</Badge></dd></div>
      <div><dt>Request time</dt><dd>{formatRequestTime(elapsedMs)}</dd></div>
    </dl>
  );
  if (result.kind === "classification") {
    return (
      <Card className="playground-result-card" aria-live="polite">
        <span className="section-overline">CLASSIFICATION PREDICTION</span>
        <h2>{result.label}</h2>
        {resultDetails}
        {result.classProbabilities?.length ? (
          <section className="playground-class-probabilities" aria-label="Class probabilities">
            <span className="section-overline">CLASS PROBABILITIES</span>
            <ul>
              {result.classProbabilities.map((item, index) => (
                <li key={`${item.label}-${index}`}>
                  <span>{item.label}{item.predicted && <Badge tone="green">Predicted</Badge>}</span>
                  <strong>{formatProbability(item.probability)}</strong>
                </li>
              ))}
            </ul>
          </section>
        ) : <p>Class probabilities are not available from this model.</p>}
      </Card>
    );
  }
  return (
    <Card className="playground-result-card" aria-live="polite">
      <span className="section-overline">REGRESSION PREDICTION</span>
      <h2>{formatRegressionPrediction(result.value)}</h2>
      <p>Predicted numeric value</p>
      {resultDetails}
    </Card>
  );
}

function formatExplanationScore(value: number, scoreType: LocalPredictionExplanation["score_type"]): string {
  return scoreType === "class_probability"
    ? formatProbability(value)
    : formatRegressionPrediction(value);
}

function formatContribution(value: number, scoreType: LocalPredictionExplanation["score_type"]): string {
  const formatted = scoreType === "class_probability"
    ? formatNumber(currentLocale(), Math.abs(value) * 100, { maximumFractionDigits: 2 })
    : formatRegressionPrediction(Math.abs(value));
  const sign = value > 0 ? "+" : "-";
  return scoreType === "class_probability" ? `${sign}${formatted} pp` : `${sign}${formatted}`;
}

function explanationUnavailableMessage(reason: LocalPredictionExplanation["reason"]): string {
  switch (reason) {
    case "unsupported_artifact":
      return "This saved model artifact does not contain a supported fitted preprocessing pipeline.";
    case "unsupported_model":
      return "This estimator cannot provide a reliable local score for the predicted result.";
    case "unsupported_preprocessing":
      return "The fitted feature transformation does not provide safe reference values for all mapped features.";
    case "feature_limit":
      return "This model exceeds the local explanation feature or resource limit.";
    case "runtime_limit":
      return "The explanation exceeded the available time budget. Try a simpler model or fewer features.";
    case "resource_limit":
      return "The explanation exceeded a safe memory or computation limit.";
    case "invalid_output":
      return "The model returned invalid or unaligned explanation scores.";
    case "explanation_failed":
    default:
      return "A reliable local explanation could not be produced for this prediction.";
  }
}

function ContributionGroup({
  title,
  contributions,
  scoreType,
  tone,
  maxRelativeContribution,
}: {
  title: string;
  contributions: LocalExplanationContribution[];
  scoreType: LocalPredictionExplanation["score_type"];
  tone: "positive" | "negative";
  maxRelativeContribution: number;
}) {
  return (
    <section className={`playground-explanation-group playground-explanation-${tone}`} aria-label={title}>
      <h4>{title}</h4>
      {contributions.length ? (
        <ul>
          {contributions.map((item) => (
            <li key={item.feature_name}>
              <div className="playground-explanation-feature">
                <strong>{item.feature_name}</strong>
                <span>{formatContribution(item.contribution, scoreType)} · {item.relative_contribution.toFixed(1)}% of local effects</span>
              </div>
              <div
                className="playground-explanation-track"
                role="img"
                aria-label={`${item.feature_name}: ${formatContribution(item.contribution, scoreType)}, ${item.relative_contribution.toFixed(1)} percent relative contribution`}
              >
                <span style={{ width: `${Math.max(2, item.relative_contribution / maxRelativeContribution * 100)}%` }} />
              </div>
            </li>
          ))}
        </ul>
      ) : <p>No feature effects in this direction.</p>}
    </section>
  );
}

function LocalExplanationCard({ explanation }: { explanation: LocalPredictionExplanation }) {
  if (!explanation.supported || explanation.score === null || explanation.baseline_score === null || !explanation.score_type) {
    return <Alert tone="info" title="Local explanation unavailable">{explanationUnavailableMessage(explanation.reason)}</Alert>;
  }

  const { positive, negative } = topLocalContributions(explanation.contributions);
  const maxRelativeContribution = Math.max(
    1,
    ...explanation.contributions.map((item) => item.relative_contribution),
  );

  return (
    <Card className="playground-explanation-card" aria-live="polite">
      <span className="section-overline">LOCAL EXPLANATION</span>
      <h3>Why this prediction?</h3>
      <p className="playground-explanation-result">
        Explaining <strong>{String(explanation.prediction)}</strong>
        {explanation.task_type === "classification" ? " · predicted-class probability" : " · predicted value"}
        {" "}{formatExplanationScore(explanation.score, explanation.score_type)}
      </p>
      <p className="playground-explanation-baseline">
        Fitted-reference score: {formatExplanationScore(explanation.baseline_score, explanation.score_type)}
      </p>
      <div className="playground-explanation-groups">
        <ContributionGroup
          title="Pushed the score higher"
          contributions={positive}
          scoreType={explanation.score_type}
          tone="positive"
          maxRelativeContribution={maxRelativeContribution}
        />
        <ContributionGroup
          title="Pushed the score lower"
          contributions={negative}
          scoreType={explanation.score_type}
          tone="negative"
          maxRelativeContribution={maxRelativeContribution}
        />
      </div>
      {!positive.length && !negative.length && <p className="playground-explanation-baseline">No input feature shifted the score from its fitted-reference value.</p>}
      <p className="playground-explanation-note">
        Each value compares this input with that feature replaced by its fitted imputation reference while other inputs stay fixed. Effects may not add up when features interact; they describe model behavior, not causation.
      </p>
    </Card>
  );
}

export function ModelPlaygroundPage({ initialModelId = "", initialDrModelId = "", initialDrSessionId = "", initialDrMode = "transform", initialCompositeRunId = "", initialCompositeSessionId = "", selectionError = "" }: { initialModelId?: string; initialDrModelId?: string; initialDrSessionId?: string; initialDrMode?: "transform" | "inverse_transform"; initialCompositeRunId?: string; initialCompositeSessionId?: string; selectionError?: string }) {
  const { accessToken, user, logout } = useAuth();
  const [playgroundMode, setPlaygroundMode] = useState<"single" | "comparison" | "batch-csv" | "cluster-assignment" | "anomaly-scoring" | "dimensionality-reduction" | "composite" | "history" | "image">(initialCompositeRunId ? "composite" : initialDrModelId ? "dimensionality-reduction" : "single");
  const [selectedModelId, setSelectedModelId] = useState(initialModelId);
  const [selectedDataset, setSelectedDataset] = useState<SessionListItem | null>(null);
  const [modelsPage, setModelsPage] = useState(1);
  const [searchDraft, setSearchDraft] = useState("");
  const [search, setSearch] = useState("");
  const [modelsResult, setModelsResult] = useState<AsyncResult<ModelRegistryPage> | null>(null);
  const [detailResult, setDetailResult] = useState<AsyncResult<ModelRegistryDetail> | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState("");
  const [prediction, setPrediction] = useState<PredictionState>({ state: "idle", modelId: initialModelId });
  const [explanation, setExplanation] = useState<ExplanationState>({ state: "idle", modelId: initialModelId });
  const [historySaveError, setHistorySaveError] = useState("");
  const listGeneration = useRef(0);
  const detailGeneration = useRef(0);
  const predictionGeneration = useRef(0);
  const predictionController = useRef<AbortController | null>(null);
  const predictionGate = useRef(new PredictionSubmissionGate());
  const explanationGeneration = useRef(0);
  const explanationController = useRef<AbortController | null>(null);

  const selectedSessionId = selectedDataset?.id ?? null;
  const listKey = `${user?.id ?? ""}:${modelsPage}:${search}:${selectedSessionId ?? ""}`;
  const currentModelsResult = modelsResult?.key === listKey ? modelsResult : null;
  const modelPage = currentModelsResult?.state === "ready" ? currentModelsResult.data : undefined;
  const query = useMemo(() => ({
    page: modelsPage,
    pageSize: SELECTOR_PAGE_SIZE,
    search,
    sessionId: selectedSessionId ?? undefined,
    taskType: "" as const,
    modality: "tabular" as const,
    activeOnly: true,
    sortBy: "created_at" as const,
    sortOrder: "desc" as const,
  }), [modelsPage, search, selectedSessionId]);
  const detailKey = `${user?.id ?? ""}:${selectedModelId}`;
  const currentDetailResult = detailResult?.key === detailKey ? detailResult : null;
  const selectedModel = currentDetailResult?.state === "ready" ? currentDetailResult.data : undefined;
  const featureForm = selectedModel
    ? getFeatureInputFields(selectedModel.feature_schema, selectedModel.feature_metadata)
    : null;
  const fsDisplay = selectedModel ? featureSelectionDisplay(selectedModel) : null;
  const fsBadges = fsDisplay ? playgroundFeatureSelectionBadges(fsDisplay) : new Map();
  const canPredict = Boolean(
    accessToken
      && selectedModel
      && selectedModel.lifecycle_status !== "archived"
      && selectedModel.artifact_available
      && supportsNewRowPrediction(selectedModel)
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
        if (error instanceof ApiError && (error.status === 401)) {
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
        if (error instanceof ApiError && (error.status === 401)) {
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
    explanationGeneration.current += 1;
    explanationController.current?.abort();
  }, []);

  function clearExplanation(modelId = selectedModelId) {
    explanationController.current?.abort();
    explanationController.current = null;
    explanationGeneration.current += 1;
    setExplanation({ state: "idle", modelId });
  }

  function changeSelection(modelId: string) {
    predictionController.current?.abort();
    predictionController.current = null;
    predictionGate.current.release();
    predictionGeneration.current += 1;
    clearExplanation(modelId);
    setSelectedModelId(modelId);
    setValues({});
    setFieldErrors({});
    setFormError("");
    setPrediction({ state: "idle", modelId });
  }

  function updateValue(name: string, value: string) {
    clearExplanation();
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

  function clearDatasetFilter() {
    setSelectedDataset(null);
    setModelsPage(1);
  }

  function resetForm() {
    predictionController.current?.abort();
    predictionController.current = null;
    predictionGate.current.release();
    predictionGeneration.current += 1;
    clearExplanation();
    setValues(selectedModel ? emptyPlaygroundValues(selectedModel.feature_schema) : {});
    setFieldErrors({});
    setFormError("");
    setPrediction({ state: "idle", modelId: selectedModelId });
  }

  async function submitPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canPredict || !selectedModel || !accessToken || predictionGate.current.isActive()) return;
    const validation = validatePlaygroundInput(
      selectedModel.feature_schema,
      values,
      selectedModel.feature_metadata,
    );
    setFieldErrors(validation.errors);
    if (!validation.ok) {
      setFormError(validation.reason ?? "Review the highlighted feature values.");
      return;
    }

    if (!predictionGate.current.tryStart()) return;
    const requestId = ++predictionGeneration.current;
    const requestModelId = selectedModel.id;
    clearExplanation(requestModelId);
    const controller = new AbortController();
    const requestStartedAt = startPredictionTimer();
    predictionController.current = controller;
    setFormError("");
    setHistorySaveError("");
    setPrediction({ state: "loading", modelId: requestModelId });
    try {
      const response: PredictResponse = await predictSingleRecord(accessToken, requestModelId, validation.record, controller.signal);
      if (!isCurrentPlaygroundRequest(true, requestId, predictionGeneration.current, requestModelId, selectedModelId)) return;
      const formatted = formatPlaygroundResult(selectedModel, response);
      const elapsedMs = elapsedPredictionMilliseconds(requestStartedAt);
      if (formatted.kind === "invalid") {
        setPrediction({ state: "error", modelId: requestModelId, error: formatted.message });
        try {
          await createPredictionHistory(accessToken, buildSingleHistoryInput(requestModelId, Math.round(elapsedMs), null));
          setHistorySaveError("");
        } catch {
          setHistorySaveError("The prediction completed, but its history record could not be saved.");
        }
      } else {
        setPrediction({
          state: "success",
          modelId: requestModelId,
          result: formatted,
          inputRecord: validation.record,
          elapsedMs,
        });
        try {
          await createPredictionHistory(accessToken, buildSingleHistoryInput(requestModelId, Math.round(elapsedMs), formatted));
          setHistorySaveError("");
        } catch {
          setHistorySaveError("The prediction completed, but its history record could not be saved.");
        }
      }
    } catch (error: unknown) {
      if (!isCurrentPlaygroundRequest(true, requestId, predictionGeneration.current, requestModelId, selectedModelId)) return;
      if (isApiCancelled(error)) {
        setPrediction({ state: "cancelled", modelId: requestModelId });
      } else {
        setPrediction({ state: "error", modelId: requestModelId, error: playgroundFailureMessage(error) });
        if (error instanceof ApiError && error.status !== 401 && error.status !== 403) {
          const durationMs = Math.round(elapsedPredictionMilliseconds(requestStartedAt));
          try {
            await createPredictionHistory(accessToken, buildSingleHistoryInput(
              requestModelId,
              durationMs,
              null,
              historyErrorCodeFrom(error),
            ));
            setHistorySaveError("");
          } catch {
            setHistorySaveError("The failed prediction outcome could not be saved to history.");
          }
        }
      }
    } finally {
      if (predictionController.current === controller) predictionController.current = null;
      if (requestId === predictionGeneration.current) predictionGate.current.release();
    }
  }

  async function explainCurrentPrediction() {
    if (
      !accessToken
      || prediction.state !== "success"
      || !prediction.result
      || prediction.result.kind === "invalid"
      || !prediction.inputRecord
      || !selectedModel
      || prediction.modelId !== selectedModel.id
      || explanation.state === "loading"
    ) return;
    clearExplanation(prediction.modelId);
    const requestId = explanationGeneration.current;
    const controller = new AbortController();
    explanationController.current = controller;
    setExplanation({ state: "loading", modelId: prediction.modelId });
    try {
      const data = await explainSinglePrediction(
        accessToken,
        prediction.modelId,
        prediction.inputRecord,
        prediction.result.kind === "regression" ? prediction.result.value : prediction.result.label,
        controller.signal,
      );
      if (requestId === explanationGeneration.current && selectedModelId === prediction.modelId) {
        setExplanation({ state: "ready", modelId: prediction.modelId, data });
      }
    } catch (error: unknown) {
      if (requestId !== explanationGeneration.current || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) void logout();
      setExplanation({
        state: "error",
        modelId: prediction.modelId,
        error: "A reliable local explanation could not be produced. You can try again.",
      });
    } finally {
      if (explanationController.current === controller) explanationController.current = null;
    }
  }

  const options = useMemo(() => {
    const items = (modelPage?.items ?? []).filter((model) =>
      model.lifecycle_status !== "archived" && supportsNewRowPrediction(model)
    );
    const selectedFromList = items.some((model) => model.id === selectedModelId);
    const result = [{ label: "Select a model version", value: "" }];
    if (selectedModel && selectedModel.lifecycle_status !== "archived" && supportsNewRowPrediction(selectedModel) && !selectedFromList) {
      result.push({ label: modelSelectionLabel(selectedModel), value: selectedModel.id });
    }
    result.push(...items.map((model) => ({ label: modelSelectionLabel(model), value: model.id })));
    return result;
  }, [modelPage?.items, selectedModel, selectedModelId]);

  const predictionCurrent = prediction.modelId === selectedModelId ? prediction : { state: "idle" as const, modelId: selectedModelId };
  const explanationCurrent = explanation.modelId === selectedModelId
    ? explanation
    : { state: "idle" as const, modelId: selectedModelId };

  return (
    <AppShell
      title="Model Playground"
      eyebrow="INTERACTIVE PREDICTION"
      description="Run supervised predictions, compare models, assign clusters, score anomalies, or transform rows with a fitted dimensionality reduction model."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Playground" }]}
      activeItem="Playground"
      homeHref="/workspace"
    >
      <div className={`model-playground-page ${styles.page}`}>
        <ModalitySwitch
          label="Playground modality"
          includeAll={false}
          value={playgroundMode === "image" ? "image" : "tabular"}
          onChange={(modality) => setPlaygroundMode(modality === "image" ? "image" : "single")}
        />
        {playgroundMode === "image" ? (<>
          {accessToken ? <ImagePlaygroundPanel token={accessToken} /> : <Skeleton />}
          {accessToken && <PredictionHistoryPanel accessToken={accessToken} userId={user?.id ?? ""} onUnauthorized={logout} />}
        </>) : (<>
        <div className="playground-mode-switch" role="group" aria-label="Playground mode">
          <Button
            type="button"
            variant={playgroundMode === "single" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "single"}
            onClick={() => setPlaygroundMode("single")}
          >Single Prediction</Button>
          <Button
            type="button"
            variant={playgroundMode === "comparison" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "comparison"}
            onClick={() => setPlaygroundMode("comparison")}
          >Model Comparison</Button>
          <Button
            type="button"
            variant={playgroundMode === "batch-csv" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "batch-csv"}
            onClick={() => setPlaygroundMode("batch-csv")}
          >Batch CSV Prediction</Button>
          <Button
            type="button"
            variant={playgroundMode === "cluster-assignment" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "cluster-assignment"}
            onClick={() => setPlaygroundMode("cluster-assignment")}
          >Cluster Assignment</Button>
          <Button
            type="button"
            variant={playgroundMode === "anomaly-scoring" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "anomaly-scoring"}
            onClick={() => setPlaygroundMode("anomaly-scoring")}
          >Anomaly Scoring</Button>
          <Button
            type="button"
            variant={playgroundMode === "dimensionality-reduction" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "dimensionality-reduction"}
            onClick={() => setPlaygroundMode("dimensionality-reduction")}
          >Dimensionality Reduction</Button>
          <Button
            type="button"
            variant={playgroundMode === "composite" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "composite"}
            onClick={() => setPlaygroundMode("composite")}
          >Composite DR + Clustering</Button>
          <Button
            type="button"
            variant={playgroundMode === "history" ? "primary" : "outline"}
            aria-pressed={playgroundMode === "history"}
            onClick={() => setPlaygroundMode("history")}
          >History</Button>
        </div>
        {playgroundMode !== "history" && (
          <Card className="playground-dataset-filter">
            <DatasetPicker
              accessToken={accessToken ?? ""}
              value={selectedSessionId}
              selectedSession={selectedDataset}
              label="Filter model versions by dataset"
              hint="Choose a Dataset Session to narrow the model versions available in this Playground mode."
              onChange={(session) => {
                setSelectedDataset(session);
                setModelsPage(1);
              }}
            />
            {selectedSessionId && <Button type="button" variant="ghost" onClick={clearDatasetFilter}>Clear dataset filter</Button>}
          </Card>
        )}
        {historySaveError && <Alert tone="warning" title="History was not saved">{historySaveError}</Alert>}
        {playgroundMode === "single" ? <>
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
              <span>Model page {modelPage.page} of {modelPage.total_pages} · {modelPage.total.toLocaleString(intlLocale(currentLocale()))} versions</span>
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
                {selectedModel.estimator_id && <code className="playground-selected-estimator">{selectedModel.estimator_id}</code>}
              </div>
              <div className="playground-selected-model-statuses">
                <Badge tone={selectedModel.artifact_available ? "green" : "amber"}>{selectedModel.artifact_available ? "Artifact available" : "Artifact unavailable"}</Badge>
                <Badge tone={selectedModel.lifecycle_status === "production" ? "green" : selectedModel.lifecycle_status === "archived" ? "amber" : "neutral"}>
                  {selectedModel.lifecycle_status === "production" ? "Promoted" : selectedModel.lifecycle_status === "archived" ? "Archived" : "Candidate"}
                </Badge>
                <Badge tone={selectedModel.dependency_compatibility === "verified" ? "green" : selectedModel.dependency_compatibility === "incompatible" ? "red" : "amber"}>
                  {selectedModel.dependency_compatibility === "verified" ? "Dependencies verified" : selectedModel.dependency_compatibility === "incompatible" ? "Incompatible" : "Compatibility unverified"}
                </Badge>
              </div>
            </Card>

            {!selectedModel.artifact_available && <Alert tone="warning" title="Model artifact unavailable">This registered version’s artifact is missing or outside its approved storage location. Select another version or restore the artifact.</Alert>}
            {selectedModel.lifecycle_status === "archived" && <Alert tone="warning" title="Archived model version">Archived versions remain available in the registry history but cannot be used for new predictions. Restore this version first.</Alert>}
            {selectedModel.task_type !== "classification" && selectedModel.task_type !== "regression" && <Alert tone="warning" title="Unsupported task type">This model version does not have a supported classification or regression task recorded.</Alert>}
            {(selectedModel.task_type === "classification" || selectedModel.task_type === "regression") && !supportsNewRowPrediction(selectedModel) && <Alert tone="warning" title="Prediction is unavailable">This artifact does not support prediction for new rows.</Alert>}
            {featureForm && !featureForm.supported && <Alert tone="warning" title="Unsupported input schema">{featureForm.reason} Choose a model version with a supported stored feature schema.</Alert>}

            <div className="playground-single-layout">
            <div className="playground-single-input-column">
            {selectedModel.artifact_available && featureForm?.supported && (selectedModel.task_type === "classification" || selectedModel.task_type === "regression") && (
              <Card className="playground-input-card">
                <div className="playground-section-heading">
                  <div><span className="section-overline">ONE INPUT RECORD</span><h2>Prediction features</h2></div>
                  <span>{featureForm.fields.length} required feature{featureForm.fields.length === 1 ? "" : "s"}</span>
                </div>
                <p className="playground-hint">Every feature name is required by the model schema. Leave a value blank to send it as missing; the fitted preprocessing pipeline will impute it when supported.</p>
                {fsDisplay && fsBadges.size > 0 && (
                  <p className="playground-hint">
                    Feature selection: {fsDisplay.statusLabel}. Fields are marked Selected, Partially selected, or Excluded by feature selection from the recorded run; excluded original columns are still required by the schema and are dropped inside the fitted pipeline.
                    {fsDisplay.summary && truncationNote(fsDisplay.summary.selected) ? ` ${truncationNote(fsDisplay.summary.selected)}` : ""}
                    {fsDisplay.summary && truncationNote(fsDisplay.summary.excluded) ? ` ${truncationNote(fsDisplay.summary.excluded)}` : ""}
                  </p>
                )}
                <form onSubmit={submitPrediction} noValidate>
                  <div className="playground-feature-grid">
                    {featureForm.fields.map((field) => field.kind === "boolean" ? (
                      <SelectField
                        key={field.name}
                        label={`${field.name} · ${field.dtype}${fsBadges.has(field.name) ? ` · ${playgroundBadgeLabel(fsBadges.get(field.name)!)}` : ""}`}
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
                        label={`${field.name} · ${field.dtype}${fsBadges.has(field.name) ? ` · ${playgroundBadgeLabel(fsBadges.get(field.name)!)}` : ""}`}
                        hint={field.hint}
                        error={fieldErrors[field.name]}
                        type={field.kind === "number" ? "number" : "text"}
                        step={field.kind === "number" ? "any" : undefined}
                        maxLength={field.kind === "text" || field.kind === "date_text" ? 4096 : undefined}
                        value={values[field.name] ?? ""}
                        disabled={predictionCurrent.state === "loading"}
                        onChange={(event) => updateValue(field.name, event.currentTarget.value)}
                      />
                    ))}
                  </div>
                  {formError && <Alert tone="error" title="Input needs attention">{formError}</Alert>}
                  <div className="playground-actions">
                    <Button type="submit" leadingIcon={<Play size={14} aria-hidden="true" />} disabled={!canPredict || predictionCurrent.state === "loading"} loading={predictionCurrent.state === "loading"}>Predict one record</Button>
                    <Button type="button" variant="outline" leadingIcon={<RotateCcw size={14} aria-hidden="true" />} disabled={predictionCurrent.state === "loading"} onClick={resetForm}>Reset input</Button>
                  </div>
                </form>
              </Card>
            )}
            </div>
            <section className="playground-single-output-column" aria-label="Prediction output">
            {predictionCurrent.state === "success" && predictionCurrent.result && (
              <>
                <PlaygroundResultCard
                  result={predictionCurrent.result}
                  modelLabel={modelSelectionLabel(selectedModel)}
                  elapsedMs={predictionCurrent.elapsedMs}
                />
                <div className="playground-explanation-actions">
                  {(selectedModel.task_type === "regression" || selectedModel.probability_available === true) && <Button
                    type="button"
                    variant="outline"
                    onClick={() => void explainCurrentPrediction()}
                    disabled={explanationCurrent.state === "loading"}
                    loading={explanationCurrent.state === "loading"}
                  >
                    {explanationCurrent.state === "loading" ? "Explaining prediction" : "Explain This Prediction"}
                  </Button>}
                  {explanationCurrent.state === "error" && (
                    <Alert tone="warning" title="Explanation unavailable">
                      {explanationCurrent.error ?? "A reliable local explanation could not be produced."}
                    </Alert>
                  )}
                  {explanationCurrent.state === "ready" && explanationCurrent.data && (
                    <LocalExplanationCard explanation={explanationCurrent.data} />
                  )}
                </div>
              </>
            )}
            {predictionCurrent.state === "loading" && <Card className="playground-prediction-state" role="status">
              <span className="section-overline">PREDICTION</span><h3>Running this model version</h3><p>Waiting for the authenticated inference service to return a result.</p><Skeleton /><Skeleton />
            </Card>}
            {predictionCurrent.state === "error" && <Alert tone="error" title="Prediction failed">{predictionCurrent.error ?? "Prediction could not be completed."}</Alert>}
            {predictionCurrent.state === "cancelled" && <Alert tone="info" title="Prediction cancelled">The request was stopped. Submit again when ready.</Alert>}
            {predictionCurrent.state === "idle" && <Card className="playground-prediction-state">
              <span className="playground-prediction-state-icon"><CircleHelp size={18} aria-hidden="true" /></span>
              <span className="section-overline">PREDICTION OUTPUT</span>
              <h3>{canPredict ? "Your result will appear here" : "Prediction is unavailable"}</h3>
              <p>{canPredict ? "Submit the feature values to run this saved model version. Results are returned by the inference service." : "Review the compatibility and capability notices above. This version cannot currently accept a new-row prediction."}</p>
            </Card>}
            </section>
            </div>
          </>
        )}
        </> : playgroundMode === "comparison" ? (
          <ModelComparisonPanel
            accessToken={accessToken}
            userId={user?.id ?? ""}
            sessionId={selectedSessionId}
            onUnauthorized={logout}
            onHistorySaveError={setHistorySaveError}
          />
        ) : playgroundMode === "batch-csv" ? (
          <BatchCsvPredictionPanel
            accessToken={accessToken}
            userId={user?.id ?? ""}
            sessionId={selectedSessionId}
            onUnauthorized={logout}
            onHistorySaveError={setHistorySaveError}
          />
        ) : playgroundMode === "cluster-assignment" ? (
          <ClusterAssignmentPanel token={accessToken ?? ""} sessionId={selectedSessionId} onUnauthorized={logout} />
        ) : playgroundMode === "anomaly-scoring" ? (
          <AnomalyScoringPanel token={accessToken ?? ""} sessionId={selectedSessionId} onUnauthorized={logout} />
        ) : playgroundMode === "composite" ? (
          <CompositePlaygroundPanel key={selectedSessionId ?? initialCompositeSessionId}
            token={accessToken ?? ""} userId={user?.id ?? ""} sessionId={selectedSessionId ?? (initialCompositeSessionId || null)}
            initialRunId={!selectedSessionId || selectedSessionId === initialCompositeSessionId ? initialCompositeRunId : ""}
            onUnauthorized={logout} />
        ) : playgroundMode === "dimensionality-reduction" ? (
          <DimensionalityReductionPlaygroundPanel
            token={accessToken ?? ""}
            sessionId={selectedSessionId}
            initialSessionId={initialDrSessionId}
            initialArtifactId={initialDrModelId}
            initialMode={initialDrMode}
            onUnauthorized={logout}
          />
        ) : (
          <PredictionHistoryPanel
            accessToken={accessToken}
            userId={user?.id ?? ""}
            onUnauthorized={logout}
          />
        )}
        </>)}
      </div>
    </AppShell>
  );
}
