"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ChevronLeft, ChevronRight, Download, Play, RotateCcw } from "lucide-react";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { getModelRegistryDetail, listModelRegistry } from "@/features/models/model-registry-api";
import { predictCsvBatch, type BatchCsvPredictionResponse, type BatchCsvPredictionRow } from "@/features/models/batch-prediction-api";
import { createPredictionHistory } from "@/features/models/prediction-history-api";
import { buildBatchHistoryInput } from "@/features/models/prediction-history-state";
import { elapsedPredictionMilliseconds, startPredictionTimer } from "@/features/models/prediction-timing";
import { buildBatchPredictionCsv, MAX_BATCH_CSV_ROWS, parseBatchCsvFile, type BatchCsvExportRow, type ParsedBatchCsv } from "@/features/models/batch-prediction-state";
import {
  formatPlaygroundResult,
  formatRegressionPrediction,
  getFeatureInputFields,
  modelSelectionLabel,
  PredictionSubmissionGate,
  supportsNewRowPrediction,
  validatePlaygroundInput,
  type PlaygroundResult,
} from "@/features/models/model-playground-state";
import { modelRegistryFailureMessage } from "@/features/models/model-registry-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryDetail, ModelRegistryPage, PredictResponse } from "@/types/api";
import { currentLocale, formatNumber } from "../i18n/locale.ts";

const MAX_BATCH_FILE_BYTES = 200 * 1024 * 1024;
const MAX_BATCH_ROWS = MAX_BATCH_CSV_ROWS;
const PAGE_SIZE = 100;
const PREVIEW_ROWS = 10;
const RESULT_ROWS_PER_PAGE = 50;
const CELL_PREVIEW_LIMIT = 500;

type LoadingState<T> =
  | { state: "loading" }
  | { state: "ready"; data: T }
  | { state: "error"; error: string }
  | { state: "cancelled" };

type ListState = LoadingState<ModelRegistryPage> & { key?: string };
type DetailState = LoadingState<ModelRegistryDetail> & { key?: string };
type BatchPhase = "idle" | "uploading" | "processing" | "completed" | "cancelled";

interface DisplayRow {
  source: string[];
  response?: BatchCsvPredictionRow;
  result?: PlaygroundResult;
}

interface BatchCsvPredictionPanelProps {
  accessToken: string | null;
  userId: string;
  sessionId: string | null;
  onUnauthorized: () => void;
  onHistorySaveError: (message: string) => void;
}

function batchFailureMessage(error: unknown): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiError) {
    if (error.status === 404) return "This model version is no longer available to your account.";
    if (error.status === 413) return "The CSV exceeds the configured file-size or row-count limit.";
    if (error.status === 415) return "Choose a file with the .csv extension.";
    if (error.status === 422) {
      const body = error.body as { detail?: unknown } | null;
      const detail = body?.detail as { message?: unknown; missing_columns?: unknown; unexpected_columns?: unknown } | undefined;
      const missing = Array.isArray(detail?.missing_columns) ? detail.missing_columns.filter((item): item is string => typeof item === "string") : [];
      const unexpected = Array.isArray(detail?.unexpected_columns) ? detail.unexpected_columns.filter((item): item is string => typeof item === "string") : [];
      const messages = [
        missing.length ? `Missing required columns: ${missing.join(", ")}.` : "",
        unexpected.length ? `Unexpected columns: ${unexpected.join(", ")}.` : "",
      ].filter(Boolean);
      if (messages.length) return messages.join(" ");
      return typeof detail?.message === "string" ? detail.message : "The CSV headers or contents are invalid.";
    }
    if (error.status >= 500) return "The prediction service could not process this CSV. Try again later.";
  }
  return "The CSV prediction could not be completed. Check the file and try again.";
}

function formatPercent(value: number): string {
  return formatNumber(currentLocale(), value, { style: "percent", maximumFractionDigits: 2 });
}

function formatDisplayResult(result: PlaygroundResult | undefined): string {
  if (!result) return "Unavailable";
  if (result.kind === "classification") return result.label;
  if (result.kind === "regression") return formatRegressionPrediction(result.value);
  return result.message;
}

function rowProbabilitySummary(result: PlaygroundResult | undefined): string {
  if (result?.kind !== "classification" || !result.classProbabilities?.length) return "Unavailable";
  return result.classProbabilities.map((item) => `${item.label}: ${formatPercent(item.probability)}`).join(" · ");
}

function displayCell(value: string): string {
  return value.length > CELL_PREVIEW_LIMIT
    ? `${value.slice(0, CELL_PREVIEW_LIMIT)}… [display shortened; export keeps full value]`
    : value;
}

function makeExportRows(rows: DisplayRow[]): BatchCsvExportRow[] {
  return rows.map(({ response, result }) => ({
    prediction: response?.status === "success" ? formatDisplayResult(result) : "",
    classProbabilities: response?.status === "success" && result?.kind === "classification" && result.classProbabilities
      ? result.classProbabilities.map((item) => `${item.label}=${item.probability}`).join("; ")
      : "",
    status: response?.status === "success" ? "success" : response?.status === "error" ? "failed" : "not run",
    error: response?.status === "error" ? response.error ?? "Prediction failed." : "",
  }));
}

export function BatchCsvPredictionPanel({ accessToken, userId, sessionId, onUnauthorized, onHistorySaveError }: BatchCsvPredictionPanelProps) {
  const [modelsPageNumber, setModelsPageNumber] = useState(1);
  const [searchDraft, setSearchDraft] = useState("");
  const [search, setSearch] = useState("");
  const [listState, setListState] = useState<ListState | null>(null);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [detailState, setDetailState] = useState<DetailState | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [parsedCsv, setParsedCsv] = useState<ParsedBatchCsv | null>(null);
  const [fileError, setFileError] = useState("");
  const [requestError, setRequestError] = useState("");
  const [batchResult, setBatchResult] = useState<BatchCsvPredictionResponse | null>(null);
  const [phase, setPhase] = useState<BatchPhase>("idle");
  const [uploadProgress, setUploadProgress] = useState<{ loaded: number; total: number | null } | null>(null);
  const [resultsPage, setResultsPage] = useState(1);
  const listGeneration = useRef(0);
  const detailGeneration = useRef(0);
  const fileGeneration = useRef(0);
  const predictionGeneration = useRef(0);
  const predictionController = useRef<AbortController | null>(null);
  const predictionGate = useRef(new PredictionSubmissionGate());

  const listKey = `${userId}:${modelsPageNumber}:${search}:${sessionId ?? ""}`;
  const query = useMemo(() => ({
    page: modelsPageNumber,
    pageSize: PAGE_SIZE,
    search,
    sessionId: sessionId ?? undefined,
    taskType: "" as const,
    activeOnly: true,
    sortBy: "created_at" as const,
    sortOrder: "desc" as const,
  }), [modelsPageNumber, search, sessionId]);
  const currentList = listState?.key === listKey ? listState : null;
  const modelPage = currentList?.state === "ready" ? currentList.data : undefined;
  const detailKey = `${userId}:${selectedModelId}`;
  const currentDetail = detailState?.key === detailKey ? detailState : null;
  const selectedModel = currentDetail?.state === "ready" ? currentDetail.data : undefined;
  const featureForm = selectedModel
    ? getFeatureInputFields(selectedModel.feature_schema, selectedModel.feature_metadata)
    : null;

  useEffect(() => {
    if (!accessToken) return;
    const requestId = ++listGeneration.current;
    const controller = new AbortController();
    listModelRegistry(accessToken, query, controller.signal)
      .then((data) => {
        if (requestId === listGeneration.current) setListState({ key: listKey, state: "ready", data });
      })
      .catch((error: unknown) => {
        if (requestId !== listGeneration.current) return;
        if (isApiCancelled(error)) {
          setListState({ key: listKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          onUnauthorized();
          return;
        }
        setListState({ key: listKey, state: "error", error: modelRegistryFailureMessage(error) });
      });
    return () => {
      listGeneration.current += 1;
      controller.abort();
    };
  }, [accessToken, listKey, onUnauthorized, query]);

  useEffect(() => {
    if (!accessToken || !selectedModelId) return;
    const requestId = ++detailGeneration.current;
    const controller = new AbortController();
    getModelRegistryDetail(accessToken, selectedModelId, controller.signal)
      .then((data) => {
        if (requestId === detailGeneration.current) setDetailState({ key: detailKey, state: "ready", data });
      })
      .catch((error: unknown) => {
        if (requestId !== detailGeneration.current) return;
        if (isApiCancelled(error)) {
          setDetailState({ key: detailKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          onUnauthorized();
          return;
        }
        setDetailState({ key: detailKey, state: "error", error: modelRegistryFailureMessage(error, { detail: true }) });
      });
    return () => {
      detailGeneration.current += 1;
      controller.abort();
    };
  }, [accessToken, detailKey, onUnauthorized, selectedModelId]);

  useEffect(() => () => {
    fileGeneration.current += 1;
    predictionGeneration.current += 1;
    predictionController.current?.abort();
    predictionGate.current.release();
  }, []);

  const cancelActivePrediction = () => {
    predictionGeneration.current += 1;
    predictionController.current?.abort();
    predictionController.current = null;
    predictionGate.current.release();
  };

  const missingColumns = parsedCsv && selectedModel
    ? Object.keys(selectedModel.feature_schema).filter((name) => !parsedCsv.columns.includes(name))
    : [];
  const unexpectedColumns = parsedCsv && selectedModel
    ? parsedCsv.columns.filter((name) => !(name in selectedModel.feature_schema))
    : [];
  const rowInputErrors = useMemo(() => {
    if (!parsedCsv || !selectedModel || missingColumns.length > 0 || !featureForm?.supported) return [];
    return parsedCsv.rows.map((row, index) => {
      if (parsedCsv.rowErrors[index]) return parsedCsv.rowErrors[index];
      const values = Object.fromEntries(Object.keys(selectedModel.feature_schema).map((name) => {
        const columnIndex = parsedCsv.columns.indexOf(name);
        return [name, columnIndex >= 0 ? row[columnIndex] ?? "" : ""];
      }));
      const validation = validatePlaygroundInput(
        selectedModel.feature_schema,
        values,
        selectedModel.feature_metadata,
      );
      return validation.ok ? "" : Object.values(validation.errors).join(" ") || validation.reason || "Invalid feature value.";
    });
  }, [featureForm?.supported, missingColumns.length, parsedCsv, selectedModel]);

  const displayRows = useMemo<DisplayRow[]>(() => {
    if (!parsedCsv || !batchResult) return [];
    const responseByRow = new Map(batchResult.rows.map((row) => [row.row_number, row]));
    return parsedCsv.rows.map((source, index) => {
      const response = responseByRow.get(index + 1);
      let result: PlaygroundResult | undefined;
      if (response?.status === "success" && selectedModel && response.prediction !== null) {
        const predictionResponse: PredictResponse = {
          predictions: [response.prediction],
          probabilities: response.probabilities ? [response.probabilities] : null,
          class_labels: batchResult.class_labels,
          model_version_id: selectedModel.id,
          model_name: selectedModel.model_name ?? "Registered model",
        };
        result = formatPlaygroundResult(selectedModel, predictionResponse);
      }
      return { source, response, result };
    });
  }, [batchResult, parsedCsv, selectedModel]);

  const canPredict = Boolean(
    accessToken
    && selectedModel
    && selectedModel.lifecycle_status !== "archived"
    && selectedModel.artifact_available
    && supportsNewRowPrediction(selectedModel)
    && (selectedModel.task_type === "classification" || selectedModel.task_type === "regression")
    && featureForm?.supported
    && parsedCsv?.rows.length
    && parsedCsv.rows.length <= MAX_BATCH_ROWS
    && file
    && file.size <= MAX_BATCH_FILE_BYTES
    && missingColumns.length === 0
    && phase !== "uploading"
    && phase !== "processing"
  );

  const resultPageCount = Math.max(1, Math.ceil(displayRows.length / RESULT_ROWS_PER_PAGE));
  const pageRows = displayRows.slice((resultsPage - 1) * RESULT_ROWS_PER_PAGE, resultsPage * RESULT_ROWS_PER_PAGE);

  const handleFile = async (nextFile: File | null) => {
    cancelActivePrediction();
    const requestId = ++fileGeneration.current;
    setFile(nextFile);
    setParsedCsv(null);
    setFileError("");
    setRequestError("");
    setBatchResult(null);
    setUploadProgress(null);
    setResultsPage(1);
    setPhase("idle");
    if (!nextFile) return;
    if (!nextFile.name.toLowerCase().endsWith(".csv")) {
      setFileError("Choose a CSV file with the .csv extension.");
      return;
    }
    if (nextFile.size > MAX_BATCH_FILE_BYTES) {
      setFileError("This file exceeds the 200 MB Playground batch limit.");
      return;
    }
    try {
      const parsed = await parseBatchCsvFile(nextFile);
      if (requestId !== fileGeneration.current) return;
      if (parsed.rows.length > MAX_BATCH_ROWS) {
        setFileError(`The CSV contains more than ${MAX_BATCH_ROWS.toLocaleString(intlLocale(currentLocale()))} rows.`);
        return;
      }
      setParsedCsv(parsed);
    } catch (error: unknown) {
      if (requestId !== fileGeneration.current) return;
      setFileError(error instanceof Error ? error.message : "The CSV could not be read.");
    }
  };

  const handleModelChange = (modelId: string) => {
    cancelActivePrediction();
    setSelectedModelId(modelId);
    setBatchResult(null);
    setRequestError("");
    setPhase("idle");
    setUploadProgress(null);
    setResultsPage(1);
  };

  const handleSearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSearch(searchDraft.trim());
    setModelsPageNumber(1);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canPredict || !file || !selectedModel || !accessToken || predictionGate.current.isActive()) return;
    if (!predictionGate.current.tryStart()) return;
    const requestId = ++predictionGeneration.current;
    const modelId = selectedModel.id;
    const controller = new AbortController();
    const requestStartedAt = startPredictionTimer();
    predictionController.current = controller;
    setRequestError("");
    onHistorySaveError("");
    setBatchResult(null);
    setUploadProgress({ loaded: 0, total: file.size });
    setPhase("uploading");
    try {
      const response = await predictCsvBatch(
        accessToken,
        modelId,
        file,
        controller.signal,
        (progress) => {
          if (requestId !== predictionGeneration.current) return;
          setUploadProgress(progress);
          if (progress.total !== null && progress.loaded >= progress.total) setPhase("processing");
        },
      );
      if (requestId !== predictionGeneration.current || modelId !== selectedModel.id) return;
      if (response.model_version_id !== modelId || response.total_rows !== parsedCsv?.rows.length) {
        throw new Error("The batch response did not match the selected file and model.");
      }
      const durationMs = Math.round(elapsedPredictionMilliseconds(requestStartedAt));
      try {
        await createPredictionHistory(accessToken, buildBatchHistoryInput(
          modelId,
          durationMs,
          {
            total_rows: response.total_rows,
            successful_rows: response.successful_rows,
            failed_rows: response.failed_rows,
          },
        ));
        onHistorySaveError("");
      } catch {
        onHistorySaveError("The batch completed, but its summary could not be saved to history.");
      }
      setBatchResult(response);
      setResultsPage(1);
      setPhase("completed");
    } catch (error: unknown) {
      if (requestId !== predictionGeneration.current) return;
      if (isApiCancelled(error)) {
        setPhase("cancelled");
      } else {
        if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
        setRequestError(batchFailureMessage(error));
        setPhase("idle");
      }
    } finally {
      if (predictionController.current === controller) predictionController.current = null;
      if (requestId === predictionGeneration.current) predictionGate.current.release();
    }
  };

  const cancelRun = () => {
    if (phase !== "uploading" && phase !== "processing") return;
    cancelActivePrediction();
    setPhase("cancelled");
    setRequestError("");
  };

  const downloadResults = () => {
    if (!parsedCsv || !batchResult) return;
    const csv = buildBatchPredictionCsv(parsedCsv.columns, parsedCsv.rows, makeExportRows(displayRows));
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${file?.name.replace(/\.csv$/i, "") || "batch-predictions"}-predictions.csv`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const options = useMemo(() => {
    const items = (modelPage?.items ?? []).filter((model) =>
      model.lifecycle_status !== "archived" && supportsNewRowPrediction(model)
    );
    const selectedInPage = items.some((model) => model.id === selectedModelId);
    const result = [{ label: "Select a registered model version", value: "" }];
    if (selectedModel && selectedModel.lifecycle_status !== "archived" && supportsNewRowPrediction(selectedModel) && !selectedInPage) {
      result.push({ label: modelSelectionLabel(selectedModel), value: selectedModel.id });
    }
    result.push(...items.map((model) => ({ label: modelSelectionLabel(model), value: model.id })));
    return result;
  }, [modelPage?.items, selectedModel, selectedModelId]);

  const previewColumns = parsedCsv?.columns ?? [];
  const previewRows = parsedCsv?.rows.slice(0, PREVIEW_ROWS) ?? [];
  const invalidInputRows = rowInputErrors.filter(Boolean).length;

  return (
    <div className="playground-batch">
      <Card className="playground-batch-card">
        <form className="playground-model-search" onSubmit={handleSearch}>
          <TextInput
            label="Find a model version"
            type="search"
            maxLength={100}
            value={searchDraft}
            onChange={(event) => setSearchDraft(event.currentTarget.value)}
            placeholder="Model, experiment, or dataset"
          />
          <Button type="submit">Search</Button>
        </form>
        <SelectField
          label="Registered model version"
          value={selectedModelId}
          options={options}
          onChange={(event) => handleModelChange(event.currentTarget.value)}
          disabled={currentList?.state === "error"}
        />
        {currentList?.state === "error" && <Alert tone="error" title="Model list unavailable">{currentList.error}</Alert>}
        {currentList?.state === "cancelled" && <Alert tone="info" title="Model list request cancelled">Search again to continue.</Alert>}
        {!currentList && <div className="playground-loading" role="status" aria-label="Loading registered models"><Skeleton /><Skeleton /></div>}
        {modelPage?.total === 0 && <p className="playground-hint">No registered model versions match this search.</p>}
        {modelPage && modelPage.total_pages > 1 && (
          <div className="playground-model-pagination">
            <span>Model page {modelPage.page} of {modelPage.total_pages} · {modelPage.total.toLocaleString(intlLocale(currentLocale()))} versions</span>
            <div>
              <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={modelPage.page <= 1} onClick={() => setModelsPageNumber((page) => Math.max(1, page - 1))}>Previous</Button>
              <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={!modelPage.has_more} onClick={() => setModelsPageNumber((page) => Math.min(modelPage.total_pages, page + 1))}>Next</Button>
            </div>
          </div>
        )}
      </Card>

      {selectedModelId && currentDetail?.state === "error" && <Alert tone="error" title="Model version unavailable">{currentDetail.error}</Alert>}
      {selectedModelId && currentDetail?.state === "cancelled" && <Alert tone="info" title="Model details request cancelled">Select the version again to reload its schema.</Alert>}
      {selectedModelId && !currentDetail && <div className="playground-loading" role="status" aria-label="Loading model schema"><Skeleton /><Skeleton /></div>}
      {selectedModel && (
        <Card className="playground-batch-card">
          <div className="playground-section-heading">
            <div><span className="section-overline">BATCH CSV PREDICTION</span><h2>{modelSelectionLabel(selectedModel)}</h2></div>
            <Badge tone={selectedModel.artifact_available ? "green" : "amber"}>{selectedModel.artifact_available ? "Artifact available" : "Artifact unavailable"}</Badge>
          </div>
          {selectedModel.lifecycle_status === "archived" && <Alert tone="warning" title="Archived model version">Archived versions remain available in the registry history but cannot be used for new predictions. Restore this version first.</Alert>}
          <p className="playground-hint">Upload a prediction input file. It is validated and used only for this operation; it is not added to Datasets or used for training.</p>
          {!selectedModel.artifact_available && <Alert tone="warning" title="Model artifact unavailable">Choose a model version with an available registered artifact.</Alert>}
          {selectedModel.task_type !== "classification" && selectedModel.task_type !== "regression" && <Alert tone="warning" title="Unsupported task type">This model version does not have a supported prediction task.</Alert>}
          {(selectedModel.task_type === "classification" || selectedModel.task_type === "regression") && !supportsNewRowPrediction(selectedModel) && <Alert tone="warning" title="Prediction is unavailable">This artifact does not support prediction for new rows.</Alert>}
          {featureForm && !featureForm.supported && <Alert tone="warning" title="Unsupported input schema">{featureForm.reason}</Alert>}
          <label className="playground-batch-file-field">
            <span className="field-label">CSV file</span>
            <input
              className="input"
              type="file"
              accept=".csv,text/csv"
              disabled={!supportsNewRowPrediction(selectedModel) || phase === "uploading" || phase === "processing"}
              onChange={(event) => {
                const nextFile = event.currentTarget.files?.[0] ?? null;
                event.currentTarget.value = "";
                void handleFile(nextFile);
              }}
            />
            <span className="field-hint">Maximum 200 MB and 10,000 data rows. Required columns must match the selected model schema.</span>
          </label>
          {file && <p className="playground-hint">Selected: {file.name} · {(file.size / (1024 * 1024)).toFixed(2)} MB</p>}
          {fileError && <Alert tone="error" title="CSV could not be loaded">{fileError}</Alert>}
          {parsedCsv && parsedCsv.rows.length === 0 && <Alert tone="warning" title="No prediction rows">The CSV contains a header but no data rows.</Alert>}
          {parsedCsv && missingColumns.length > 0 && (
            <Alert tone="error" title="Required feature columns are missing">{missingColumns.join(", ")}</Alert>
          )}
          {parsedCsv && unexpectedColumns.length > 0 && (
            <Alert tone="warning" title="Extra columns will be ignored for inference">They remain in the preview and exported CSV: {unexpectedColumns.join(", ")}</Alert>
          )}
          {parsedCsv && invalidInputRows > 0 && (
            <Alert tone="warning" title={`${invalidInputRows.toLocaleString(intlLocale(currentLocale()))} row${invalidInputRows === 1 ? "" : "s"} need correction`}>Invalid rows will receive row-level errors; other valid rows will still be predicted.</Alert>
          )}

          {parsedCsv && (
            <section className="playground-batch-preview" aria-label="CSV preview">
              <div className="playground-section-heading">
                <div><span className="section-overline">INPUT PREVIEW</span><h3>{parsedCsv.rows.length.toLocaleString(intlLocale(currentLocale()))} data rows</h3></div>
                <span>Showing first {Math.min(PREVIEW_ROWS, parsedCsv.rows.length).toLocaleString(intlLocale(currentLocale()))} rows</span>
              </div>
              <div className="playground-batch-table-wrap">
                <table className="playground-batch-table">
                  <thead><tr><th scope="col">Row</th>{previewColumns.map((column, index) => <th scope="col" key={`${column}-${index}`}>{column}</th>)}<th scope="col">Input validation</th></tr></thead>
                  <tbody>
                    {previewRows.map((row, index) => (
                      <tr key={index}>
                        <th scope="row">{index + 1}</th>
                        {previewColumns.map((column, cellIndex) => <td key={`${column}-${cellIndex}`} data-label={column}>{displayCell(row[cellIndex] ?? "")}</td>)}
                        <td data-label="Input validation">{rowInputErrors[index] ? <span className="playground-batch-invalid-cell">{rowInputErrors[index]}</span> : "Ready"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {requestError && <Alert tone="error" title="Batch prediction failed">{requestError}</Alert>}
          {phase === "cancelled" && <Alert tone="info" title="Batch prediction cancelled">No partial batch response was returned. You can submit the file again.</Alert>}
          {(phase === "uploading" || phase === "processing") && (
            <div className="playground-batch-progress" role="status" aria-live="polite">
              <span>{phase === "uploading" ? "Uploading CSV" : "Processing rows with the saved model pipeline"}</span>
              {phase === "uploading" && uploadProgress?.total !== null && uploadProgress?.total !== undefined && (
                <progress max={uploadProgress.total} value={uploadProgress.loaded} aria-label="CSV upload progress" />
              )}
              {phase === "processing" && <span className="playground-hint">The API processes the submitted records in bounded prediction batches.</span>}
            </div>
          )}
          <form onSubmit={handleSubmit}>
            <div className="playground-actions">
              <Button type="submit" leadingIcon={<Play size={14} aria-hidden="true" />} disabled={!canPredict} loading={phase === "uploading" || phase === "processing"}>Predict CSV rows</Button>
              {(phase === "uploading" || phase === "processing") && <Button type="button" variant="outline" onClick={cancelRun}>Cancel</Button>}
              <Button type="button" variant="outline" leadingIcon={<RotateCcw size={14} aria-hidden="true" />} disabled={phase === "uploading" || phase === "processing"} onClick={() => { void handleFile(null); }}>Clear file</Button>
            </div>
          </form>
        </Card>
      )}

      {batchResult && parsedCsv && (
        <Card className="playground-batch-results">
          <div className="playground-section-heading">
            <div><span className="section-overline">BATCH RESULTS</span><h2>Row predictions</h2></div>
            <Button type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={downloadResults}>Download results CSV</Button>
          </div>
          <div className="playground-batch-summary" aria-label="Prediction totals">
            <div><span>Total rows</span><strong>{batchResult.total_rows.toLocaleString(intlLocale(currentLocale()))}</strong></div>
            <div><span>Successful</span><strong>{batchResult.successful_rows.toLocaleString(intlLocale(currentLocale()))}</strong></div>
            <div><span>Failed</span><strong>{batchResult.failed_rows.toLocaleString(intlLocale(currentLocale()))}</strong></div>
          </div>
          {batchResult.ignored_columns.length > 0 && <Alert tone="info" title="Extra columns were preserved and ignored for inference">{batchResult.ignored_columns.join(", ")}</Alert>}
          <div className="playground-batch-table-wrap">
            <table className="playground-batch-table">
              <thead><tr><th scope="col">Row</th>{parsedCsv.columns.map((column, index) => <th scope="col" key={`${column}-${index}`}>{column}</th>)}<th scope="col">Prediction</th><th scope="col">Class probabilities</th><th scope="col">Status</th><th scope="col">Error</th></tr></thead>
              <tbody>
                {pageRows.map(({ source, response, result }, pageIndex) => {
                  const rowNumber = (resultsPage - 1) * RESULT_ROWS_PER_PAGE + pageIndex + 1;
                  return (
                    <tr key={rowNumber}>
                      <th scope="row">{rowNumber}</th>
                      {parsedCsv.columns.map((column, index) => <td key={`${column}-${index}`} data-label={column}>{displayCell(source[index] ?? "")}</td>)}
                      <td data-label="Prediction">{response?.status === "success" ? formatDisplayResult(result) : ""}</td>
                      <td data-label="Class probabilities">{response?.status === "success" ? rowProbabilitySummary(result) : "Unavailable"}</td>
                      <td data-label="Status"><Badge tone={response?.status === "success" ? "green" : "amber"}>{response?.status === "success" ? "Success" : "Failed"}</Badge></td>
                      <td data-label="Error">{response?.status === "error" ? response.error : ""}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {resultPageCount > 1 && (
            <div className="playground-model-pagination">
              <span>Rows {(resultsPage - 1) * RESULT_ROWS_PER_PAGE + 1}–{Math.min(resultsPage * RESULT_ROWS_PER_PAGE, displayRows.length)} of {displayRows.length.toLocaleString(intlLocale(currentLocale()))}</span>
              <div>
                <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={resultsPage <= 1} onClick={() => setResultsPage((page) => Math.max(1, page - 1))}>Previous</Button>
                <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={resultsPage >= resultPageCount} onClick={() => setResultsPage((page) => Math.min(resultPageCount, page + 1))}>Next</Button>
              </div>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
