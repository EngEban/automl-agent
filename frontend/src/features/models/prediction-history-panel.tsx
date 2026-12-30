"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Eye, Trash2 } from "lucide-react";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import {
  deletePredictionHistory,
  getPredictionHistoryDetail,
  listPredictionHistory,
  listPredictionHistoryModelVersions,
  type PredictionHistoryDetail,
  type PredictionHistoryErrorCode,
  type PredictionHistoryItem,
  type PredictionHistoryModelFilterPage,
  type PredictionHistoryOperationType,
  type PredictionHistoryPage,
} from "@/features/models/prediction-history-api";
import {
  historyErrorMessage,
  historyOperationLabel,
  historyStatusLabel,
} from "@/features/models/prediction-history-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { currentLocale, formatNumber, formatDate } from "../i18n/locale.ts";

const HISTORY_PAGE_SIZE = 20;

type LoadState<T> =
  | { state: "loading" }
  | { state: "ready"; data: T }
  | { state: "error"; message: string };

interface PredictionHistoryPanelProps {
  accessToken: string | null;
  userId: string;
  onUnauthorized: () => void;
}

function modelLabel(model: { model_name: string; model_version: number }): string {
  return `${model.model_name} · v${model.model_version}`;
}

function displayScalar(value: string | number | boolean): string {
  if (typeof value === "number") return Object.is(value, -0) ? "-0" : value.toString();
  return String(value);
}

function formatTimestamp(value: string): string {
  const timestamp = new Date(value);
  return Number.isNaN(timestamp.getTime())
    ? "Date unavailable"
    : formatDate(currentLocale(), timestamp, { dateStyle: "medium", timeStyle: "short" });
}

function formatDuration(value: number | null | undefined): string {
  return value === null || value === undefined
    ? "Unavailable"
    : `${formatNumber(currentLocale(), value, { maximumFractionDigits: 1 })} ms`;
}

function statusTone(status: string): "green" | "amber" | "red" | "neutral" {
  if (status === "success") return "green";
  if (status === "failed") return "red";
  if (status === "partial" || status === "cancelled") return "amber";
  return "neutral";
}

function safeLoadMessage(error: unknown): string {
  if (error instanceof ApiError && error.status === 404) return "This history record is no longer available.";
  return "Prediction history could not be loaded. Try again.";
}

function HistoryResult({ detail }: { detail: PredictionHistoryDetail }) {
  return (
    <div className="playground-history-detail">
      <dl className="playground-history-meta">
        <div><dt>Operation reference</dt><dd>{detail.id}</dd></div>
        <div><dt>Executed</dt><dd>{formatTimestamp(detail.created_at)}</dd></div>
        <div><dt>Request time</dt><dd>{formatDuration(detail.duration_ms)}</dd></div>
      </dl>
      {detail.batch_summary && (
        <div className="playground-history-summary" aria-label="Batch prediction summary">
          <div><span>Total rows</span><strong>{detail.batch_summary.total_rows.toLocaleString(intlLocale(currentLocale()))}</strong></div>
          <div><span>Successful</span><strong>{detail.batch_summary.successful_rows.toLocaleString(intlLocale(currentLocale()))}</strong></div>
          <div><span>Failed</span><strong>{detail.batch_summary.failed_rows.toLocaleString(intlLocale(currentLocale()))}</strong></div>
          <p>Uploaded CSV contents and row inputs are not retained in history.</p>
        </div>
      )}
      <div className="playground-history-model-results">
        {detail.models.map((model) => (
          <section className="playground-history-model" key={`${detail.id}-${model.model_version_id}`}>
            <div className="playground-section-heading">
              <div>
                <span className="section-overline">MODEL VERSION</span>
                <h4>{modelLabel(model)}</h4>
                <code>{model.model_version_id}</code>
              </div>
              <Badge tone={statusTone(model.status)}>{historyStatusLabel(model.status)}</Badge>
            </div>
            <p className="playground-hint">Model request time: {formatDuration(model.duration_ms)}</p>
            {model.result && (
              <div className="playground-history-prediction">
                <span>Prediction</span>
                <strong>{displayScalar(model.result.prediction)}</strong>
                {model.result.class_labels && model.result.probabilities && (
                  <ul aria-label="Saved class probabilities">
                    {model.result.class_labels.map((label, index) => (
                      <li key={`${typeof label}:${String(label)}:${index}`}>
                        <span>{displayScalar(label)}</span>
                        <strong>{formatNumber(currentLocale(), model.result!.probabilities![index], { style: "percent", maximumFractionDigits: 2 })}</strong>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
            {model.error_code && (
              <Alert tone="warning" title="Prediction did not complete">
                {historyErrorMessage(model.error_code as PredictionHistoryErrorCode)}
              </Alert>
            )}
            {detail.operation_type === "batch" && !model.error_code && (
              <p className="playground-hint">History stores the batch summary, not CSV contents or individual input rows.</p>
            )}
          </section>
        ))}
      </div>
    </div>
  );
}

export function PredictionHistoryPanel({ accessToken, userId, onUnauthorized }: PredictionHistoryPanelProps) {
  const [page, setPage] = useState(1);
  const [operationType, setOperationType] = useState<PredictionHistoryOperationType | "">("");
  const [modelVersionId, setModelVersionId] = useState("");
  const [modelFilterPage, setModelFilterPage] = useState(1);
  const [listState, setListState] = useState<LoadState<PredictionHistoryPage> | null>(null);
  const [modelState, setModelState] = useState<LoadState<PredictionHistoryModelFilterPage> | null>(null);
  const [expandedId, setExpandedId] = useState("");
  const [detailStates, setDetailStates] = useState<Record<string, LoadState<PredictionHistoryDetail>>>({});
  const [confirmDeleteId, setConfirmDeleteId] = useState("");
  const [deletingId, setDeletingId] = useState("");
  const [actionError, setActionError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const listGeneration = useRef(0);
  const modelGeneration = useRef(0);
  const detailGeneration = useRef(0);

  const listKey = `${userId}:${page}:${operationType}:${modelVersionId}:${refresh}`;
  const modelKey = `${userId}:${modelFilterPage}`;
  const currentList = listState?.state === "ready" ? listState.data : undefined;
  const currentModelPage = modelState?.state === "ready" ? modelState.data : undefined;

  useEffect(() => {
    if (!accessToken) return;
    const requestId = ++listGeneration.current;
    const controller = new AbortController();
    setListState({ state: "loading" });
    listPredictionHistory(accessToken, {
      page,
      pageSize: HISTORY_PAGE_SIZE,
      operationType,
      modelVersionId,
    }, controller.signal)
      .then((data) => {
        if (requestId === listGeneration.current) setListState({ state: "ready", data });
      })
      .catch((error: unknown) => {
        if (requestId !== listGeneration.current || isApiCancelled(error)) return;
        if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
        setListState({ state: "error", message: safeLoadMessage(error) });
      });
    return () => {
      listGeneration.current += 1;
      controller.abort();
    };
  }, [accessToken, listKey, onUnauthorized, operationType, modelVersionId, page]);

  useEffect(() => {
    if (!accessToken) return;
    const requestId = ++modelGeneration.current;
    const controller = new AbortController();
    setModelState({ state: "loading" });
    listPredictionHistoryModelVersions(accessToken, modelFilterPage, controller.signal)
      .then((data) => {
        if (requestId === modelGeneration.current) setModelState({ state: "ready", data });
      })
      .catch((error: unknown) => {
        if (requestId !== modelGeneration.current || isApiCancelled(error)) return;
        if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
        setModelState({ state: "error", message: safeLoadMessage(error) });
      });
    return () => {
      modelGeneration.current += 1;
      controller.abort();
    };
  }, [accessToken, modelKey, onUnauthorized, modelFilterPage]);

  const modelOptions = useMemo(() => {
    const items = currentModelPage?.items ?? [];
    const options = [{ label: "All model versions", value: "" }];
    if (modelVersionId && !items.some((item) => item.model_version_id === modelVersionId)) {
      const retained = Object.values(detailStates)
        .flatMap((state) => state.state === "ready" ? state.data.models : [])
        .find((model) => model.model_version_id === modelVersionId);
      options.push({
        label: retained ? modelLabel(retained) : `Selected version · ${modelVersionId}`,
        value: modelVersionId,
      });
    }
    options.push(...items.map((item) => ({
      label: modelLabel({ model_name: item.model_name, model_version: item.model_version }),
      value: item.model_version_id,
    })));
    return options;
  }, [currentModelPage?.items, detailStates, modelVersionId]);

  const loadDetail = async (item: PredictionHistoryItem) => {
    if (!accessToken) return;
    if (expandedId === item.id) {
      setExpandedId("");
      return;
    }
    setExpandedId(item.id);
    const cached = detailStates[item.id];
    if (cached?.state === "ready") return;
    const requestId = ++detailGeneration.current;
    const controller = new AbortController();
    setDetailStates((current) => ({ ...current, [item.id]: { state: "loading" } }));
    try {
      const detail = await getPredictionHistoryDetail(accessToken, item.id, controller.signal);
      if (requestId === detailGeneration.current) {
        setDetailStates((current) => ({ ...current, [item.id]: { state: "ready", data: detail } }));
      }
    } catch (error: unknown) {
      if (requestId !== detailGeneration.current || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
      setDetailStates((current) => ({ ...current, [item.id]: { state: "error", message: safeLoadMessage(error) } }));
    }
  };

  const deleteItem = async (historyId: string) => {
    if (!accessToken || deletingId) return;
    setDeletingId(historyId);
    setActionError("");
    try {
      await deletePredictionHistory(accessToken, historyId);
      if (expandedId === historyId) setExpandedId("");
      setDetailStates((current) => {
        const next = { ...current };
        delete next[historyId];
        return next;
      });
      setConfirmDeleteId("");
      setRefresh((value) => value + 1);
    } catch (error: unknown) {
      if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
      setActionError("This prediction history record could not be deleted. Refresh and try again.");
    } finally {
      setDeletingId("");
    }
  };

  return (
    <div className="playground-history">
      <Card className="playground-history-card">
        <div className="playground-section-heading">
          <div><span className="section-overline">PLAYGROUND HISTORY</span><h2>Prediction operations</h2></div>
          <span>{currentList ? `${currentList.total.toLocaleString(intlLocale(currentLocale()))} records` : "Loading"}</span>
        </div>
        <p className="playground-hint">History keeps prediction outputs and operation metadata. Feature inputs, credentials, and uploaded CSV contents are not saved.</p>
        <div className="playground-history-filters">
          <SelectField
            label="Operation type"
            value={operationType}
            options={[
              { label: "All operation types", value: "" },
              { label: "Single Prediction", value: "single" },
              { label: "Model Comparison", value: "comparison" },
              { label: "Batch CSV Prediction", value: "batch" },
            ]}
            onChange={(event) => { setOperationType(event.currentTarget.value as PredictionHistoryOperationType | ""); setPage(1); }}
          />
          <SelectField
            label="Model Version"
            value={modelVersionId}
            options={modelOptions}
            onChange={(event) => { setModelVersionId(event.currentTarget.value); setPage(1); }}
            disabled={modelState?.state === "error"}
          />
        </div>
        {modelState?.state === "error" && <Alert tone="warning" title="Model filters unavailable">{modelState.message}</Alert>}
        {currentModelPage && currentModelPage.total_pages > 1 && (
          <div className="playground-model-pagination">
            <span>Model filter options page {currentModelPage.page} of {currentModelPage.total_pages}</span>
            <div>
              <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={!currentModelPage.has_previous} onClick={() => setModelFilterPage((value) => Math.max(1, value - 1))}>Previous versions</Button>
              <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={!currentModelPage.has_next} onClick={() => setModelFilterPage((value) => Math.min(currentModelPage.total_pages, value + 1))}>More versions</Button>
            </div>
          </div>
        )}
      </Card>

      {actionError && <Alert tone="error" title="History action failed">{actionError}</Alert>}
      {listState?.state === "loading" && <div className="playground-loading" role="status" aria-label="Loading prediction history"><Skeleton /><Skeleton /></div>}
      {listState?.state === "error" && <Alert tone="error" title="History unavailable">{listState.message}</Alert>}
      {currentList?.items.length === 0 && (
        <Card className="playground-history-card"><div className="playground-history-empty"><h3>No prediction history yet</h3><p>Completed Single, Comparison, and Batch operations will appear here.</p></div></Card>
      )}
      {currentList?.items.map((item) => {
        const detailState = detailStates[item.id];
        return <Card className="playground-history-operation" key={item.id}>
          <div className="playground-section-heading">
            <div>
              <span className="section-overline">{historyOperationLabel(item.operation_type)}</span>
              <h3>{item.models.map(modelLabel).join(" · ")}</h3>
              <p>{formatTimestamp(item.created_at)} · {formatDuration(item.duration_ms)}</p>
            </div>
            <Badge tone={statusTone(item.status)}>{historyStatusLabel(item.status)}</Badge>
          </div>
          {item.batch_summary && (
            <div className="playground-history-inline-summary">
              <span>{item.batch_summary.total_rows.toLocaleString(intlLocale(currentLocale()))} rows</span>
              <span>{item.batch_summary.successful_rows.toLocaleString(intlLocale(currentLocale()))} successful</span>
              <span>{item.batch_summary.failed_rows.toLocaleString(intlLocale(currentLocale()))} failed</span>
            </div>
          )}
          <div className="playground-actions">
            <Button type="button" variant="outline" leadingIcon={<Eye size={14} aria-hidden="true" />} onClick={() => { void loadDetail(item); }}>
              {expandedId === item.id ? "Hide details" : "View details"}
            </Button>
            {confirmDeleteId === item.id ? (
              <>
                <Button type="button" variant="outline" disabled={deletingId === item.id} onClick={() => { void deleteItem(item.id); }}>
                  {deletingId === item.id ? "Deleting…" : "Confirm delete"}
                </Button>
                <Button type="button" variant="outline" disabled={deletingId === item.id} onClick={() => setConfirmDeleteId("")}>Keep record</Button>
              </>
            ) : (
              <Button type="button" variant="outline" leadingIcon={<Trash2 size={14} aria-hidden="true" />} disabled={Boolean(deletingId)} onClick={() => setConfirmDeleteId(item.id)}>Delete</Button>
            )}
          </div>
          {expandedId === item.id && detailState?.state === "loading" && <div role="status" className="playground-loading"><Skeleton /><Skeleton /></div>}
          {expandedId === item.id && detailState?.state === "error" && <Alert tone="error" title="Details unavailable">{detailState.message}</Alert>}
          {expandedId === item.id && detailState?.state === "ready" && <HistoryResult detail={detailState.data} />}
        </Card>;
      })}
      {currentList && currentList.total_pages > 1 && (
        <div className="playground-model-pagination">
          <span>Page {currentList.page} of {currentList.total_pages}</span>
          <div>
            <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={!currentList.has_previous} onClick={() => setPage((value) => Math.max(1, value - 1))}>Previous</Button>
            <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={!currentList.has_next} onClick={() => setPage((value) => Math.min(currentList.total_pages, value + 1))}>Next</Button>
          </div>
        </div>
      )}
    </div>
  );
}
