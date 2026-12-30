"use client";
import { desktopAwareSessionMessage } from "@/lib/runtime";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useState } from "react";
import { Play } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { parseAnomalyScoringInput, supportedAnomalyScoreMethods, type AnomalyScoreMethod } from "./anomaly-scoring-state";
import { listTargetlessArtifacts, scoreTargetlessAnomalies } from "./model-playground-api";
import type { AnomalyScoreResponse, SessionArtifact } from "@/types/api";

function recordOf(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

export function AnomalyScoringPanel({ token, sessionId, onUnauthorized }: { token: string; sessionId: string | null; onUnauthorized: () => void }) {
  const [artifactListState, setArtifactListState] = useState<{ sessionId: string; status: "ready" | "error"; items: SessionArtifact[]; error?: string } | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [recordsByArtifact, setRecordsByArtifact] = useState<Record<string, string>>({});
  const [scoreMethodByArtifact, setScoreMethodByArtifact] = useState<Record<string, AnomalyScoreMethod>>({});
  const [responseState, setResponseState] = useState<{ artifactId: string; response: AnomalyScoreResponse } | null>(null);
  const [inputErrorState, setInputErrorState] = useState<{ artifactId: string; message: string } | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!sessionId || !token) return;
    const controller = new AbortController();
    listTargetlessArtifacts(token, sessionId, controller.signal)
      .then((items) => setArtifactListState({ sessionId, status: "ready", items: items.filter((item) => item.artifact_kind === "fitted_model" && item.task_type === "anomaly_detection") }))
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        const unauthorized = reason instanceof ApiError && (reason.status === 401);
        setArtifactListState({
          sessionId,
          status: "error",
          items: [],
          error: unauthorized ? desktopAwareSessionMessage("Sign in again to load fitted anomaly artifacts.") : reason instanceof ApiError ? reason.message : "Fitted anomaly artifacts could not be loaded.",
        });
        if (unauthorized) onUnauthorized();
      });
    return () => controller.abort();
  }, [onUnauthorized, sessionId, token]);

  const currentArtifactList = artifactListState?.sessionId === sessionId ? artifactListState : null;
  const artifacts = useMemo(() => currentArtifactList?.items ?? [], [currentArtifactList]);
  const loading = Boolean(sessionId && !currentArtifactList);
  const error = currentArtifactList?.status === "error" ? currentArtifactList.error ?? "Fitted anomaly artifacts could not be loaded." : "";
  const artifact = useMemo(() => artifacts.find((item) => item.id === selectedId) ?? artifacts[0] ?? null, [artifacts, selectedId]);
  const featureColumns = Object.keys(artifact?.feature_schema ?? {});
  const scoreMethods = supportedAnomalyScoreMethods(artifact);
  const defaultRecordsText = artifact
    ? JSON.stringify([Object.fromEntries(Object.keys(artifact.feature_schema ?? {}).map((name) => [name, null]))], null, 2)
    : "[]";
  const recordsText = artifact ? recordsByArtifact[artifact.id] ?? defaultRecordsText : "[]";
  const savedScoreMethod = artifact ? scoreMethodByArtifact[artifact.id] : undefined;
  const scoreMethod = savedScoreMethod && scoreMethods.includes(savedScoreMethod)
    ? savedScoreMethod
    : scoreMethods[0] ?? "score_samples";
  const response = artifact && responseState?.artifactId === artifact.id ? responseState.response : null;
  const inputError = artifact && inputErrorState?.artifactId === artifact.id ? inputErrorState.message : "";
  const anomalyContract = recordOf(artifact?.anomaly_output_contract);
  const novelty = anomalyContract.novelty;
  const effectiveParameters = artifact?.effective_parameters ?? recordOf(anomalyContract.estimator_parameters);

  async function submit() {
    if (!sessionId || !artifact || submitting || !scoreMethods.includes(scoreMethod)) return;
    const parsed = parseAnomalyScoringInput(recordsText, featureColumns);
    if (!parsed.ok) { setInputErrorState({ artifactId: artifact.id, message: parsed.error }); return; }
    setSubmitting(true);
    setInputErrorState(null);
    setResponseState(null);
    try {
      const result = await scoreTargetlessAnomalies(token, sessionId, artifact.id, parsed.records, scoreMethod);
      setResponseState({ artifactId: artifact.id, response: result });
    } catch (reason) {
      if (isApiCancelled(reason)) return;
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
      else setInputErrorState({ artifactId: artifact.id, message: reason instanceof ApiError ? reason.message : "Anomaly scoring failed." });
    } finally {
      setSubmitting(false);
    }
  }

  const threshold = recordOf(response?.threshold);
  const scoreMethodOptions = scoreMethods.map((method) => ({ label: method, value: method }));

  return <Card className="playground-input-card anomaly-scoring-panel">
    <div className="playground-section-heading"><div><span className="section-overline">ANOMALY SCORING</span><h2>Score new records</h2></div><Badge tone="info">Anomaly Detection</Badge></div>
    <p className="playground-hint">The selected artifact is checked against its verified manifest and fitted preprocessing pipeline. Normalized anomaly scores are oriented so higher values mean more anomalous; they are not probabilities.</p>
    {!sessionId && <Alert tone="info" title="Choose a dataset">Select the dataset that owns the fitted anomaly model.</Alert>}
    {loading && <p className="playground-hint" role="status">Loading verified anomaly artifacts…</p>}
    {error && <Alert tone="error" title="Artifact list unavailable">{error}</Alert>}
    {sessionId && !loading && !error && artifacts.length === 0 && <Alert tone="info" title="No fitted anomaly model">Complete an anomaly detection run from Analysis Studio first.</Alert>}
    {artifact && <>
      <SelectField label="Fitted anomaly model" value={artifact.id} options={artifacts.map((item) => ({ label: `${item.estimator_id ?? "Anomaly model"} · ${item.run_id ?? "run"}`, value: item.id }))} onChange={(event) => { setSelectedId(event.currentTarget.value); setResponseState(null); setInputErrorState(null); }} />
      <dl className="playground-result-meta"><div><dt>Estimator</dt><dd>{artifact.estimator_id}</dd></div><div><dt>Run</dt><dd>{artifact.run_id ?? "Unavailable"}</dd></div><div><dt>Dependency compatibility</dt><dd>{artifact.dependency_compatibility ?? "unverified"}</dd></div><div><dt>LOF novelty</dt><dd>{novelty === true ? "On" : novelty === false ? "Off" : "Not applicable"}</dd></div></dl>
      <p className="playground-hint">Effective parameters: {JSON.stringify(effectiveParameters)} · raw score methods: {String(anomalyContract.raw_score_methods ?? "")} · new-row operations: {(artifact.new_row_operations ?? []).join(", ") || "none"}.</p>
      {!scoreMethods.length ? <Alert tone={artifact.dependency_compatibility === "incompatible" || artifact.dependency_compatibility === "unsupported" ? "error" : "warning"} title={novelty === false ? "LOF fitted-dataset diagnostics only" : "New-row scoring unavailable"}>{novelty === false ? "LOF novelty is off. This model supports fitted-row detection only and cannot score new records." : artifact.compatibility_message ?? "The verified manifest does not declare supported new-row predict and score operations."}</Alert> : <>
        <p className="playground-hint">Required input fields in manifest order: {featureColumns.join(", ")}. Records must contain exactly these fields; maximum 1,000 rows and 500 KB.</p>
        <SelectField label="Raw score method" value={scoreMethod} options={scoreMethodOptions} onChange={(event) => { setScoreMethodByArtifact((current) => ({ ...current, [artifact.id]: event.currentTarget.value as AnomalyScoreMethod })); setResponseState(null); }} />
        <label className="field"><span className="field-label">New records (JSON array)</span><textarea className="input" rows={8} maxLength={500_000} value={recordsText} disabled={submitting} onChange={(event) => { setRecordsByArtifact((current) => ({ ...current, [artifact.id]: event.currentTarget.value })); setResponseState(null); }} /><span className="field-hint">Each record must use the exact fitted feature schema. Missing values can be represented as null.</span></label>
        {inputError && <Alert tone="error" title="Input needs attention">{inputError}</Alert>}
        <Button type="button" leadingIcon={<Play size={14} aria-hidden="true" />} disabled={submitting || !sessionId} loading={submitting} onClick={() => { void submit(); }}>Score anomaly records</Button>
      </>}
      {response && <div className="playground-cluster-results" aria-live="polite"><h3>New-row anomaly scores</h3><p className="playground-hint">Estimator: {response.estimator_id} · raw method {scoreMethod} · normalized direction: higher is more anomalous.</p><p className="playground-hint">Threshold: {threshold.available === true ? `raw ${String(threshold.raw_threshold)} · normalized ${String(threshold.anomaly_score_threshold)} · ${String(threshold.threshold_source ?? threshold.threshold_method ?? "estimator supplied")}` : "Not supplied by this estimator operation."}</p><div className="results-table-scroll"><table className="results-table"><thead><tr><th>Input row</th><th>Model label</th><th>Raw score</th><th>Raw direction</th><th>Normalized anomaly score</th></tr></thead><tbody>{response.records.map((item) => <tr key={item.row_index}><td data-label="Input row">{item.row_index + 1}</td><td data-label="Model label">{item.normalized_label === "anomaly" ? "−1 · anomalous" : "+1 · normal"}</td><td data-label="Raw score">{item.raw_score.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 7 })}</td><td data-label="Raw direction">{item.raw_score_direction.replaceAll("_", " ")}</td><td data-label="Normalized anomaly score">{item.anomaly_score.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 7 })}</td></tr>)}</tbody></table></div><p className="playground-hint">No probability or confidence score is produced. Scores should be compared only within the same estimator and raw score method.</p></div>}
    </>}
  </Card>;
}
