"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useState } from "react";
import { Play } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { DimensionalityReductionInverseResponse, DimensionalityReductionModelManifest, DimensionalityReductionTransformResponse, SessionArtifact } from "@/types/api";
import {
  getDimensionalityReductionManifest,
  inverseTransformDimensionalityReduction,
  listTargetlessArtifacts,
  transformDimensionalityReduction,
} from "./model-playground-api";
import { isVerifiedDimensionalityReductionModel, parseDimensionalityReductionInput } from "./dimensionality-reduction-state";

type PlaygroundResponse = DimensionalityReductionTransformResponse | DimensionalityReductionInverseResponse;

export function DimensionalityReductionPlaygroundPanel({
  token,
  sessionId,
  initialSessionId,
  initialArtifactId,
  initialMode = "transform",
  onUnauthorized,
}: {
  token: string;
  sessionId: string | null;
  initialSessionId: string;
  initialArtifactId: string;
  initialMode?: "transform" | "inverse_transform";
  onUnauthorized: () => void;
}) {
  const effectiveSessionId = sessionId ?? initialSessionId;
  const [artifactList, setArtifactList] = useState<{ sessionId: string; items: SessionArtifact[]; error?: string } | null>(null);
  const [selectedId, setSelectedId] = useState(initialArtifactId);
  const [manifestState, setManifestState] = useState<{ key: string; data?: DimensionalityReductionModelManifest; error?: string } | null>(null);
  const [requestedMode, setMode] = useState<"transform" | "inverse_transform">(initialMode);
  const [recordsText, setRecordsText] = useState("");
  const [responseState, setResponseState] = useState<{ artifactId: string; response: PlaygroundResponse } | null>(null);
  const [inputError, setInputError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const listKey = `${effectiveSessionId}:${token}`;
  const currentList = artifactList?.sessionId === listKey ? artifactList : null;
  const artifacts = useMemo(() => (currentList?.items ?? []).filter(isVerifiedDimensionalityReductionModel), [currentList]);
  const artifact = artifacts.find((item) => item.id === selectedId)
    ?? artifacts.find((item) => item.id === initialArtifactId)
    ?? artifacts[0]
    ?? null;
  const manifestKey = `${effectiveSessionId}:${artifact?.id ?? ""}`;
  const manifest = manifestState?.key === manifestKey ? manifestState.data : undefined;
  const manifestError = manifestState?.key === manifestKey ? manifestState.error : undefined;
  const inverseAvailable = manifest?.capabilities.inverse_transform === true;
  const mode = requestedMode === "inverse_transform" && !inverseAvailable ? "transform" : requestedMode;
  const inputColumns = manifest
    ? mode === "transform" ? manifest.input_columns : manifest.output_feature_names
    : [];
  const response = responseState?.artifactId === artifact?.id ? responseState.response : null;
  const currentResponse = response?.operation === mode ? response : null;
  const defaultRecords = mode === "inverse_transform" && response?.operation === "transform"
    ? JSON.stringify(response.records, null, 2)
    : JSON.stringify([Object.fromEntries(inputColumns.map((name) => [name, mode === "transform" ? null : 0]))], null, 2);
  const visibleRecords = recordsText || defaultRecords;

  useEffect(() => {
    if (!effectiveSessionId || !token) {
      return;
    }
    const controller = new AbortController();
    listTargetlessArtifacts(token, effectiveSessionId, controller.signal)
      .then((items) => setArtifactList({
        sessionId: listKey,
        items: items.filter((item) => item.artifact_kind === "fitted_model" && item.task_type === "dimensionality_reduction"),
      }))
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
        else setArtifactList({ sessionId: listKey, items: [], error: reason instanceof ApiError ? reason.message : "Dimensionality reduction artifacts could not be loaded." });
      });
    return () => controller.abort();
  }, [effectiveSessionId, listKey, onUnauthorized, token]);

  useEffect(() => {
    if (!effectiveSessionId || !artifact || !token) return;
    const controller = new AbortController();
    getDimensionalityReductionManifest(token, effectiveSessionId, artifact.id, controller.signal)
      .then((data) => setManifestState({ key: manifestKey, data }))
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
        else setManifestState({ key: manifestKey, error: reason instanceof ApiError ? reason.message : "The model manifest could not be verified." });
      });
    return () => controller.abort();
  }, [artifact, effectiveSessionId, manifestKey, onUnauthorized, token]);

  async function submit() {
    if (!effectiveSessionId || !artifact || !manifest || submitting) return;
    if (mode === "inverse_transform" && !inverseAvailable) return;
    const parsed = parseDimensionalityReductionInput(visibleRecords, inputColumns, mode);
    if (!parsed.ok) { setInputError(parsed.error); return; }
    setInputError("");
    setResponseState(null);
    setSubmitting(true);
    try {
      const next = mode === "transform"
        ? await transformDimensionalityReduction(token, effectiveSessionId, artifact.id, parsed.records)
        : await inverseTransformDimensionalityReduction(token, effectiveSessionId, artifact.id, parsed.records as Array<Record<string, number>>);
      setResponseState({ artifactId: artifact.id, response: next });
      setRecordsText("");
    } catch (reason) {
      if (isApiCancelled(reason)) return;
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
      else setInputError(reason instanceof ApiError ? reason.message : "The dimensionality reduction operation failed.");
    } finally {
      setSubmitting(false);
    }
  }

  const loading = Boolean(effectiveSessionId && !currentList);

  return <Card className="playground-input-card dimensionality-reduction-playground-panel">
    <div className="playground-section-heading"><div><span className="section-overline">DIMENSIONALITY REDUCTION</span><h2>Transform with a fitted model</h2></div><Badge tone="info">Manifest V3</Badge></div>
    <p className="playground-hint">New rows use the saved preprocessing pipeline and estimator. Inverse results are in prepared feature space and may still include scaling or encoded features.</p>
    {!effectiveSessionId && <Alert tone="info" title="Choose a dataset">Select the dataset that owns the fitted dimensionality reduction model.</Alert>}
    {loading && <p className="playground-hint" role="status">Loading fitted dimensionality reduction artifacts…</p>}
    {currentList?.error && <Alert tone="error" title="Artifact list unavailable">{currentList.error}</Alert>}
    {effectiveSessionId && !loading && !currentList?.error && !artifacts.length && <Alert tone="info" title="No compatible fitted model">Complete a dimensionality reduction run with a verified dependency environment first.</Alert>}
    {artifact && <>
      <SelectField label="Fitted dimensionality reduction model" value={artifact.id} options={artifacts.map((item) => ({ label: `${item.estimator_id ?? "DR model"} · ${item.run_id ?? "run"}`, value: item.id }))} onChange={(event) => { setSelectedId(event.currentTarget.value); setManifestState(null); setRecordsText(""); setResponseState(null); setInputError(""); }} />
      <dl className="playground-result-meta"><div><dt>Estimator</dt><dd>{artifact.estimator_id}</dd></div><div><dt>Run</dt><dd>{artifact.run_id ?? "Unavailable"}</dd></div><div><dt>Dependency compatibility</dt><dd>{artifact.dependency_compatibility ?? "unverified"}</dd></div><div><dt>Inverse transform</dt><dd>{artifact.inverse_transform_available ? "Available" : "Unavailable"}</dd></div></dl>
      {manifestError && <Alert tone="error" title="Model manifest unavailable">{manifestError}</Alert>}
      {artifact.compatibility_message && artifact.dependency_compatibility !== "verified" && <Alert tone="warning" title="Model environment is incompatible">{artifact.compatibility_message}</Alert>}
      {manifest && <>
        {inverseAvailable && <div className="playground-mode-switch" role="group" aria-label="Dimensionality reduction operation">
          <Button type="button" variant={mode === "transform" ? "primary" : "outline"} aria-pressed={mode === "transform"} onClick={() => { setMode("transform"); setRecordsText(""); setInputError(""); }}>Transform new rows</Button>
          <Button type="button" variant={mode === "inverse_transform" ? "primary" : "outline"} aria-pressed={mode === "inverse_transform"} onClick={() => { setMode("inverse_transform"); setRecordsText(""); setInputError(""); }}>Inverse transform components</Button>
        </div>}
        <p className="playground-hint">Required ordered fields: {inputColumns.join(", ")}. Provide at most 1,000 rows; records must contain exactly these fields.</p>
        <label className="field"><span className="field-label">{mode === "transform" ? "New rows" : "Component rows"} (JSON array)</span><textarea className="input" rows={9} maxLength={500_000} value={visibleRecords} disabled={submitting} onChange={(event) => { setRecordsText(event.currentTarget.value); setResponseState(null); }} /></label>
        {inputError && <Alert tone="error" title="Input needs attention">{inputError}</Alert>}
        <Button type="button" leadingIcon={<Play size={14} aria-hidden="true" />} disabled={submitting || !effectiveSessionId || (mode === "inverse_transform" && !inverseAvailable)} loading={submitting} onClick={() => { void submit(); }}>{mode === "transform" ? "Transform rows" : "Inverse transform"}</Button>
      </>}
      {currentResponse && <div className="playground-cluster-results" aria-live="polite"><h3>{currentResponse.operation === "transform" ? "Transformed component values" : "Reconstructed prepared features"}</h3>{currentResponse.operation === "inverse_transform" && <p className="playground-hint">These values are in prepared feature space; they do not necessarily match the original raw input columns.</p>}<div className="results-table-scroll"><table className="results-table"><thead><tr><th scope="col">Input row</th>{currentResponse.output_feature_names.slice(0, 12).map((name) => <th scope="col" key={name}>{name}</th>)}</tr></thead><tbody>{currentResponse.records.map((record, rowIndex) => <tr key={rowIndex}><td data-label="Input row">{rowIndex + 1}</td>{currentResponse.output_feature_names.slice(0, 12).map((name) => <td key={name} data-label={name}>{typeof record[name] === "number" ? record[name].toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 7 }) : "Unavailable"}</td>)}</tr>)}</tbody></table></div>{currentResponse.output_feature_names.length > 12 && <p className="playground-hint">Showing the first 12 of {currentResponse.output_feature_names.length.toLocaleString(intlLocale(currentLocale()))} output fields.</p>}</div>}
    </>}
  </Card>;
}
