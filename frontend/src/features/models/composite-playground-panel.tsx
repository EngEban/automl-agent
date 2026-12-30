"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useRef, useState } from "react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { CompositeModelDescription, CompositePrediction, SessionArtifact } from "@/types/api";
import { getCompositeModel, listTargetlessArtifacts, predictCompositeModel } from "./model-playground-api";
import { getFeatureInputFields, validatePlaygroundInput } from "./model-playground-state";
import { compositeModelCandidates } from "@/features/results/composite-workflow-state";

const CLIENT_ROW_LIMIT = 20;

export function CompositePlaygroundPanel({ token, userId, sessionId, initialRunId, onUnauthorized }: {
  token: string; sessionId: string | null; initialRunId: string; onUnauthorized: () => void;
  userId: string;
}) {
  const [items, setItems] = useState<{ key: string; artifacts: SessionArtifact[]; error?: string } | null>(null);
  const [selected, setSelected] = useState(initialRunId);
  const [loaded, setLoaded] = useState<{ key: string; model?: CompositeModelDescription; error?: string } | null>(null);
  // FE-22: rows carry stable IDs; errors and React keys bind to the
  // ID, so removing a row never shifts another row's errors onto it.
  const rowIdCounter = useRef(1);
  const [rows, setRows] = useState<Array<{ id: string; values: Record<string, string> }>>(
    () => [{ id: "row-1", values: {} }],
  );
  function newRow() {
    rowIdCounter.current += 1;
    return { id: `row-${rowIdCounter.current}`, values: {} };
  }
  function updateRow(id: string, field: string, value: string) {
    setRows((current) => current.map((item) => item.id === id
      ? { ...item, values: { ...item.values, [field]: value } } : item));
    setErrors((current) => {
      const next = { ...current };
      delete next[`${id}:${field}`];
      delete next[id];
      return next;
    });
    setResultState(null);
  }
  function removeRow(id: string) {
    setRows((current) => current.filter((item) => item.id !== id));
    setErrors((current) => Object.fromEntries(
      Object.entries(current).filter(([key]) => key !== id && !key.startsWith(`${id}:`)),
    ));
  }
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [resultState, setResultState] = useState<{ key: string; result: CompositePrediction } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const predictionController = useRef<AbortController | null>(null);
  useEffect(() => () => predictionController.current?.abort(), []);
  // FE-26: key cached state by user + session, never by the
  // access token (which rotates and must not live in state keys).
  const listKey = `${userId}:${sessionId}`;
  const candidates = items?.key === listKey ? items.artifacts : [];
  const runId = selected ? candidates.find((item) => item.run_id === selected)?.run_id ?? "" : candidates[0]?.run_id ?? "";
  const modelKey = `${listKey}:${runId}`;
  const model = loaded?.key === modelKey ? loaded.model : undefined;
  const form = model ? getFeatureInputFields(model.input_feature_schema, model.feature_metadata) : null;
  const result = resultState?.key === modelKey ? resultState.result : null;

  useEffect(() => {
    if (!sessionId || !token) return;
    const controller = new AbortController();
    listTargetlessArtifacts(token, sessionId, controller.signal).then((artifacts) => {
      if (!controller.signal.aborted) setItems({ key: listKey, artifacts: compositeModelCandidates(artifacts) });
    }).catch((reason: unknown) => {
      if (controller.signal.aborted || isApiCancelled(reason)) return;
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
      else setItems({ key: listKey, artifacts: [], error: reason instanceof ApiError ? reason.message : "Composite models could not be listed." });
    });
    return () => controller.abort();
  }, [sessionId, token, listKey, onUnauthorized]);

  useEffect(() => {
    if (!sessionId || !runId) return;
    const controller = new AbortController();
    getCompositeModel(token, sessionId, runId, controller.signal)
      .then((next) => { if (!controller.signal.aborted) setLoaded({ key: modelKey, model: next }); })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
        else setLoaded({ key: modelKey, error: reason instanceof ApiError ? reason.message : "Composite model could not be loaded." });
      });
    return () => controller.abort();
  }, [sessionId, token, runId, modelKey, onUnauthorized]);

  function reset() { setRows([newRow()]); setErrors({}); setError(""); setResultState(null); }
  async function submit() {
    if (!model?.prediction_available || !sessionId || submitting || predictionController.current || !form?.supported) return;
    const records: Array<Record<string, unknown>> = [];
    const validation: Record<string, string> = {};
    rows.forEach((row) => {
      const parsed = validatePlaygroundInput(model.input_feature_schema, row.values, model.feature_metadata);
      if (parsed.ok) records.push(parsed.record);
      else {
        if (parsed.reason) validation[row.id] = parsed.reason;
        Object.entries(parsed.errors).forEach(([name, message]) => { validation[`${row.id}:${name}`] = message; });
      }
    });
    if (Object.keys(validation).length) { setErrors(validation); return; }
    setErrors({}); setError(""); setResultState(null); setSubmitting(true);
    const controller = new AbortController();
    predictionController.current = controller;
    try {
      const next = await predictCompositeModel(token, sessionId, runId, records, controller.signal);
      if (controller.signal.aborted) return;
      if (!next.row_count || next.coordinates.length !== next.row_count || next.cluster_assignments.length !== next.row_count)
        throw new Error("The prediction response is empty or incomplete.");
      setResultState({ key: modelKey, result: next }); setRows([newRow()]);
    } catch (reason) {
      if (controller.signal.aborted || isApiCancelled(reason)) return;
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
      else setError(reason instanceof Error ? reason.message : "Composite prediction failed.");
    } finally { predictionController.current = null; if (!controller.signal.aborted) setSubmitting(false); }
  }
  return <Card className="playground-input-card">
    <div className="playground-section-heading"><div><span className="section-overline">COMPOSITE MODEL</span><h2>DR + Clustering inference</h2></div></div>
    {!sessionId && <Alert tone="info" title="Choose a dataset">Select the dataset that owns the composite run.</Alert>}
    {sessionId && items?.key !== listKey && <p role="status">Loading composite models…</p>}
    {items?.key === listKey && items.error && <Alert tone="error" title="Model list unavailable">{items.error}</Alert>}
    {items?.key === listKey && !items.error && !candidates.length && <Alert tone="info" title="No composite models">Complete a composite run for this dataset first.</Alert>}
    {candidates.length > 0 && <SelectField label="Composite run" value={runId} disabled={submitting}
      options={[{ label: "Select a composite run", value: "" }, ...candidates.map((item) => ({
        label: `${item.estimator_id} → ${items?.artifacts.find((a) => a.run_id === item.run_id && a.composition_stage === "clustering" && a.artifact_kind === "fitted_model")?.estimator_id ?? "Clustering"} · ${item.run_id}`,
        value: item.run_id ?? "",
      }))]}
      onChange={(event) => { setSelected(event.currentTarget.value); reset(); }} />}
    {runId && loaded?.key !== modelKey && <p role="status">Loading fitted schemas and capabilities…</p>}
    {loaded?.key === modelKey && loaded.error && <Alert tone="error" title="Composite model unavailable">{loaded.error}</Alert>}
    {model && <>
      <p>{model.dr_estimator_id} → {model.clustering_estimator_id} · {model.component_names.length} components · run {model.run_id}</p>
      {!model.prediction_available ? <Alert tone="info" title="New-row assignment unavailable">The fitted clustering manifest does not declare prediction. Inspect the training results in Results.</Alert>
        : !form?.supported ? <Alert tone="error" title="Input schema unavailable">{form?.reason}</Alert> : <>
          <p className="playground-hint">Enter up to {CLIENT_ROW_LIMIT} rows. Blank fields use the saved missing-value behavior. The server validates the request and resource budget.</p>
          {rows.map((row, index) => <fieldset key={row.id} className="analysis-studio-fields"><legend>Input row {index + 1}</legend>
            {form.fields.map((field) => field.kind === "boolean"
              ? <SelectField key={field.name} label={field.name} value={row.values[field.name] ?? ""} disabled={submitting}
                options={[{ label: "Missing", value: "" }, { label: "True", value: "true" }, { label: "False", value: "false" }]}
                onChange={(event) => updateRow(row.id, field.name, event.currentTarget.value)} />
              : <TextInput key={field.name} label={field.name} hint={field.hint} value={row.values[field.name] ?? ""} disabled={submitting}
                error={errors[`${row.id}:${field.name}`]} onChange={(event) => updateRow(row.id, field.name, event.currentTarget.value)} />)}
            {rows.length > 1 && <Button type="button" variant="outline" disabled={submitting} onClick={() => removeRow(row.id)}>Remove row</Button>}
            {errors[row.id] && <p role="alert">{errors[row.id]}</p>}
          </fieldset>)}
          <Button type="button" variant="outline" disabled={submitting || rows.length >= CLIENT_ROW_LIMIT} onClick={() => setRows((current) => [...current, newRow()])}>Add row</Button>
          <Button type="button" loading={submitting} disabled={submitting} onClick={() => { void submit(); }}>Predict clusters</Button>
        </>}
    </>}
    {error && <Alert tone="error" title="Prediction unavailable">{error}</Alert>}
    {result && <section aria-live="polite"><h3>Composite predictions</h3>
      <p>{result.dr_estimator_id} → {result.clustering_estimator_id} · {result.duration_seconds.toFixed(3)} s · estimated workspace {result.estimated_workspace_bytes.toLocaleString(intlLocale(currentLocale()))} bytes</p>
      {result.warnings.map((warning, index) => <p key={index}>{warning}</p>)}
      <div className="results-table-scroll"><table className="results-table"><thead><tr><th>Input row</th>{result.component_names.map((name) => <th key={name}>{name}</th>)}<th>Cluster</th></tr></thead>
        <tbody>{result.coordinates.map((values, index) => <tr key={index}><td data-label="Input row">{result.row_indices[index] + 1}</td>
          {values.map((value, i) => <td key={i} data-label={result.component_names[i]}>{value.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 6 })}</td>)}
          <td data-label="Cluster">{result.cluster_assignments[index] === -1 ? "Noise" : result.cluster_assignments[index]}</td></tr>)}</tbody></table></div>
    </section>}
  </Card>;
}
