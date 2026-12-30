"use client";

import { useEffect, useMemo, useState } from "react";
import { Play } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { canAssignNewClusters, parseClusterAssignmentInput } from "./cluster-assignment-state";
import { assignTargetlessClusters, listTargetlessArtifacts } from "./model-playground-api";
import type { SessionArtifact, TargetlessClusterAssignmentResponse } from "@/types/api";

type ArtifactListState =
  | { key: string; state: "ready"; artifacts: SessionArtifact[] }
  | { key: string; state: "error"; error: string }
  | { key: string; state: "cancelled" };

export function ClusterAssignmentPanel({ token, sessionId, onUnauthorized }: { token: string; sessionId: string | null; onUnauthorized: () => void }) {
  const [artifactListState, setArtifactListState] = useState<ArtifactListState | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [recordsText, setRecordsText] = useState("[]");
  const [assignmentsState, setAssignmentsState] = useState<{ artifactId: string; response: TargetlessClusterAssignmentResponse } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [inputError, setInputError] = useState("");
  const requestKey = `${token}:${sessionId ?? ""}`;
  const currentArtifactListState = artifactListState?.key === requestKey ? artifactListState : null;
  const artifacts = useMemo(
    () => currentArtifactListState?.state === "ready" ? currentArtifactListState.artifacts : [],
    [currentArtifactListState],
  );
  const error = currentArtifactListState?.state === "error" ? currentArtifactListState.error : "";
  const loading = Boolean(sessionId && token) && currentArtifactListState === null;

  useEffect(() => {
    if (!sessionId || !token) return;
    const controller = new AbortController();
    listTargetlessArtifacts(token, sessionId, controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) {
          setArtifactListState({
            key: requestKey,
            state: "ready",
            artifacts: items.filter((item) => item.artifact_kind === "fitted_model" && item.task_type === "clustering"),
          });
        }
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(reason)) {
          setArtifactListState({ key: requestKey, state: "cancelled" });
          return;
        }
        if (reason instanceof ApiError && (reason.status === 401)) {
          setArtifactListState({ key: requestKey, state: "cancelled" });
          onUnauthorized();
        } else setArtifactListState({
          key: requestKey,
          state: "error",
          error: reason instanceof ApiError ? reason.message : "Clustering artifacts could not be loaded.",
        });
      });
    return () => controller.abort();
  }, [onUnauthorized, requestKey, sessionId, token]);

  const selectedArtifact = useMemo(() => artifacts.find((item) => item.id === selectedId) ?? artifacts[0] ?? null, [artifacts, selectedId]);
  const canAssign = Boolean(selectedArtifact && canAssignNewClusters(selectedArtifact));
  const assignments = assignmentsState && selectedArtifact
    && assignmentsState.artifactId === selectedArtifact.id
    ? assignmentsState.response
    : null;

  async function submit() {
    if (!sessionId || !selectedArtifact || !canAssign || submitting) return;
    setInputError("");
    const validated = parseClusterAssignmentInput(
      recordsText,
      Object.keys(selectedArtifact.feature_schema ?? {}),
    );
    if (!validated.ok) {
      setInputError(validated.error);
      return;
    }
    setSubmitting(true);
    setAssignmentsState(null);
    const artifactId = selectedArtifact.id;
    try {
      const response = await assignTargetlessClusters(token, sessionId, artifactId, validated.records);
      // CR4-22: keyed by artifact; a late result never renders
      // under a different selected model.
      setAssignmentsState({ artifactId, response });
    } catch (reason) {
      if (isApiCancelled(reason)) return;
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
      else setInputError(reason instanceof ApiError ? reason.message : "Cluster assignment failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Card className="playground-cluster-assignment">
      <div className="playground-section-heading"><div><span className="section-overline">CLUSTER ASSIGNMENT</span><h2>Assign New Records</h2></div><Badge tone="info">Clustering</Badge></div>
      <p className="playground-hint">Assignments reuse the fitted preprocessing pipeline and are kept separate from supervised prediction history. Only artifacts whose verified manifest declares <code>predict</code> are available.</p>
      {!sessionId && <Alert tone="info" title="Choose a dataset">Select the dataset that owns the fitted clustering model.</Alert>}
      {loading && <p className="playground-hint" role="status">Loading fitted clustering artifacts…</p>}
      {error && <Alert tone="error" title="Artifact list unavailable">{error}</Alert>}
      {sessionId && !loading && !error && artifacts.length === 0 && <Alert tone="info" title="No fitted clustering artifacts">Complete a clustering run from Analysis Studio first.</Alert>}
      {selectedArtifact && <>
        <SelectField label="Fitted clustering model" value={selectedArtifact.id} options={artifacts.map((artifact) => ({ label: `${artifact.estimator_id ?? "Clustering model"} · ${artifact.run_id ?? "run"}`, value: artifact.id }))} onChange={(event) => { setSelectedId(event.currentTarget.value); setAssignmentsState(null); }} />
        {!canAssign ? (
          <Alert tone={selectedArtifact.dependency_compatibility === "incompatible" || selectedArtifact.dependency_compatibility === "unsupported" ? "error" : "warning"} title={selectedArtifact.supported_operations?.includes("predict") ? "Artifact is not compatible" : "Fitted-dataset clustering only"}>
            {selectedArtifact.supported_operations?.includes("predict")
              ? selectedArtifact.compatibility_message ?? "The artifact environment or feature schema is not verified. Retrain it before assigning new records."
              : "DBSCAN and Agglomerative Clustering describe fitted rows only and do not support ordinary new-row cluster assignment."}
          </Alert>
        ) : <>
          <p className="playground-hint">Required features in order: {Object.keys(selectedArtifact.feature_schema ?? {}).join(", ")}</p>
          <label className="field"><span className="field-label">New records (JSON array)</span><textarea className="input" rows={8} maxLength={500_000} value={recordsText} disabled={submitting} onChange={(event) => setRecordsText(event.currentTarget.value)} placeholder={'[{"feature_a": 1.2, "feature_b": "value"}]'} /><span className="field-hint">Maximum 1,000 records. Missing values are passed through the fitted imputation pipeline.</span></label>
          {inputError && <Alert tone="error" title="Assignment needs attention">{inputError}</Alert>}
          <Button type="button" leadingIcon={<Play size={14} aria-hidden="true" />} disabled={!canAssign || submitting || !recordsText.trim()} loading={submitting} onClick={() => { void submit(); }}>Assign Clusters</Button>
          {assignments && <div className="playground-cluster-results" aria-live="polite"><h3>Cluster assignments</h3><div className="results-table-scroll"><table className="results-table"><thead><tr><th scope="col">Input row</th><th scope="col">Cluster</th></tr></thead><tbody>{assignments.records.map((item) => <tr key={item.row_index}><td data-label="Input row">{item.row_index + 1}</td><td data-label="Cluster">{item.cluster_id}</td></tr>)}</tbody></table></div><p className="playground-hint">These are cluster identifiers from {assignments.estimator_id}. No probability or confidence score is produced.</p></div>}
        </>}
      </>}
    </Card>
  );
}
