import type { AnalysisRunStatus, SessionArtifact } from "@/types/api";

export function currentComposition(run: AnalysisRunStatus | null | undefined, selectedRunId: string | null) {
  const composition = run?.composition_provenance;
  return run && composition && run.id === selectedRunId && composition.run_id === run.id
    && composition.session_id === run.session_id ? composition : null;
}

export function compositeVisualizationRefs(run: AnalysisRunStatus | null | undefined, selectedRunId: string | null) {
  const composition = currentComposition(run, selectedRunId);
  if (!run || !composition || run.status !== "succeeded" || composition.status !== "completed") return null;
  const drResultId = composition.stages[0]?.artifacts.result_artifact_id;
  const clusteringResultId = composition.stages[1]?.artifacts.result_artifact_id;
  return drResultId && clusteringResultId ? { drResultId, clusteringResultId } : null;
}

export function compositeStageArtifact(artifacts: SessionArtifact[], runId: string, artifactId: string | null) {
  return artifactId ? artifacts.find((item) => item.id === artifactId && item.run_id === runId) ?? null : null;
}

export function compositePredictionAvailable(run: AnalysisRunStatus, artifacts: SessionArtifact[]) {
  const composition = currentComposition(run, run.id);
  if (run.status !== "succeeded" || composition?.status !== "completed") return false;
  const dr = compositeStageArtifact(artifacts, run.id, composition.stages[0]?.artifacts.model_artifact_id ?? null);
  const cluster = compositeStageArtifact(artifacts, run.id, composition.stages[1]?.artifacts.model_artifact_id ?? null);
  const drResult = compositeStageArtifact(artifacts, run.id, composition.stages[0]?.artifacts.result_artifact_id ?? null);
  const clusterResult = compositeStageArtifact(artifacts, run.id, composition.stages[1]?.artifacts.result_artifact_id ?? null);
  return Boolean(dr && cluster && drResult && clusterResult
    && dr.dependency_compatibility === "verified" && cluster.dependency_compatibility === "verified"
    && dr.new_row_operations?.includes("transform") && cluster.new_row_operations?.includes("predict"));
}

export function compositeModelCandidates(artifacts: SessionArtifact[]) {
  return artifacts.filter((item) => item.artifact_kind === "fitted_model"
    && item.composition_stage === "dimensionality_reduction" && Boolean(item.run_id));
}
