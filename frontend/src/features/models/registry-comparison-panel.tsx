"use client";

import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { getModelRegistryDetail } from "@/features/models/model-registry-api";
import {
  formatRegistryComparisonMetric,
  registryComparisonCompatibility,
  registryEvaluationContextLabel,
  registryEvaluationContextsMatch,
  registryEvaluationMetrics,
  registryMetricNames,
  type RegistryEvaluationSource,
} from "@/features/models/registry-comparison-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { modelRegistryFailureMessage } from "@/features/models/model-registry-state";
import type { ModelRegistryDetail, ModelRegistryItem } from "@/types/api";

type ComparisonResult =
  | { key: string; state: "loading" }
  | { key: string; state: "error"; message: string }
  | { key: string; state: "ready"; models: ModelRegistryDetail[] };

function displayConfiguration(value: unknown): string {
  if (value === undefined || value === null) return "Not recorded";
  try {
    return JSON.stringify(value);
  } catch {
    return "Configuration unavailable";
  }
}

function EvaluationTable({
  models,
  source,
}: {
  models: ModelRegistryDetail[];
  source: RegistryEvaluationSource;
}) {
  const metricNames = registryMetricNames(models, source);
  if (metricNames.length === 0) {
    return <p className="model-comparison-empty">No {source === "holdout" ? "holdout" : "cross-validation"} metrics were recorded.</p>;
  }
  const contextsMatch = registryEvaluationContextsMatch(models, source);
  return (
    <div className="model-comparison-source">
      {!contextsMatch && (
        <Alert tone="warning" title="Evaluation contexts differ or are incomplete">
          Values are shown under their recorded source, but this set is not a direct like-for-like comparison.
        </Alert>
      )}
      <div className="model-registry-table-scroll">
        <table className="model-registry-table model-comparison-table">
          <thead>
            <tr>
              <th scope="col">Evaluation metric</th>
              {models.map((model) => (
                <th scope="col" key={model.id}>{model.model_name} v{model.version}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Evaluation context</th>
              {models.map((model) => (
                <td key={model.id} data-label={`${model.model_name} v${model.version}`}>{registryEvaluationContextLabel(model, source)}</td>
              ))}
            </tr>
            {metricNames.map((metric) => (
              <tr key={metric}>
                <th scope="row">{metric}</th>
                {models.map((model) => (
                  <td key={model.id} data-label={`${model.model_name} v${model.version}`}>
                    {formatRegistryComparisonMetric(registryEvaluationMetrics(model, source)[metric])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ComparisonTable({ models }: { models: ModelRegistryDetail[] }) {
  return (
    <div className="model-registry-table-scroll">
      <table className="model-registry-table model-comparison-table">
        <thead>
          <tr>
            <th scope="col">Training record</th>
            {models.map((model) => (
              <th scope="col" key={model.id}>{model.model_name} v{model.version}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Algorithm</th>
            {models.map((model) => <td key={model.id} data-label={`${model.model_name} v${model.version}`}>{model.model_name ?? "Not recorded"}</td>)}
          </tr>
          <tr>
            <th scope="row">Task and target</th>
            {models.map((model) => <td key={model.id} data-label={`${model.model_name} v${model.version}`}>{model.task_type} · {model.target_column}</td>)}
          </tr>
          <tr>
            <th scope="row">Dataset</th>
            {models.map((model) => (
              <td key={model.id} data-label={`${model.model_name} v${model.version}`}>
                {model.dataset_name ?? "Dataset name unavailable"}
                <small className="model-comparison-identity">{model.session_id}</small>
              </td>
            ))}
          </tr>
          <tr>
            <th scope="row">Source Run</th>
            {models.map((model) => <td key={model.id} data-label={`${model.model_name} v${model.version}`}><code>{model.run_id}</code></td>)}
          </tr>
          <tr>
            <th scope="row">Hyperparameters</th>
            {models.map((model) => <td key={model.id} data-label={`${model.model_name} v${model.version}`} className="model-comparison-configuration">{displayConfiguration(model.hyperparameters)}</td>)}
          </tr>
          <tr>
            <th scope="row">Preprocessing</th>
            {models.map((model) => (
              <td key={model.id} data-label={`${model.model_name} v${model.version}`} className="model-comparison-configuration">
                {displayConfiguration(model.training_configuration.preprocessing_config)}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

export function RegistryComparisonPanel({
  accessToken,
  selectedModels,
  onRemove,
  onClear,
}: {
  accessToken: string | null;
  selectedModels: ModelRegistryItem[];
  onRemove: (modelVersionId: string) => void;
  onClear: () => void;
}) {
  const { logout } = useAuth();
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const generation = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const selectionKey = selectedModels.map((model) => model.id).join(":");
  const currentResult = result?.key === selectionKey ? result : null;

  useEffect(() => {
    controller.current?.abort();
    generation.current += 1;
    return () => controller.current?.abort();
  }, [selectionKey]);

  async function compareSelected() {
    if (!accessToken || selectedModels.length < 2) return;
    const currentGeneration = ++generation.current;
    const currentKey = selectionKey;
    const requestController = new AbortController();
    controller.current = requestController;
    setResult({ key: currentKey, state: "loading" });
    try {
      const details = await Promise.all(
        selectedModels.map((model) =>
          getModelRegistryDetail(accessToken, model.id, requestController.signal),
        ),
      );
      if (currentGeneration === generation.current) {
        setResult({ key: currentKey, state: "ready", models: details });
      }
    } catch (error) {
      if (isApiCancelled(error) || currentGeneration !== generation.current) return;
      if (error instanceof ApiError && (error.status === 401)) {
        void logout();
      }
      setResult({
        key: currentKey,
        state: "error",
        message: modelRegistryFailureMessage(error, { detail: true }),
      });
    }
  }

  const comparisonModels = currentResult?.state === "ready" ? currentResult.models : [];
  const compatibility = registryComparisonCompatibility(comparisonModels);
  return (
    <Card className="model-registry-comparison">
      <div className="model-comparison-heading">
        <div>
          <span className="section-overline">TRAINING PERFORMANCE</span>
          <h2>Compare model versions</h2>
          <p>Select at least two registered versions. Metrics are grouped by their persisted evaluation source.</p>
        </div>
        {selectedModels.length > 0 && <Button type="button" variant="ghost" onClick={onClear}>Clear selection</Button>}
      </div>
      {selectedModels.length === 0 ? (
        <p className="model-comparison-empty">Select model versions from the registry table to begin a comparison.</p>
      ) : (
        <>
          <ul className="model-comparison-selection">
            {selectedModels.map((model) => (
              <li key={model.id}>
                <span>{model.model_name ?? "Model"} v{model.version} · {model.dataset_name ?? "Dataset unavailable"}</span>
                <Button
                  type="button"
                  variant="ghost"
                  aria-label={`Remove ${model.model_name ?? "model"} version ${model.version}`}
                  onClick={() => onRemove(model.id)}
                >
                  <X size={14} aria-hidden="true" />
                </Button>
              </li>
            ))}
          </ul>
          <div className="model-comparison-actions">
            <span>{selectedModels.length} version{selectedModels.length === 1 ? "" : "s"} selected</span>
            <Button
              type="button"
              variant="outline"
              disabled={selectedModels.length < 2 || !accessToken || currentResult?.state === "loading"}
              onClick={() => void compareSelected()}
            >
              {currentResult?.state === "loading" ? "Loading comparison..." : "Compare selected"}
            </Button>
          </div>
        </>
      )}
      {currentResult?.state === "loading" && <p role="status" className="model-comparison-empty">Loading selected model details...</p>}
      {currentResult?.state === "error" && (
        <Alert tone="error" title="Comparison could not be loaded">
          {currentResult.message}
          <Button type="button" variant="ghost" onClick={() => void compareSelected()}>Try again</Button>
        </Alert>
      )}
      {currentResult?.state === "ready" && (
        compatibility.taskAndTargetMatch ? (
          <>
            {!compatibility.datasetIdentityMatches && (
              <Alert tone="warning" title="Different datasets selected">
                Dataset identities differ. Results are shown with their dataset and Run provenance; no overall winner is declared.
              </Alert>
            )}
            <ComparisonTable models={comparisonModels} />
            <section className="model-comparison-evaluation" aria-labelledby="model-comparison-holdout">
              <h3 id="model-comparison-holdout">Holdout evaluation</h3>
              <EvaluationTable models={comparisonModels} source="holdout" />
            </section>
            <section className="model-comparison-evaluation" aria-labelledby="model-comparison-cv">
              <h3 id="model-comparison-cv">Cross-validation</h3>
              <EvaluationTable models={comparisonModels} source="cross_validation" />
            </section>
            <p className="model-comparison-no-ranking">Metric values are reported without ranking or causal claims.</p>
          </>
        ) : (
          <Alert tone="warning" title="These versions are not directly comparable">
            Task type and target must both be recorded and match across all selected versions. Remove incompatible versions to compare results.
          </Alert>
        )
      )}
    </Card>
  );
}
