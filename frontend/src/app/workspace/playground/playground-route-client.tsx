"use client";

import { useSearchParams } from "next/navigation";
import { ModelPlaygroundPage } from "@/features/models/model-playground-page";
import { UUID_PATTERN } from "@/lib/shared";

export function PlaygroundRouteClient() {
  const params = useSearchParams();
  const rawModelId = params.get("model_id");
  const rawDrModelId = params.get("dr_model_id");
  const rawDrSessionId = params.get("dr_session_id");
  const validModelId = rawModelId && UUID_PATTERN.test(rawModelId) ? rawModelId : "";
  const parsedDrModelId = rawDrModelId && UUID_PATTERN.test(rawDrModelId) ? rawDrModelId : "";
  const validDrSessionId = rawDrSessionId && UUID_PATTERN.test(rawDrSessionId) ? rawDrSessionId : "";
  const validDrModelId = parsedDrModelId && validDrSessionId ? parsedDrModelId : "";
  const rawDrMode = params.get("dr_mode");
  const rawCompositeRun = params.get("composite_run_id");
  const rawCompositeSession = params.get("composite_session_id");
  const compositeValid = Boolean(
    rawCompositeRun && rawCompositeSession
    && UUID_PATTERN.test(rawCompositeRun) && UUID_PATTERN.test(rawCompositeSession),
  );
  const selectionError = rawModelId && !validModelId
    ? "The model link contains an invalid identifier. Choose a registered model version."
    : rawDrModelId && (!validDrModelId || !validDrSessionId)
      ? "The dimensionality reduction link is missing a valid model or dataset identifier."
      : rawCompositeRun && !compositeValid
        ? "The composite link needs valid run and dataset identifiers."
        : "";
  return (
    <ModelPlaygroundPage
      initialModelId={validModelId}
      initialDrModelId={validDrModelId}
      initialDrSessionId={validDrSessionId}
      initialDrMode={rawDrMode === "inverse_transform" ? "inverse_transform" : "transform"}
      initialCompositeRunId={compositeValid ? rawCompositeRun ?? "" : ""}
      initialCompositeSessionId={compositeValid ? rawCompositeSession ?? "" : ""}
      selectionError={selectionError}
    />
  );
}
