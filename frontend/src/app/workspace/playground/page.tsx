import { ProtectedRoute } from "@/features/auth/protected-route";
import { ModelPlaygroundPage } from "@/features/models/model-playground-page";

type SearchParams = Record<string, string | string[] | undefined>;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export default async function WorkspacePlaygroundRoute({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const rawModelId = Array.isArray(params.model_id) ? params.model_id[0] : params.model_id;
  const rawDrModelId = Array.isArray(params.dr_model_id) ? params.dr_model_id[0] : params.dr_model_id;
  const rawDrSessionId = Array.isArray(params.dr_session_id) ? params.dr_session_id[0] : params.dr_session_id;
  const validModelId = rawModelId && UUID_PATTERN.test(rawModelId) ? rawModelId : "";
  const parsedDrModelId = rawDrModelId && UUID_PATTERN.test(rawDrModelId) ? rawDrModelId : "";
  const validDrSessionId = rawDrSessionId && UUID_PATTERN.test(rawDrSessionId) ? rawDrSessionId : "";
  const validDrModelId = parsedDrModelId && validDrSessionId ? parsedDrModelId : "";
  const rawDrMode = Array.isArray(params.dr_mode) ? params.dr_mode[0] : params.dr_mode;
  const rawCompositeRun = Array.isArray(params.composite_run_id) ? params.composite_run_id[0] : params.composite_run_id;
  const rawCompositeSession = Array.isArray(params.composite_session_id) ? params.composite_session_id[0] : params.composite_session_id;
  const compositeValid = Boolean(rawCompositeRun && rawCompositeSession && UUID_PATTERN.test(rawCompositeRun) && UUID_PATTERN.test(rawCompositeSession));
  const selectionError = rawModelId && !validModelId
    ? "The model link contains an invalid identifier. Choose a registered model version."
    : rawDrModelId && (!validDrModelId || !validDrSessionId)
      ? "The dimensionality reduction link is missing a valid model or dataset identifier."
      : rawCompositeRun && !compositeValid ? "The composite link needs valid run and dataset identifiers." : "";
  return (
    <ProtectedRoute>
      <ModelPlaygroundPage
        initialModelId={validModelId}
        initialDrModelId={validDrModelId}
        initialDrSessionId={validDrSessionId}
        initialDrMode={rawDrMode === "inverse_transform" ? "inverse_transform" : "transform"}
        initialCompositeRunId={compositeValid ? rawCompositeRun : ""}
        initialCompositeSessionId={compositeValid ? rawCompositeSession : ""}
        selectionError={selectionError}
      />
    </ProtectedRoute>
  );
}
