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
  const validModelId = rawModelId && UUID_PATTERN.test(rawModelId) ? rawModelId : "";
  const selectionError = rawModelId && !validModelId
    ? "The model link contains an invalid identifier. Choose a registered model version."
    : "";
  return (
    <ProtectedRoute>
      <ModelPlaygroundPage initialModelId={validModelId} selectionError={selectionError} />
    </ProtectedRoute>
  );
}
