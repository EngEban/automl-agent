import { ProtectedRoute } from "@/features/auth/protected-route";
import { ModelRegistryPage } from "@/features/models/model-registry-page";

type SearchParams = Record<string, string | string[] | undefined>;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export default async function WorkspaceModelsRoute({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const rawRunId = Array.isArray(params.run_id) ? params.run_id[0] : params.run_id;
  const initialRunId = rawRunId && UUID_PATTERN.test(rawRunId) ? rawRunId : undefined;

  return (
    <ProtectedRoute>
      <ModelRegistryPage key={initialRunId ?? "all-runs"} initialRunId={initialRunId} />
    </ProtectedRoute>
  );
}
