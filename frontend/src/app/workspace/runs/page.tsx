import { ProtectedRoute } from "@/features/auth/protected-route";
import { RunsHistoryPage } from "@/features/runs/runs-history-page";

export default function WorkspaceRunsRoute() {
  return (
    <ProtectedRoute>
      <RunsHistoryPage />
    </ProtectedRoute>
  );
}
