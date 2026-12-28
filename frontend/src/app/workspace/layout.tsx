import type { ReactNode } from "react";
import { ProtectedRoute } from "@/features/auth/protected-route";

// CR4-08: one guard for the whole workspace (agent included)
// instead of per-page wrapping that could be forgotten.
export default function WorkspaceLayout({ children }: { children: ReactNode }) {
  return <ProtectedRoute>{children}</ProtectedRoute>;
}
