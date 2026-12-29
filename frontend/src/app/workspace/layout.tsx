import type { Metadata } from "next";
import type { ReactNode } from "react";
import { ProtectedRoute } from "@/features/auth/protected-route";

// FRESH-F5: authenticated workspace must never be indexed, even
// if a crawler reaches it past robots.txt.
export const metadata: Metadata = {
  robots: { index: false, follow: false },
};

// CR4-08: one guard for the whole workspace (agent included)
// instead of per-page wrapping that could be forgotten.
export default function WorkspaceLayout({ children }: { children: ReactNode }) {
  return <ProtectedRoute>{children}</ProtectedRoute>;
}
