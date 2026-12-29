import type { Metadata } from "next";
import { AgentWorkspacePage } from "@/features/agent-workspace/agent-workspace-page";

export const metadata: Metadata = { title: "Agent Workspace" };

export default function WorkspaceAgentRoute() {
  return <AgentWorkspacePage />;
}
