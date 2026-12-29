import type { Metadata } from "next";
import "./dashboard-visuals.css";

import { DashboardPage } from "@/features/dashboard/dashboard-page";

export const metadata: Metadata = { title: "Workspace" };

export default function WorkspacePage() {
  return <><DashboardPage /></>;
}
