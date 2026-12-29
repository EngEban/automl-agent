import type { Metadata } from "next";
import { SupportPage } from "@/features/legal/legal-page";

export const metadata: Metadata = { title: "Support" };

export default function SupportRoute() {
  return <SupportPage />;
}
