import type { Metadata } from "next";
import { PrivacyPage } from "@/features/legal/legal-page";

export const metadata: Metadata = { title: "Privacy" };

export default function PrivacyRoute() {
  return <PrivacyPage />;
}
