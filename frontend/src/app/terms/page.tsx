import type { Metadata } from "next";
import { TermsPage } from "@/features/legal/legal-page";

export const metadata: Metadata = { title: "Terms" };

export default function TermsRoute() {
  return <TermsPage />;
}
