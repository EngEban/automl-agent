import type { Metadata } from "next";
import { AIProviderSettingsPage } from "@/features/settings/ai-providers/ai-provider-settings-page";

export const metadata: Metadata = { title: "AI Providers" };

export default function AIProviderSettingsRoute() {
  return (
    <>
      <AIProviderSettingsPage />
    </>
  );
}
