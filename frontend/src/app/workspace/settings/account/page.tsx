import type { Metadata } from "next";
import { AccountSettingsPage } from "@/features/account/account-settings-page";

export const metadata: Metadata = { title: "Account & Security" };

export default function AccountSettingsRoute() {
  return <div data-hide-on-desktop><AccountSettingsPage /></div>;
}
