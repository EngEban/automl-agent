"use client";

import { AccountSettingsPage } from "@/features/account/account-settings-page";
import { ProtectedRoute } from "@/features/auth/protected-route";

export default function AccountSettingsRoute() {
  return <ProtectedRoute><AccountSettingsPage /></ProtectedRoute>;
}
