import { apiRequest } from "@/lib/api/client";
import { assertArray, assertFields } from "@/lib/api/response-validation";

// FE-M3: provider settings carry credential state; validate shapes.
const validateProfile = (value: unknown) => assertFields(value, {
  id: "nonempty-string", display_name: "string", provider_id: "nonempty-string",
  model_identifier: "string", configuration: "object",
  credential_configured: "boolean", capability_status: "object",
});
import type {
  AgentRole,
  ProviderAssignment,
  ProviderCatalogResponse,
  ProviderConnectionTest,
  ProviderProfile,
  ProviderProfileCreate,
  ProviderProfileUpdate,
} from "./types";

const providerPath = "settings/ai-providers";

export function getProviderCatalog(token: string, signal?: AbortSignal): Promise<ProviderCatalogResponse> {
  return apiRequest(`${providerPath}/catalog`, {
    token, signal,
    validateResponse: (value) => assertFields(value, { providers: "array" }),
  });
}

export function listProviderProfiles(token: string, signal?: AbortSignal): Promise<ProviderProfile[]> {
  return apiRequest(`${providerPath}/profiles`, {
    token, signal, validateResponse: (value) => assertArray(value),
  });
}

export function createProviderProfile(
  token: string,
  payload: ProviderProfileCreate,
): Promise<ProviderProfile> {
  return apiRequest(`${providerPath}/profiles`, {
    token, method: "POST", body: payload, validateResponse: validateProfile,
  });
}

export function updateProviderProfile(
  token: string,
  profileId: string,
  payload: ProviderProfileUpdate,
): Promise<ProviderProfile> {
  return apiRequest(`${providerPath}/profiles/${encodeURIComponent(profileId)}`, {
    token,
    method: "PATCH",
    body: payload,
    validateResponse: validateProfile,
  });
}

export function deleteProviderProfile(token: string, profileId: string): Promise<void> {
  return apiRequest(`${providerPath}/profiles/${encodeURIComponent(profileId)}`, {
    token,
    method: "DELETE",
  });
}

export function replaceProviderCredential(
  token: string,
  profileId: string,
  credential: string,
): Promise<ProviderProfile> {
  return apiRequest(`${providerPath}/profiles/${encodeURIComponent(profileId)}/credential`, {
    token,
    method: "PUT",
    body: { credential },
    validateResponse: validateProfile,
  });
}

export function removeProviderCredential(token: string, profileId: string): Promise<ProviderProfile> {
  return apiRequest(`${providerPath}/profiles/${encodeURIComponent(profileId)}/credential`, {
    token,
    method: "DELETE",
    validateResponse: validateProfile,
  });
}

export function testProviderConnection(
  token: string,
  profileId: string,
): Promise<ProviderConnectionTest> {
  return apiRequest(`${providerPath}/profiles/${encodeURIComponent(profileId)}/test-connection`, {
    token,
    method: "POST",
    timeoutMs: 75_000,
    validateResponse: (value) => assertFields(value, {
      status: "nonempty-string", message: "string", capabilities: "object",
    }),
  });
}

export function listProviderAssignments(
  token: string,
  signal?: AbortSignal,
): Promise<ProviderAssignment[]> {
  return apiRequest(`${providerPath}/assignments`, {
    token, signal, validateResponse: (value) => assertArray(value),
  });
}

export function setProviderAssignment(
  token: string,
  agentRole: AgentRole,
  profileId: string,
): Promise<ProviderAssignment> {
  return apiRequest(`${providerPath}/assignments/${encodeURIComponent(agentRole)}`, {
    token,
    method: "PUT",
    body: { profile_id: profileId },
    validateResponse: (value) => assertFields(value, {
      agent_role: "nonempty-string", profile_id: "nonempty-string",
      profile: "object", unverified_capabilities: "array",
    }),
  });
}
