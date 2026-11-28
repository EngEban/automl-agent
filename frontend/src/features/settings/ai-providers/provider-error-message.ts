const SAFE_PROVIDER_MESSAGES: Record<string, string> = {
  connection_test_required: "Test this provider profile successfully before assigning it.",
  credential_required: "Configure a provider credential before assigning this profile.",
  incompatible_capabilities: "The tested model does not support the capabilities required by this Agent role.",
  invalid_configuration: "Review the provider configuration values and try again.",
  invalid_display_name: "Enter a non-empty printable profile name.",
  invalid_endpoint: "Check the endpoint URL and try again.",
  invalid_model_identifier: "Enter a non-empty printable model identifier.",
  provider_profile_assigned: "Clear the Agent assignments before removing this provider profile.",
  provider_profile_changed_during_test: "The profile changed during its connection test. Test it again.",
  provider_profile_not_found: "This provider profile is no longer available. Refresh the settings and try again.",
  sensitive_configuration_rejected: "Credentials must be entered in the encrypted credential field.",
  unsupported_configuration_option: "Remove configuration options that are not supported by this provider.",
  endpoint_dns_failed: "The endpoint hostname could not be resolved. Check the endpoint and try again.",
  endpoint_dns_timeout: "Endpoint DNS resolution timed out. Try again later.",
  private_destination: "The endpoint resolves to a destination that is not allowed.",
  unsafe_endpoint: "This endpoint resolves to a reserved internal destination.",
  https_required: "Remote provider endpoints must use HTTPS.",
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function providerErrorMessage(error: unknown, secret = ""): string {
  let message = "The request could not be completed. Please try again.";
  const errorName = error instanceof Error ? error.name : "";
  if (errorName === "ApiTimeoutError") {
    message = "The request timed out. Check the service connection and try again.";
  } else if (errorName === "ApiNetworkError" && error instanceof Error) {
    message = error.message;
  } else if (
    error instanceof Error
    && errorName === "ApiError"
    && "status" in error
    && typeof error.status === "number"
    && "body" in error
  ) {
    const status = error.status;
    const body = isRecord(error.body) ? error.body : undefined;
    const detail = body && isRecord(body.detail) ? body.detail : undefined;
    const detailCode = detail && typeof detail.code === "string" ? detail.code : undefined;
    const safeProviderMessage = detailCode ? SAFE_PROVIDER_MESSAGES[detailCode] : undefined;
    if (safeProviderMessage) message = safeProviderMessage;
    else if (status === 401) message = "Your sign-in has expired. Sign in again to manage AI providers.";
    else if (status === 403) message = "You do not have permission to manage this provider.";
    else if (status === 409 || status === 422) message = error.message;
    else if (status >= 500) message = "The provider service is temporarily unavailable. Please try again.";
    else message = error.message;
  }
  return secret ? message.split(secret).join("[redacted]") : message;
}
