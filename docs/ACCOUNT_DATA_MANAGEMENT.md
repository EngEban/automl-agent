# Account and data management

## Data export

The account export is a JSON metadata export scoped through the authenticated user's ownership. It includes safe account fields, dataset and external-source metadata, analysis run status and timing, registered model metadata, artifact type and availability, and AI provider profile metadata. It does not include chat history, push subscription tokens, password hashes, access or refresh tokens, provider credentials (raw or encrypted), or filesystem paths. A separate archive export (`GET /api/auth/account/export/archive`) additionally bundles the user's owned dataset/model/report files.

## Account deactivation

Deactivation requires the current password and the exact confirmation `DEACTIVATE`. It is refused while the user has queued, running, cancelling, or waiting analysis runs. A shared user-row lock serializes deactivation with both chat and legacy analysis run creation.

Successful deactivation revokes all refresh sessions, clears stored provider credential ciphertext and assignments, clears the push subscription, and disables sign-in. Dataset records, analysis history, models, reports, and files are retained after deactivation. Permanent deletion is a separate flow (`POST /api/auth/account/delete`) that removes the account and its owned storage. Credentials previously entered at an external provider remain active there and must be revoked with that provider.

Dataset imports that were already parsing when deactivation occurs may finish parsing, but their final persistence takes the same user-row lock and is rejected after deactivation; the existing import cleanup path removes temporary files and recovery markers.

Google-only accounts cannot reauthenticate with a local password in this flow and must contact support. No Google reauthentication flow is added here.
Email changes are not allowed for accounts linked to Google because the existing login flow identifies linked accounts by email and has no safe email-relink operation.

The deactivation timestamp requires Alembic revision `a91c6e4f2d70_add_account_deactivation`; this project change adds the migration but does not apply it. Deployments must apply the migration through their normal reviewed migration procedure before serving the updated account routes.
