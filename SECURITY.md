# Melyron Security Policy

## Report a vulnerability privately

Please do not include vulnerability details in a public issue or pull request.

If GitHub's **Report a vulnerability** option is available for this repository, use it to send a private report. This project does not claim that GitHub Private Vulnerability Reporting is enabled. If the option is unavailable, use a private contact route listed on the repository owner's or maintainer's GitHub profile, or ask a maintainer through a non-public channel how to submit the report.

Include enough detail to reproduce and assess the issue: affected area, prerequisites, impact, and a minimal proof of concept. Redact credentials, personal data, and dataset contents. Do not attach secrets or exploit material to public discussions.

## Responsible disclosure

Give maintainers a reasonable opportunity to investigate and address a report before public disclosure. Coordinate publication timing with the maintainers. Avoid accessing, changing, or retaining data that is not yours; stop testing once you have enough evidence to explain the issue.

This policy does not promise a response time or define a supported-version window. If a report concerns an immediate risk to users, state that clearly in the private report.

## Security-sensitive data

Treat access and refresh tokens, OAuth client secrets, provider credentials, signing/encryption keys, uploaded datasets, generated model artifacts, and database backups as sensitive. Do not publish them in issues, logs, screenshots, or example configuration. Keep real credentials in a local or managed secret store, and never commit real values to `.env`, `.env.example`, or frontend public environment variables.

When reporting a suspected exposure, do not reproduce or redistribute the exposed secret. Identify the file or channel and the relevant time/context, and let maintainers coordinate containment.
