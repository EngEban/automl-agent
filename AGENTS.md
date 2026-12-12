# Repository guidance

- Inspect the current source, route registrations, schemas, manifests, and tests before relying on documentation or historical plans.
- Preserve all existing uncommitted changes, untracked files, and deletions. Do not revert, overwrite, or clean work that is not part of the requested task.
- Do not run destructive Git commands. Do not stage or commit unless explicitly instructed.
- Keep changes focused; avoid unrelated refactoring and application behavior changes when the task is documentation-only.
- Run focused tests and checks after implementation changes, and report the exact commands/results. Do not claim verification that was not performed.
- Keep FastAPI/Pydantic contracts, frontend API clients/types, and documentation synchronized.
- Treat Alembic migrations as persistent data changes: add new revisions, preserve applied history, inspect upgrade/downgrade operations, and require a verified backup before changing an existing database.
- Never expose credentials, access/refresh tokens, user datasets, model artifacts, or encryption/signing keys. Do not put secrets in tracked examples or frontend public environment variables.
- Treat `backend/storage`, database volumes, historical plans/specifications, and user artifacts as user data. Do not clean or reset them as routine work.

Start with [README.md](README.md), then use [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/API.md](docs/API.md), [docs/AGENT.md](docs/AGENT.md), and [docs/SETUP.md](docs/SETUP.md) for area-specific context. Contribution and security expectations are in [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
