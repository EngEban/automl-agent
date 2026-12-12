# Unified Dataset Picker & Recent Suggestions Design

**Date:** 2026-12-08

**Goal:** Provide one owner-scoped dataset picker that offers the five most recently used Dataset Sessions, searches every owned session, and lets a user dismiss a recent suggestion without deleting any dataset data.

## Decisions

- A Dataset Session UUID is the only dataset identity. Names, filenames, and source metadata are display/search data only.
- Add a `session_recent_usage` table keyed by `(user_id, session_id)` with nullable `last_used_at` and `dismissed_at` timestamps. A composite foreign key to `(sessions.id, sessions.user_id)` preserves ownership at the data layer; cascading deletion follows an existing session deletion, but the picker itself never deletes sessions.
- A selection/use operation updates `last_used_at` and clears `dismissed_at`. Opening the picker and searching never update usage.
- Recent suggestions include rows with a non-null `last_used_at` where `dismissed_at` is null or older than `last_used_at`, ordered by `last_used_at DESC, session_id ASC`, capped at five.
- Removing a suggestion only sets `dismissed_at`; the session remains in the owner-scoped search and list endpoints. Using it again clears the dismissal and makes it recent.
- Existing `/sessions` pagination remains the all-session search/list surface, extended with an owner-scoped `search` parameter. `/sessions/recommendations` becomes the five-item recent-suggestion surface, preserving its existing route contract.
- Add owner-checked `POST /sessions/{session_id}/use` and `DELETE /sessions/{session_id}/recent` operations. A missing or foreign session returns the same not-found behavior used by existing session access routes.
- The frontend gets one `DatasetPicker` component and one picker API module. Agent Workspace, report generation, and Results use it only where they already select a session. URL/run context behavior remains owned by the parent page.
- The migration is a single reversible revision after the current Alembic head. It seeds `last_used_at` from each owner’s latest existing analysis run so established usage is not lost, then future picker use updates the timestamp. It is tested on a dedicated database and is not applied to the main application database.

## Backend shape

`SessionRecentUsage` is an ORM model with:

- `user_id` UUID FK to `users.id`
- `session_id` UUID FK to `sessions.id`
- `last_used_at` timezone-aware nullable timestamp
- `dismissed_at` timezone-aware nullable timestamp
- composite primary key `(user_id, session_id)`
- composite FK `(session_id, user_id)` to the existing unique session ownership key
- owner/recency index covering `(user_id, last_used_at, session_id)`

CRUD helpers always constrain both the session and usage row to the authenticated owner. The use operation is an upsert/update in one transaction; dismissal updates only the usage row. Search uses the existing session ID, name, and source type fields and returns distinct Session rows by Session ID.

## Frontend behavior

The shared picker displays a Recent section with at most five unique Session IDs, a search field for all owner sessions, and selection controls. Selecting a result calls the use endpoint before notifying the parent. Dismissal requires confirmation, calls the recent-dismissal endpoint, and refreshes recents. Any successful use also refreshes recents, so a dismissed session immediately returns to the list.

The picker accepts the current selected session and optional selected-session metadata so deep-linked sessions remain visible even when they are not in the initial recent/search response. Parent callbacks continue to control report run context and results run scope.

## Verification

Backend tests cover owner isolation, five-item ordering, uniqueness by Session ID, search, dismissal without deletion, re-use clearing dismissal, and invalid transitions. Frontend tests cover recent rendering/order, search result selection, use/removal requests, and preserving a selected session. Migration verification runs Alembic upgrade/downgrade on a dedicated disposable test database when configured. Focused pytest, frontend tests, TypeScript checking, and `git diff --check` are required.
