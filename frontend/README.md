# Melyron Frontend

The frontend is a Next.js App Router application built with React, TypeScript, Tailwind CSS, and Lucide React. Pages and layouts live under `src/app`; feature workflows live under `src/features`. The package pins Next.js 16.4.6, React 19.3.1, Tailwind CSS 4.3.5, and TypeScript 5.9.3. The manifest requires Node.js 24 or later and declares npm 11.12.1.

## Configure the API

Copy `.env.example` to `.env.local` only if the destination does not already exist. Set:

- `NEXT_PUBLIC_API_BASE_URL` to the backend origin. Local development defaults to `http://localhost:8100`.
- In production, set this value to the public backend origin; the API client rejects a missing or invalid production URL.

The typed API client in `src/lib/api/client.ts` adds `/api` if it is not already present, sends JSON or multipart requests, supports cancellation/timeouts and upload progress, and normalizes API errors. Authenticated downloads use the same API base.

## Authentication behavior

The frontend's `AuthProvider` keeps the short-lived access token in memory and passes it to protected API calls as a bearer token. It does not persist the access token in browser storage. Fetch requests include credentials so the backend can restore and refresh the server-tracked session cookies; modifying requests forward the CSRF cookie value in the request header. On an eligible `401`, the API client coordinates a refresh and retries the request once. A confirmed invalid session clears local auth state.

Registration requires email verification before sign-in. Optional Google sign-in uses the backend redirect/callback flow. Cross-origin deployments must configure backend CORS origins and cookie/HTTPS settings to match the frontend/API topology. See [API reference](../docs/API.md) and [Setup](../docs/SETUP.md).

## Development

~~~powershell
# From frontend/
npm ci
npm.cmd run dev -- --hostname 127.0.0.1 --port 3000
~~~

The design preview route is available only in development at `/design-preview`.

## Tests and checks

Frontend tests use Node.js's built-in test runner through the `test` npm script. They cover pure state logic plus real component render tests (`tests/component-render.test.mjs`, server-rendered HTML/ARIA assertions without an extra test dependency):

~~~powershell
npm test
~~~

Playwright e2e (`e2e/infrastructure.spec.ts`, `e2e/accessibility.spec.ts` with desktop + mobile projects) runs against the isolated e2e compose stack; the same suite runs in the CI `e2e` job; see `docs/operations/CI_MANUAL_CHANGES.md` for the verified CI state.

Available npm checks and build commands are:

~~~powershell
npm run lint
npm run typecheck
npm run build
npm run start
~~~

`npm run build` creates a production Next.js build; `npm run start` serves that build. These commands are defined in `package.json`.
