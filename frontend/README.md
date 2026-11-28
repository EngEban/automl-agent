# AutoML Agent frontend

The frontend is a Next.js App Router application using React, TypeScript, Tailwind CSS, and Lucide React. It includes authentication, the dashboard, dataset exploration, the AI workspace, run monitoring, results, reports, and AI provider settings. The design-system preview is available during development.

## Requirements

- Node.js 24 or later.
- npm 11.12.1. Exact direct dependency versions are pinned in package.json; keep the generated package-lock.json with the manifest after installation.

After dependencies are installed, start the development server from this directory:

    npm.cmd run dev -- --hostname 127.0.0.1 --port 3000

Open http://localhost:3000 to use the app. Open http://localhost:3000/design-preview to inspect the design system; that route returns not found outside development.

Copy .env.example to .env.local to configure the API client. NEXT_PUBLIC_API_BASE_URL is the single frontend backend-origin variable (the development default is http://localhost:8100); the API client adds the existing /api prefix. It is not a secret and is required in production. The client accepts a bearer token per request because the backend returns Authorization bearer tokens and does not set an authentication cookie. It does not persist tokens.

For the current API contracts, use docs/API.md and the Pydantic schemas under backend/app/schemas. Cross-origin browser requests also require the backend CORS_ORIGINS setting to allow http://localhost:3000.

## Checks

    npm run typecheck
    npm run lint
    npm run build

There is no frontend test framework in this repository yet, so no component test dependency was added.
