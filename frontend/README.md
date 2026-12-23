# Contract Simplifier — frontend (Next.js)

The browser UI. It only talks to the FastAPI backend over HTTP; all AI work
happens in Python.

```
npm install      # first time only
npm run dev      # http://localhost:3000
```

The backend must be running on http://localhost:8000 (see the README in the
project root). To point at a different address, copy `.env.example` to
`.env.local` and change `NEXT_PUBLIC_API_URL`.

| Path | What it does |
| --- | --- |
| `app/page.tsx` | Home page (Server Component): header, footer, workspace |
| `components/ContractWorkspace.tsx` | Owns all state: document, tabs (Clauses, Simplify, Summary, Red flags), results |
| `components/AuthGate.tsx` | Sign-in / create-account form shown until there is a session |
| `components/UploadPanel.tsx` | PDF picker with quick client-side checks |
| `components/TaskPanel.tsx` | Run / loading / error / result frame for each tab |
| `components/ResultViews.tsx` | How Simplify, Summary and Red flags results look |
| `components/AskPanel.tsx` | Question form and answer history |
| `components/Markdown.tsx` | Safe rendering of model output (no HTML, no images) |
| `lib/api.ts` | Every call to the backend, with error handling |
| `lib/types.ts` | TypeScript copies of the backend's Pydantic models |
