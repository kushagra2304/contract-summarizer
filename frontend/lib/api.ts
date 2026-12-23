// Every call the frontend makes to the FastAPI backend lives in this file.
// WHY one file: the base URL, error handling and types are written once, and
// components just call `api.summary(docId)` without knowing about fetch.

import type {
  AskResponse,
  ClausesResponse,
  DocumentInfo,
  DocumentList,
  HistoryTurn,
  RisksResponse,
  SimplifyResponse,
  SummaryResponse,
} from "./types";

// NEXT_PUBLIC_ variables are copied into the browser bundle at build time, so
// this must never hold a secret. It is only the backend's address.
// Set it in frontend/.env.local; the default fits local development.
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status; // 0 = network error (backend not reachable)
  }
}

// The session token from sign-in, sent with every request. It is kept in
// localStorage so a page reload stays signed in; the server can revoke it.
const TOKEN_KEY = "contract-simplifier-token";
const listeners = new Set<() => void>();
let memoryToken: string | null = null; // used when storage is blocked

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return memoryToken;
  }
}

function setToken(token: string | null) {
  memoryToken = token;
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    // storage blocked: this tab keeps the token in memory
  }
  listeners.forEach((notify) => notify());
}

/** Calls `notify` when the token changes, here or in another tab. */
export function subscribeToken(notify: () => void): () => void {
  listeners.add(notify);
  window.addEventListener("storage", notify);
  return () => {
    listeners.delete(notify);
    window.removeEventListener("storage", notify);
  };
}

async function toApiError(res: Response): Promise<ApiError> {
  // FastAPI sends errors as {"detail": "..."} (a string for HTTPException,
  // a list of problems for validation errors).
  let message = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    // body was not JSON; keep the status text
  }
  return new ApiError(message, res.status);
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch {
    // fetch only throws when no response arrived at all: server down, wrong
    // URL, or the browser blocked it (for example a CORS misconfiguration).
    throw new ApiError(`Cannot reach the API at ${API_URL}. Is the backend running?`, 0);
  }
  // Session expired or revoked: forget it, which brings back the sign-in form.
  // Compare first, so a late reply can't sign out a newer session.
  if (res.status === 401 && token && getToken() === token) setToken(null);
  return res;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await send(path, init);
  if (!res.ok) throw await toApiError(res);
  // 204 No Content (e.g. after DELETE) has no body to parse.
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  async signIn(mode: "login" | "register", username: string, password: string): Promise<void> {
    const res = await request<{ token: string }>(`/auth/${mode}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    setToken(res.token);
  },

  async logout(): Promise<void> {
    try {
      await request<void>("/auth/logout", { method: "POST" });
    } catch {
      // Offline: still sign out here; the server session expires by itself.
    }
    setToken(null);
  },

  listDocuments(): Promise<DocumentList> {
    return request("/documents");
  },

  getDocument(docId: string): Promise<DocumentInfo> {
    return request(`/documents/${docId}`);
  },

  deleteDocument(docId: string): Promise<void> {
    return request(`/documents/${docId}`, { method: "DELETE" });
  },

  /** Upload, then poll until processing finishes (Phase 8: the API answers
   *  202 "processing" and parses + embeds in the background). */
  async uploadAndWait(file: File, onProgress?: (message: string) => void): Promise<DocumentInfo> {
    const uploaded = await api.upload(file);
    let doc = uploaded;
    const started = Date.now();
    while (doc.status === "processing") {
      onProgress?.(`Processing ${doc.page_count} page${doc.page_count === 1 ? "" : "s"}: reading and indexing clauses...`);
      if (Date.now() - started > 5 * 60_000) throw new ApiError("Processing is taking too long. Try again later.", 0);
      await new Promise((resolve) => setTimeout(resolve, 1500));
      doc = await api.getDocument(doc.doc_id);
    }
    if (doc.status === "failed") throw new ApiError(doc.error ?? "Processing failed.", 422);
    // GET /documents/{id} always says already_uploaded=true (it is reopening a
    // saved document); keep what the upload itself said.
    return { ...doc, already_uploaded: uploaded.already_uploaded };
  },

  upload(file: File): Promise<DocumentInfo> {
    // FormData = multipart/form-data, the format FastAPI's UploadFile expects.
    // Don't set Content-Type yourself: the browser adds the multipart boundary.
    const form = new FormData();
    form.append("file", file);
    return request<DocumentInfo>("/documents", { method: "POST", body: form });
  },

  clauses(docId: string): Promise<ClausesResponse> {
    // GET: no LLM involved, cheap and safe to repeat.
    return request(`/documents/${docId}/clauses`);
  },

  simplify(docId: string): Promise<SimplifyResponse> {
    return request(`/documents/${docId}/simplify`, { method: "POST" });
  },

  risks(docId: string): Promise<RisksResponse> {
    return request(`/documents/${docId}/risks`, { method: "POST" });
  },

  summary(docId: string): Promise<SummaryResponse> {
    return request(`/documents/${docId}/summary`, { method: "POST" });
  },

  ask(docId: string, question: string, history: HistoryTurn[] = []): Promise<AskResponse> {
    return request(`/documents/${docId}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
    });
  },

  /** Same as ask(), but streamed (Server-Sent Events) so progress can be shown.
   *  WHY fetch and not EventSource: EventSource only does GET, without a body
   *  or our Authorization header. */
  async askStream(
    docId: string,
    question: string,
    history: HistoryTurn[],
    onStatus: (message: string) => void,
  ): Promise<AskResponse> {
    const res = await send(`/documents/${docId}/ask/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
    });
    if (!res.ok || !res.body) throw await toApiError(res);

    // An SSE stream is text: events separated by a blank line, each with
    // "event: <name>" and "data: <json>" lines. Network chunks can split an
    // event anywhere, so we buffer until we see the blank line.
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      let end: number;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const event = /^event: (.*)$/m.exec(block)?.[1];
        const data = JSON.parse(/^data: (.*)$/m.exec(block)?.[1] ?? "null");
        if (event === "status") onStatus(data.message);
        else if (event === "result") return data as AskResponse;
        else if (event === "error") throw new ApiError(data.detail, data.status);
      }
    }
    throw new ApiError("The answer stream ended unexpectedly.", 0);
  },
};

/** Turn any thrown value into a message for the UI. */
export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return "Something went wrong.";
}
