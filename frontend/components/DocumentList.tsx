"use client";
// "Your documents": contracts uploaded earlier from this browser. Possible since
// Phase 2, because documents are stored in SQLite + Qdrant instead of memory.

import { useEffect, useState } from "react";
import { api, errorMessage } from "@/lib/api";
import type { DocumentInfo } from "@/lib/types";

export default function DocumentList({ onOpen }: { onOpen: (doc: DocumentInfo) => void }) {
  const [docs, setDocs] = useState<DocumentInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Load once when the list appears. The state is set only after the request
  // finishes (inside the async function), never synchronously in the effect.
  // `cancelled` stops a late response from updating a list that has gone.
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const res = await api.listDocuments();
        if (!cancelled) setDocs(res.documents);
      } catch (err) {
        if (!cancelled) setError(errorMessage(err));
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  async function remove(doc: DocumentInfo) {
    if (!window.confirm(`Delete "${doc.filename}" and all its results?`)) return;
    try {
      await api.deleteDocument(doc.doc_id);
      setDocs((prev) => (prev ?? []).filter((d) => d.doc_id !== doc.doc_id));
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  if (error) return <p className="text-sm text-red-600">{error}</p>;
  if (docs === null) return <p className="text-sm text-zinc-500">Loading your documents...</p>;
  if (docs.length === 0) return null;

  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
      <h2 className="text-lg font-semibold">Your documents</h2>
      <ul className="mt-3 divide-y divide-zinc-200 dark:divide-zinc-800">
        {docs.map((d) => (
          <li key={d.doc_id} className="flex flex-wrap items-center justify-between gap-2 py-2">
            <button onClick={() => onOpen(d)} className="text-left text-sm font-medium hover:underline">
              {d.filename}
              <span className="ml-2 text-xs font-normal text-zinc-500">
                {new Date(d.created_at * 1000).toLocaleDateString()} · {d.clause_count} clauses
                {d.status !== "ready" && ` · ${d.status}`}
              </span>
            </button>
            <button onClick={() => remove(d)} className="text-xs text-zinc-500 hover:text-red-600">
              Delete
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
