"use client";

import { useState, type FormEvent } from "react";
import { api, errorMessage } from "@/lib/api";
import type { AskResponse } from "@/lib/types";
import Markdown from "./Markdown";

const MAX_QUESTION = 500; // same limit as AskRequest in app/api/schemas.py

export default function AskPanel({ docId }: { docId: string }) {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<AskResponse[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    // Stop the browser's default form submit, which would reload the page.
    e.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    setBusy(true);
    setError(null);
    try {
      const answer = await api.ask(docId, q);
      setHistory((prev) => [answer, ...prev]); // newest first
      setQuestion("");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
      <h2 className="text-lg font-semibold">Ask about this contract</h2>
      <form onSubmit={handleSubmit} className="mt-3 flex gap-2">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={MAX_QUESTION}
          placeholder="e.g. What is the notice period for termination?"
          className="flex-1 rounded-lg border border-zinc-300 bg-transparent px-3 py-2 text-sm outline-none focus:border-zinc-500 dark:border-zinc-700"
        />
        <button
          type="submit"
          disabled={busy || !question.trim()}
          className="rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
        >
          {busy ? "Thinking..." : "Ask"}
        </button>
      </form>
      {error && <p className="mt-3 text-sm text-red-600">{error}</p>}

      <ul className="mt-5 space-y-4">
        {history.map((item, i) => (
          <li key={history.length - i} className="border-t border-zinc-200 pt-4 dark:border-zinc-800">
            <p className="text-sm font-medium">{item.question}</p>
            <div className="mt-1 text-sm">
              <Markdown>{item.answer}</Markdown>
            </div>
            {item.truncated && (
              <p className="mt-1 text-xs text-amber-700">Only the start of a long contract was searched until Phase 3 adds retrieval.</p>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
