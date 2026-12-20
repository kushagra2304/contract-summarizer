"use client";
// Questions answered from retrieved clauses, with citations (Phases 3-4).

import { useState, type FormEvent } from "react";
import { api, errorMessage } from "@/lib/api";
import type { AskResponse, CitationOut, HistoryTurn } from "@/lib/types";
import Markdown from "./Markdown";

const MAX_QUESTION = 500; // same limit as AskRequest in app/api/schemas.py
const HISTORY_TURNS = 4; // earlier turns sent for follow-up rewriting (backend allows 6)

function pages(c: { page_start: number; page_end: number }): string {
  return c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}–${c.page_end}`;
}

function Citation({ c }: { c: CitationOut }) {
  return (
    <li className="text-sm">
      <span className="font-medium">
        [{c.source_id}] {c.label}
      </span>{" "}
      <span className="text-xs text-zinc-500">{pages(c)}</span>
      {/* An unverified quote was not found in the cited clause (Phase 6). */}
      {!c.verified && <span className="ml-2 text-xs text-amber-700">quote not found in clause</span>}
      <blockquote className="mt-1 border-l-2 border-zinc-300 pl-3 italic text-zinc-600 dark:border-zinc-700 dark:text-zinc-400">
        {c.quote}
      </blockquote>
    </li>
  );
}

function AnswerCard({ item }: { item: AskResponse }) {
  return (
    <li className="border-t border-zinc-200 pt-4 dark:border-zinc-800">
      <p className="text-sm font-medium">{item.question}</p>
      {item.search_query !== item.question && (
        <p className="text-xs text-zinc-500">Searched for: {item.search_query}</p>
      )}
      <div className={`mt-2 text-sm ${item.found ? "" : "text-zinc-500"}`}>
        <Markdown>{item.answer}</Markdown>
      </div>
      {item.notice && <p className="mt-2 rounded bg-amber-50 p-2 text-xs text-amber-800 dark:bg-amber-950 dark:text-amber-200">{item.notice}</p>}
      {item.citations.length > 0 && <ul className="mt-3 space-y-2">{item.citations.map((c, i) => <Citation key={i} c={c} />)}</ul>}
      {item.sources.length > 0 && (
        <details className="mt-3">
          <summary className="cursor-pointer text-xs text-zinc-500">
            {item.sources.length} clauses were searched to answer this
          </summary>
          <ul className="mt-2 space-y-2">
            {item.sources.map((s) => (
              <li key={s.source_id} className="rounded border border-zinc-200 p-2 text-xs dark:border-zinc-800">
                <span className="font-medium">
                  [{s.source_id}] {s.label}
                </span>{" "}
                · {pages(s)}
                {s.rerank_score !== null && ` · relevance ${s.rerank_score.toFixed(2)}`}
                <p className="mt-1 line-clamp-3 whitespace-pre-wrap text-zinc-600 dark:text-zinc-400">{s.text}</p>
              </li>
            ))}
          </ul>
        </details>
      )}
    </li>
  );
}

export default function AskPanel({ docId }: { docId: string }) {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<AskResponse[]>([]); // newest first
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<string | null>(null); // Phase 8: streamed status
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault(); // stop the browser's default form submit (page reload)
    const q = question.trim();
    if (!q || busy) return;
    setBusy(true);
    setError(null);
    // The last few turns, oldest first, so the backend can rewrite follow-ups.
    const turns: HistoryTurn[] = history
      .slice(0, HISTORY_TURNS)
      .reverse()
      .map((h) => ({ question: h.question, answer: h.answer }));
    try {
      // Streamed: the backend reports each step ("Searching the contract...").
      const answer = await api.askStream(docId, q, turns, setProgress);
      setHistory((prev) => [answer, ...prev]);
      setQuestion("");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
      setProgress(null);
    }
  }

  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
      <h2 className="text-lg font-semibold">Ask about this contract</h2>
      <p className="text-sm text-zinc-500">Answers come only from the contract, with the clause and page they rely on.</p>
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
          {busy ? "Searching..." : "Ask"}
        </button>
      </form>
      {busy && progress && <p className="mt-3 animate-pulse text-sm text-zinc-500">{progress}</p>}
      {error && <p className="mt-3 text-sm text-red-600">{error}</p>}
      <ul className="mt-5 space-y-4">
        {history.map((item, i) => (
          <AnswerCard key={history.length - i} item={item} />
        ))}
      </ul>
    </section>
  );
}
