"use client";
// The main interactive screen. It owns all state: which document is open,
// which tab is selected, and the result of each task.
//
// WHY state lives here and not in each tab: switching tabs unmounts the hidden
// tab's component. If the result lived inside it, it would be lost and the user
// would have to run it again. Keeping it in the parent ("lifting state up")
// means results survive tab switches.

import { useState } from "react";
import { api, ApiError, errorMessage } from "@/lib/api";
import type {
  ClausesResponse,
  DocumentInfo,
  RisksResponse,
  SimplifyResponse,
  SummaryResponse,
  TaskState,
} from "@/lib/types";
import AskPanel from "./AskPanel";
import DocumentList from "./DocumentList";
import { ClausesResult, RisksResult, SimplifyResult, SummaryResult } from "./ResultViews";
import TaskPanel from "./TaskPanel";
import UploadPanel from "./UploadPanel";

type Tab = "clauses" | "simplify" | "summary" | "risks";
const TABS: { id: Tab; label: string }[] = [
  { id: "clauses", label: "Clauses" },
  { id: "simplify", label: "Simplify" },
  { id: "summary", label: "Summary" },
  { id: "risks", label: "Red flags" },
];

const IDLE = { status: "idle" } as const;

export default function ContractWorkspace() {
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("clauses");
  const [clauses, setClauses] = useState<TaskState<ClausesResponse>>(IDLE);
  const [simplify, setSimplify] = useState<TaskState<SimplifyResponse>>(IDLE);
  const [summary, setSummary] = useState<TaskState<SummaryResponse>>(IDLE);
  const [risks, setRisks] = useState<TaskState<RisksResponse>>(IDLE);

  function openDocument(info: DocumentInfo | null, message: string | null = null) {
    setDoc(info);
    setNotice(message);
    setTab("clauses");
    setClauses(IDLE);
    setSimplify(IDLE);
    setSummary(IDLE);
    setRisks(IDLE);
  }

  // One generic runner for all tasks: set loading, call the API, store the
  // result or the error. Writing it once avoids four copies of the same logic.
  // docId is passed in (not read from `doc`) so it also works right after
  // upload, before React has re-rendered with the new document.
  async function run<T>(docId: string, call: (id: string) => Promise<T>, setState: (s: TaskState<T>) => void) {
    setState({ status: "loading" });
    try {
      setState({ status: "done", data: await call(docId) });
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        // The document was deleted (or belongs to another browser's user id).
        openDocument(null, "This document no longer exists. Please upload it again.");
        return;
      }
      setState({ status: "error", error: errorMessage(err) });
    }
  }

  function handleUploaded(info: DocumentInfo) {
    // From the saved-documents list a document may still be processing or
    // may have failed (Phase 8 background processing).
    if (info.status === "processing") {
      openDocument(null, `"${info.filename}" is still being processed. Try again in a few seconds.`);
      return;
    }
    if (info.status === "failed") {
      openDocument(null, `"${info.filename}" could not be processed: ${info.error ?? "unknown error"}`);
      return;
    }
    openDocument(info);
    // The clause list costs no LLM calls, so load it straight away. This runs
    // in an event handler (after the upload finished), not in a useEffect.
    void run(info.doc_id, api.clauses, setClauses);
  }

  if (!doc) {
    return (
      <div className="space-y-4">
        {notice && <p className="rounded-lg bg-amber-50 p-3 text-sm text-amber-800 dark:bg-amber-950 dark:text-amber-200">{notice}</p>}
        <UploadPanel onUploaded={handleUploaded} />
        <DocumentList onOpen={handleUploaded} />
      </div>
    );
  }

  const docId = doc.doc_id;
  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-zinc-200 bg-white px-5 py-3 dark:border-zinc-800 dark:bg-zinc-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="font-medium">{doc.filename}</p>
            <p className="text-xs text-zinc-500">
              {doc.page_count} pages · {doc.clause_count} {doc.split_method === "clauses" ? "clauses" : "sections"} ·{" "}
              {doc.characters.toLocaleString()} characters
              {doc.already_uploaded && " · saved earlier, stored results reused"}
            </p>
          </div>
          <button onClick={() => openDocument(null)} className="text-sm text-zinc-600 underline hover:text-zinc-900 dark:text-zinc-400">
            Upload another
          </button>
        </div>
        {doc.warnings.length > 0 && (
          <ul className="mt-3 space-y-1 text-sm text-amber-700 dark:text-amber-300">
            {doc.warnings.map((w) => (
              <li key={w}>⚠ {w}</li>
            ))}
          </ul>
        )}
      </div>

      <nav className="flex gap-1 border-b border-zinc-200 dark:border-zinc-800">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`-mb-px border-b-2 px-4 py-2 text-sm font-medium ${
              tab === t.id ? "border-zinc-900 dark:border-zinc-100" : "border-transparent text-zinc-500 hover:text-zinc-800"
            }`}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "clauses" && (
        <TaskPanel
          title="How the contract was split"
          description="Clauses found by ingestion, with numbers, headings and pages. No AI involved."
          state={clauses}
          onRun={() => run(docId, api.clauses, setClauses)}
          loadingText="Loading clauses..."
        >
          {(data) => <ClausesResult clauses={data.clauses} />}
        </TaskPanel>
      )}
      {tab === "simplify" && (
        <TaskPanel
          title="Plain-English version"
          description="Each clause rewritten for a non-lawyer, next to the original."
          state={simplify}
          onRun={() => run(docId, api.simplify, setSimplify)}
          loadingText={`Simplifying ${doc.clause_count} clauses...`}
        >
          {(data) => <SimplifyResult data={data} />}
        </TaskPanel>
      )}
      {tab === "summary" && (
        <TaskPanel
          title="Summary"
          description="Parties, duration, money, obligations and termination, built from every clause."
          state={summary}
          onRun={() => run(docId, api.summary, setSummary)}
          loadingText="Summarizing..."
        >
          {(data) => <SummaryResult data={data} />}
        </TaskPanel>
      )}
      {tab === "risks" && (
        <TaskPanel
          title="Red flags"
          description="Risky, one-sided or vague wording, clause by clause, with severity."
          state={risks}
          onRun={() => run(docId, api.risks, setRisks)}
          loadingText={`Checking ${doc.clause_count} clauses for risks...`}
        >
          {(data) => <RisksResult data={data} />}
        </TaskPanel>
      )}

      {/* key={doc_id}: a new document gives a fresh AskPanel with empty history */}
      <AskPanel key={docId} docId={docId} />
    </div>
  );
}
