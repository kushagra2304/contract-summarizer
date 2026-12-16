// How each task's result is displayed. Pure display components: they receive
// data as props and hold no state, which makes them easy to read and test.
import type { ReactNode } from "react";
import Markdown from "./Markdown";
import type { ClauseInfo, ClauseText, RisksResponse, SimplifyResponse, SummaryResponse } from "@/lib/types";

function Note({ children }: { children: ReactNode }) {
  return <p className="mb-4 rounded-lg bg-amber-50 p-3 text-sm text-amber-800 dark:bg-amber-950 dark:text-amber-200">{children}</p>;
}

/** "p. 4" or "pp. 4–5": where the clause sits in the PDF (Phase 1 metadata). */
function pages(c: ClauseInfo): string {
  return c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}–${c.page_end}`;
}

function ClauseTitle({ clause }: { clause: ClauseInfo }) {
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-2">
      <span className="font-medium">{clause.label}</span>
      <span className="text-xs text-zinc-500">{pages(clause)}</span>
    </span>
  );
}

export function ClausesResult({ clauses }: { clauses: ClauseText[] }) {
  return (
    <div className="space-y-2">
      {clauses.map((c) => (
        <details key={c.index} className="rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
          <summary className="cursor-pointer px-4 py-2 text-sm">
            <ClauseTitle clause={c} />
          </summary>
          <p className="whitespace-pre-wrap border-t border-zinc-200 px-4 py-3 text-sm text-zinc-600 dark:border-zinc-800 dark:text-zinc-400">
            {c.text}
          </p>
        </details>
      ))}
    </div>
  );
}

export function SimplifyResult({ data }: { data: SimplifyResponse }) {
  return (
    <div className="space-y-3">
      {data.items.map((item) => (
        // <details> is a native collapsible: no JavaScript state needed.
        <details key={item.index} open={item.index < 3} className="rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
          <summary className="cursor-pointer px-4 py-2 text-sm">
            <ClauseTitle clause={item} />
          </summary>
          <div className="grid gap-4 border-t border-zinc-200 p-4 md:grid-cols-2 dark:border-zinc-800">
            <div>
              <h3 className="mb-1 text-xs font-semibold uppercase text-zinc-500">Original</h3>
              <p className="whitespace-pre-wrap text-sm text-zinc-600 dark:text-zinc-400">{item.original}</p>
            </div>
            <div>
              <h3 className="mb-1 text-xs font-semibold uppercase text-zinc-500">Simplified</h3>
              {item.error ? <p className="text-sm text-red-600">Failed: {item.error}</p> : <Markdown>{item.output ?? ""}</Markdown>}
            </div>
          </div>
        </details>
      ))}
    </div>
  );
}

export function SummaryResult({ data }: { data: SummaryResponse }) {
  return (
    <div>
      {data.truncated && <Note>Only the start of this long contract was summarized. Full-length summaries arrive in Phase 5.</Note>}
      <div className="rounded-lg border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
        <Markdown>{data.summary}</Markdown>
      </div>
    </div>
  );
}

export function RisksResult({ data }: { data: RisksResponse }) {
  const failed = data.items.filter((i) => i.error);
  const flagged = data.items.filter((i) => i.has_risks);
  return (
    <div className="space-y-3">
      <p className="text-sm text-zinc-600 dark:text-zinc-400">
        {flagged.length} of {data.items.length} clauses flagged.
        {failed.length > 0 && ` ${failed.length} failed — press Retry.`}
      </p>
      {flagged.length === 0 && failed.length === 0 && (
        <Note>No risks were flagged. This is a model&apos;s opinion, not a legal review.</Note>
      )}
      {flagged.map((item) => (
        <div key={item.index} className="rounded-lg border border-red-200 bg-white p-4 dark:border-red-900 dark:bg-zinc-900">
          <h3 className="mb-2 text-sm text-red-700 dark:text-red-400">
            <ClauseTitle clause={item} />
          </h3>
          <Markdown>{item.output ?? ""}</Markdown>
          <details className="mt-3">
            <summary className="cursor-pointer text-xs text-zinc-500">Show original text</summary>
            <p className="mt-2 whitespace-pre-wrap text-sm text-zinc-600 dark:text-zinc-400">{item.original}</p>
          </details>
        </div>
      ))}
      {failed.map((item) => (
        <p key={item.index} className="text-sm text-red-600">
          {item.label} failed: {item.error}
        </p>
      ))}
    </div>
  );
}
