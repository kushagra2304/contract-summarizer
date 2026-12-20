"use client";
// How each task's result is displayed. Mostly pure display components: they
// receive data as props. RisksResult keeps one small piece of UI state (the
// severity filter), which belongs to the view, not to the data.
import { useState, type ReactNode } from "react";
import Markdown from "./Markdown";
import type {
  ClauseInfo,
  ClauseText,
  RiskFinding,
  RisksResponse,
  Severity,
  SimplifyResponse,
  SummaryResponse,
} from "@/lib/types";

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

// ---------------------------------------------------------------- Summary
function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <h3 className="text-xs font-semibold uppercase text-zinc-500">{label}</h3>
      <div className="mt-1 text-sm">{children}</div>
    </div>
  );
}

function List({ items }: { items: string[] }) {
  if (items.length === 0) return <span className="text-zinc-500">Not stated</span>;
  return (
    <ul className="list-disc space-y-1 pl-5">
      {items.map((x) => (
        <li key={x}>{x}</li>
      ))}
    </ul>
  );
}

export function SummaryResult({ data }: { data: SummaryResponse }) {
  const s = data.summary;
  return (
    <div className="space-y-5 rounded-lg border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
      <p className="text-sm">{s.overview}</p>
      <div className="grid gap-5 md:grid-cols-2">
        <Field label="Parties"><List items={s.parties} /></Field>
        <Field label="Duration">{s.duration}</Field>
        <Field label="Payment">{s.payment}</Field>
        <Field label="Termination">{s.termination}</Field>
      </div>
      <Field label="Key obligations"><List items={s.obligations} /></Field>
      {s.notable_points.length > 0 && <Field label="Worth noticing"><List items={s.notable_points} /></Field>}
      {s.not_mentioned.length > 0 && (
        <Field label="Not covered by this contract">
          <p className="text-zinc-600 dark:text-zinc-400">{s.not_mentioned.join(" · ")}</p>
        </Field>
      )}
      <p className="text-xs text-zinc-500">
        Built from all {data.clause_count} clauses in {data.map_calls} parts (map-reduce).
      </p>
    </div>
  );
}

// ------------------------------------------------------------------ Risks
const SEVERITY_STYLE: Record<Severity, string> = {
  high: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300",
  medium: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  low: "bg-zinc-100 text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300",
};
const SEVERITY_RANK: Record<Severity, number> = { high: 0, medium: 1, low: 2 };

function Finding({ f }: { f: RiskFinding }) {
  return (
    <div className="space-y-1 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <span className={`rounded px-2 py-0.5 text-xs font-semibold uppercase ${SEVERITY_STYLE[f.severity]}`}>{f.severity}</span>
        <span className="font-medium">{f.category.replaceAll("_", " ")}</span>
        <span className="text-xs text-zinc-500">affects {f.affected_party}</span>
        {!f.verified && <span className="text-xs text-amber-700">quote not found in clause</span>}
      </div>
      <blockquote className="border-l-2 border-zinc-300 pl-3 italic text-zinc-600 dark:border-zinc-700 dark:text-zinc-400">{f.quote}</blockquote>
      <p>{f.explanation}</p>
      <p className="text-zinc-600 dark:text-zinc-400">Ask: {f.question_to_ask}</p>
    </div>
  );
}

export function RisksResult({ data }: { data: RisksResponse }) {
  const [minSeverity, setMinSeverity] = useState<Severity>("low");
  const failed = data.items.filter((i) => i.error);
  // Keep clauses with at least one finding at or above the chosen severity,
  // most severe clauses first.
  const visible = data.items
    .map((item) => ({
      item,
      findings: item.findings.filter((f) => SEVERITY_RANK[f.severity] <= SEVERITY_RANK[minSeverity]),
    }))
    .filter((x) => x.findings.length > 0)
    .sort((a, b) => Math.min(...a.findings.map((f) => SEVERITY_RANK[f.severity])) - Math.min(...b.findings.map((f) => SEVERITY_RANK[f.severity])));

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <span>
          {data.flagged_count} of {data.items.length} clauses flagged:
        </span>
        {(["high", "medium", "low"] as Severity[]).map((s) => (
          <span key={s} className={`rounded px-2 py-0.5 text-xs font-semibold ${SEVERITY_STYLE[s]}`}>
            {data.counts_by_severity[s] ?? 0} {s}
          </span>
        ))}
        <label className="ml-auto text-xs text-zinc-500">
          Show{" "}
          <select
            value={minSeverity}
            onChange={(e) => setMinSeverity(e.target.value as Severity)}
            className="rounded border border-zinc-300 bg-transparent px-1 py-0.5 dark:border-zinc-700"
          >
            <option value="low">all</option>
            <option value="medium">medium and high</option>
            <option value="high">high only</option>
          </select>
        </label>
      </div>
      {failed.length > 0 && <p className="text-sm text-red-600">{failed.length} clauses failed — press Retry.</p>}
      {data.flagged_count === 0 && failed.length === 0 && (
        <Note>No risks were flagged. This is a model&apos;s opinion, not a legal review.</Note>
      )}
      {visible.map(({ item, findings }) => (
        <div key={item.index} className="space-y-3 rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <h3 className="text-sm">
            <ClauseTitle clause={item} />
          </h3>
          {findings.map((f, i) => (
            <Finding key={i} f={f} />
          ))}
          <details>
            <summary className="cursor-pointer text-xs text-zinc-500">Show original text</summary>
            <p className="mt-2 whitespace-pre-wrap text-sm text-zinc-600 dark:text-zinc-400">{item.original}</p>
          </details>
        </div>
      ))}
    </div>
  );
}
