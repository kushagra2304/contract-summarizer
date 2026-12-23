// TypeScript mirrors of the Pydantic models in app/api/schemas.py.
// WHY: the compiler then catches mistakes such as reading `item.text` when the
// API sends `item.original`. If you change a Pydantic model, change it here too.
// (Later you can generate these automatically from http://localhost:8000/openapi.json.)

export interface DocumentInfo {
  doc_id: string;
  filename: string;
  status: "processing" | "ready" | "failed";
  error: string | null;
  /** Unix timestamp (seconds) of the upload */
  created_at: number;
  page_count: number;
  characters: number;
  clause_count: number;
  /** "clauses" if numbered clauses were found, "fallback" for equal-sized sections */
  split_method: "clauses" | "fallback";
  warnings: string[];
  already_uploaded: boolean;
}

export interface DocumentList {
  documents: DocumentInfo[];
}

/** Where a piece of text comes from (Phase 1 clause metadata). */
export interface ClauseInfo {
  index: number;
  clause_number: string;
  heading: string;
  /** Ready-to-show name, e.g. "Clause 7.2 — Termination" */
  label: string;
  page_start: number;
  page_end: number;
  part: number;
  parts: number;
}

export interface ClauseText extends ClauseInfo {
  text: string;
}

export interface ClausesResponse {
  clauses: ClauseText[];
}

/** One clause's outcome. Exactly one of `output` / `error` is set. */
export interface ClauseResult extends ClauseInfo {
  original: string;
  output: string | null;
  error: string | null;
}

export interface SimplifyResponse {
  items: ClauseResult[];
  cached: boolean;
}

export type Severity = "low" | "medium" | "high";

export interface RiskFinding {
  category: string;
  severity: Severity;
  affected_party: string;
  quote: string;
  explanation: string;
  question_to_ask: string;
  /** Quote found in the clause (Phase 6 check) */
  verified: boolean;
}

export interface RiskItem extends ClauseInfo {
  original: string;
  has_risks: boolean;
  findings: RiskFinding[];
  error: string | null;
}

export interface RisksResponse {
  items: RiskItem[];
  flagged_count: number;
  counts_by_severity: Record<Severity, number>;
  cached: boolean;
}

export interface ContractSummary {
  overview: string;
  parties: string[];
  duration: string;
  payment: string;
  obligations: string[];
  termination: string;
  notable_points: string[];
  not_mentioned: string[];
}

export interface SummaryResponse {
  summary: ContractSummary;
  /** Every clause was read (map-reduce) */
  clause_count: number;
  map_calls: number;
  cached: boolean;
}

export interface SourceOut {
  source_id: string;
  label: string;
  clause_number: string;
  heading: string;
  page_start: number;
  page_end: number;
  /** Search score (RRF, cosine or BM25 depending on the retrieval mode) */
  score: number;
  /** Cross-encoder score, if reranking ran */
  rerank_score: number | null;
  text: string;
}

export interface CitationOut {
  source_id: string;
  label: string;
  page_start: number;
  page_end: number;
  quote: string;
  /** Quote found in the cited clause (Phase 6 check) */
  verified: boolean;
}

export interface AskResponse {
  question: string;
  /** The standalone question used for search (after rewriting a follow-up) */
  search_query: string;
  found: boolean;
  answer: string;
  citations: CitationOut[];
  sources: SourceOut[];
  /** e.g. a not-legal-advice note when the question asks for a decision (Phase 6) */
  notice: string | null;
  cached: boolean;
}

export interface HistoryTurn {
  question: string;
  answer: string;
}

/** UI state for any request: idle -> loading -> done | error. */
export type TaskState<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "done"; data: T }
  | { status: "error"; error: string };
