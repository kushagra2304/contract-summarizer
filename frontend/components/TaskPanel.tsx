// Shared frame for Simplify / Summary / Red flags: a Run button, a loading
// message, an error with Retry, and the result once it arrives.
//
// WHY an explicit Run button instead of loading automatically: each run costs
// many LLM calls. The user decides when to spend them, and a second click is
// instant because the backend returns its cached result.
import type { ReactNode } from "react";
import type { TaskState } from "@/lib/types";

interface Props<T> {
  title: string;
  description: string;
  state: TaskState<T>;
  onRun: () => void;
  loadingText: string;
  children: (data: T) => ReactNode;
}

export default function TaskPanel<T>({ title, description, state, onRun, loadingText, children }: Props<T>) {
  return (
    <section>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">{title}</h2>
          <p className="text-sm text-zinc-500">{description}</p>
        </div>
        <button
          onClick={onRun}
          disabled={state.status === "loading"}
          className="rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
        >
          {state.status === "idle" ? "Run" : state.status === "loading" ? "Working..." : state.status === "error" ? "Retry" : "Run again"}
        </button>
      </div>

      <div className="mt-6">
        {state.status === "loading" && <p className="animate-pulse text-sm text-zinc-500">{loadingText}</p>}
        {state.status === "error" && (
          <p className="rounded-lg bg-red-50 p-3 text-sm text-red-700 dark:bg-red-950 dark:text-red-300">{state.error}</p>
        )}
        {state.status === "done" && children(state.data)}
      </div>
    </section>
  );
}
