"use client";
// "use client": this component uses state and browser events (file picker),
// so it must run in the browser, not only on the server.

import { useState } from "react";
import { api, errorMessage } from "@/lib/api";
import type { DocumentInfo } from "@/lib/types";

const MAX_MB = 15; // keep in sync with MAX_UPLOAD_MB in the backend .env

export default function UploadPanel({ onUploaded }: { onUploaded: (doc: DocumentInfo) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleFile(file: File | undefined) {
    if (!file) return;
    setError(null);

    // These checks only give fast feedback. The backend checks again, because
    // anyone can call the API directly and skip the browser entirely.
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Please choose a PDF file.");
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      setError(`File is larger than ${MAX_MB} MB.`);
      return;
    }

    setBusy(true);
    try {
      onUploaded(await api.upload(file));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="rounded-xl border border-dashed border-zinc-300 bg-white p-10 text-center dark:border-zinc-700 dark:bg-zinc-900">
      <h2 className="text-lg font-semibold">Upload a contract</h2>
      <p className="mt-1 text-sm text-zinc-500">PDF with selectable text, up to {MAX_MB} MB.</p>
      <label className="mt-6 inline-flex cursor-pointer items-center rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-900">
        {busy ? "Reading PDF..." : "Choose PDF"}
        <input
          type="file"
          accept="application/pdf,.pdf"
          className="sr-only"
          disabled={busy}
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
      </label>
      {error && <p className="mt-4 text-sm text-red-600">{error}</p>}
    </section>
  );
}
