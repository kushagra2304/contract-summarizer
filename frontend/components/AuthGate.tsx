"use client";
// Shows the sign-in form until there is a session, then the app itself.

import { useState, useSyncExternalStore, type FormEvent, type ReactNode } from "react";
import { api, errorMessage, getToken, subscribeToken } from "@/lib/api";

export default function AuthGate({ children }: { children: ReactNode }) {
  // The token lives in localStorage, which the server can't read: it renders
  // `undefined` ("not known yet") and the browser fills in the real value.
  const token = useSyncExternalStore<string | null | undefined>(subscribeToken, getToken, () => undefined);

  if (token === undefined) return <p className="text-sm text-zinc-500">Loading...</p>;
  if (token === null) return <SignInForm />;
  return (
    <>
      <div className="mb-4 text-right">
        <button onClick={() => void api.logout()} className="text-sm text-zinc-600 underline hover:text-zinc-900 dark:text-zinc-400">
          Sign out
        </button>
      </div>
      {children}
    </>
  );
}

const FIELD = "mt-1 w-full rounded-lg border border-zinc-300 bg-transparent px-3 py-2 text-sm dark:border-zinc-700";

function SignInForm() {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isLogin = mode === "login";

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    setBusy(true);
    setError(null);
    try {
      // On success the token is stored, and AuthGate re-renders with the app.
      await api.signIn(mode, String(form.get("username")), String(form.get("password")));
    } catch (err) {
      setError(errorMessage(err));
      setBusy(false);
    }
  }

  return (
    <section className="mx-auto max-w-sm rounded-xl border border-zinc-200 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-900">
      <h2 className="text-lg font-semibold">{isLogin ? "Sign in" : "Create an account"}</h2>
      <form onSubmit={submit} className="mt-4 space-y-4">
        <label className="block text-sm">
          Username
          <input name="username" required minLength={3} maxLength={64} pattern="[A-Za-z0-9_\-]+"
            title="Letters, digits, _ and -" autoComplete="username" className={FIELD} />
        </label>
        <label className="block text-sm">
          Password
          <input name="password" type="password" required minLength={isLogin ? 1 : 8} maxLength={128}
            autoComplete={isLogin ? "current-password" : "new-password"} className={FIELD} />
          {!isLogin && <span className="text-xs text-zinc-500">At least 8 characters.</span>}
        </label>
        {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
        <button disabled={busy} className="w-full rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900">
          {busy ? "Please wait..." : isLogin ? "Sign in" : "Create account"}
        </button>
      </form>
      <button onClick={() => { setMode(isLogin ? "register" : "login"); setError(null); }}
        className="mt-4 text-sm text-zinc-600 underline dark:text-zinc-400">
        {isLogin ? "New here? Create an account" : "Already have an account? Sign in"}
      </button>
    </section>
  );
}
