// The home page. It is a Server Component (the default in the App Router):
// the static header and footer render on the server and ship as plain HTML.
// Only <AuthGate/> and <ContractWorkspace/>, which need state and clicks, run in the browser.
import AuthGate from "@/components/AuthGate";
import ContractWorkspace from "@/components/ContractWorkspace";

export default function Home() {
  return (
    <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-10">
      <header className="mb-8">
        <h1 className="text-2xl font-bold">Contract Simplifier</h1>
        <p className="mt-1 text-zinc-500">Upload a contract to simplify it, summarize it, find red flags, and ask questions.</p>
      </header>

      <AuthGate>
        <ContractWorkspace />
      </AuthGate>

      <footer className="mt-12 text-xs text-zinc-500">
        This tool explains what a contract says. It is not legal advice; consult a lawyer before signing.
      </footer>
    </main>
  );
}
