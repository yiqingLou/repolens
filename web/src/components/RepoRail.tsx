"use client";

import { type FormEvent, useState } from "react";

import type { Repo } from "@/lib/types";

interface RepoRailProps {
  repos: Repo[];
  selected: string | null;
  onSelect: (repo: string) => void;
  onAdd: (repo: string) => Promise<string | null>; // returns an error message, or null if it worked
  canAdd: boolean; // false on a public demo that only serves pre-indexed repos
}

// left rail: the repos you can ask about, and a form to add another
export function RepoRail({ repos, selected, onSelect, onAdd, canAdd }: RepoRailProps) {
  const [draft, setDraft] = useState("");
  const [addError, setAddError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const repo = draft.trim();
    if (repo === "" || adding) {
      return;
    }
    setAdding(true);
    const error = await onAdd(repo);
    setAdding(false);
    setAddError(error);
    if (error === null) {
      setDraft("");
    }
  }

  return (
    <div className="flex h-full flex-col gap-5">
      <p className="hidden font-mono text-[17px] font-medium tracking-tight md:block">RepoLens</p>

      <nav aria-label="Repositories" className="min-h-0 flex-1 overflow-y-auto">
        {repos.length === 0 ? (
          <p className="text-[13.5px] text-muted">{canAdd ? "No repos yet. Add one below." : "No repos yet."}</p>
        ) : (
          <ul className="space-y-0.5">
            {repos.map((repo) => (
              <li key={repo.repo}>
                <RepoRow repo={repo} selected={repo.repo === selected} onSelect={onSelect} />
              </li>
            ))}
          </ul>
        )}
      </nav>

      {canAdd ? (
        <form onSubmit={handleSubmit} className="border-t border-rule pt-4">
          <label htmlFor="add-repo" className="block text-[13px] font-medium">
            Add a GitHub repo
          </label>
          <p id="add-repo-hint" className="text-[12.5px] text-muted">
            Public repos. Python, JavaScript or TypeScript.
          </p>
          <div className="mt-2 flex gap-2">
            <input
              id="add-repo"
              name="repo"
              type="text"
              required
              value={draft}
              onChange={(event) => {
                setDraft(event.target.value);
                setAddError(null);
              }}
              placeholder="owner/name"
              autoCapitalize="none"
              autoCorrect="off"
              spellCheck={false}
              enterKeyHint="go"
              aria-describedby={addError ? "add-repo-error" : "add-repo-hint"}
              aria-invalid={addError ? true : undefined}
              className="min-w-0 flex-1 border border-rule bg-paper px-2 py-1.5 font-mono text-[13px] placeholder:text-muted/70"
            />
            <button
              type="submit"
              className="shrink-0 border border-ink bg-paper px-3 py-1.5 text-[13px] font-medium hover:bg-ink hover:text-paper"
            >
              {adding ? "Adding" : "Add repo"}
            </button>
          </div>
          <p id="add-repo-error" aria-live="polite" className="mt-1.5 min-h-[1.2em] text-[12.5px] text-bad">
            {addError}
          </p>
        </form>
      ) : (
        <p className="border-t border-rule pt-4 text-[12.5px] text-muted">
          This demo serves a fixed set of repos. Run RepoLens on your own machine to index any repo.
        </p>
      )}
    </div>
  );
}

function RepoRow({
  repo,
  selected,
  onSelect,
}: {
  repo: Repo;
  selected: boolean;
  onSelect: (repo: string) => void;
}) {
  const busy = repo.status === "queued" || repo.status === "indexing";
  const usable = repo.commit !== null; // has an index we can search (even while re-indexing)

  return (
    <div className={`border-l-4 px-2 py-1.5 ${selected ? "border-link bg-paper" : "border-transparent"}`}>
      <button
        type="button"
        onClick={() => onSelect(repo.repo)}
        disabled={!usable}
        aria-current={selected ? "true" : undefined}
        className="block w-full break-all text-left font-mono text-[13.5px] enabled:hover:text-link disabled:text-muted"
      >
        {repo.repo}
      </button>

      {busy ? (
        <div className="mt-1">
          <div
            role="progressbar"
            aria-label={`Indexing ${repo.repo}`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(repo.progress * 100)}
            className="h-1 w-full bg-rule"
          >
            <div
              className="h-1 bg-link transition-[width] duration-500"
              style={{ width: `${Math.max(2, Math.round(repo.progress * 100))}%` }}
            />
          </div>
          <p className="mt-1 text-[12px] text-muted">{repo.stage || "Waiting in line"}</p>
        </div>
      ) : null}

      {repo.status === "error" ? (
        <p className="mt-0.5 text-[12px] text-bad">{repo.error}</p>
      ) : null}
    </div>
  );
}
