"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, addRepo, fetchHealth, fetchRepos, streamAnswer } from "@/lib/api";
import type { Health, Mode, Repo, Turn } from "@/lib/types";

import { Composer } from "./Composer";
import { RepoRail } from "./RepoRail";
import { TurnView } from "./TurnView";

const STARTER_REPOS = ["psf/requests", "expressjs/express", "honojs/hono"];
const STARTER_QUESTIONS = [
  "Where is the main entry point?",
  "How are errors handled?",
  "Where is configuration read?",
];
const REMEMBER_KEY = "repolens:last-repo";

function isBusy(repo: Repo): boolean {
  return repo.status === "queued" || repo.status === "indexing";
}

// browser storage can be blocked (private mode), so never let it break the page
function remember(repo: string) {
  try {
    window.localStorage.setItem(REMEMBER_KEY, repo);
  } catch {
    // fine, we just won't remember
  }
}

function recall(): string | null {
  try {
    return window.localStorage.getItem(REMEMBER_KEY);
  } catch {
    return null;
  }
}

export function App() {
  const [repos, setRepos] = useState<Repo[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  // start from the repo used last time (the list is empty on first paint either way, so no hydration mismatch)
  const [chosenRepo, setChosenRepo] = useState<string | null>(() => recall());
  const [turnsByRepo, setTurnsByRepo] = useState<Record<string, Turn[]>>({});
  const [mode, setMode] = useState<Mode>("ask");
  const [question, setQuestion] = useState("");
  const [workingTurnId, setWorkingTurnId] = useState<string | null>(null);
  const [railOpen, setRailOpen] = useState<boolean | null>(null); // phone only: null = decide automatically

  const abortRef = useRef<AbortController | null>(null);
  const threadRef = useRef<HTMLDivElement>(null);
  const turnCounterRef = useRef(0);

  // the repo we're asking about: the one the user picked if it's usable, else the first usable one
  const usableRepos = repos.filter((repo) => repo.commit !== null);
  const selected =
    usableRepos.find((repo) => repo.repo.toLowerCase() === chosenRepo?.toLowerCase()) ?? usableRepos[0] ?? null;
  const turns = selected ? (turnsByRepo[selected.repo] ?? []) : [];
  const anyBusy = repos.some(isBusy);
  const railVisible = railOpen ?? selected === null; // nothing to ask about yet -> show the list

  const refreshRepos = useCallback(async () => {
    try {
      const latest = await fetchRepos();
      setRepos(latest);
      setServerError(null);
      setLoaded(true);
    } catch (error) {
      setServerError(error instanceof ApiError ? error.message : "Something went wrong loading the repos.");
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await fetchHealth());
    } catch {
      setHealth(null);
    }
  }, []);

  // first load. (setTimeout so the fetch starts after the first paint instead of inside the effect body)
  useEffect(() => {
    const firstLoad = window.setTimeout(() => {
      refreshRepos();
      refreshHealth();
    }, 0);
    return () => window.clearTimeout(firstLoad);
  }, [refreshRepos, refreshHealth]);

  // while something is indexing (or the server is down) keep checking
  useEffect(() => {
    if (!anyBusy && serverError === null) {
      return;
    }
    const delay = serverError !== null ? 4000 : 1500;
    const timer = window.setInterval(refreshRepos, delay);
    return () => window.clearInterval(timer);
  }, [anyBusy, serverError, refreshRepos]);

  // when a new question is asked, bring it to the top of the view. the answer then streams in below it
  // and nothing jumps around while you read (the last turn is as tall as the view, so there's room)
  const turnCount = turns.length;
  const selectedName = selected?.repo ?? null;
  useEffect(() => {
    const lastTurn = threadRef.current?.querySelector("article:last-of-type");
    if (lastTurn) {
      lastTurn.scrollIntoView({ block: "start" });
    }
  }, [turnCount, selectedName]);

  function selectRepo(repo: string) {
    setChosenRepo(repo);
    remember(repo);
    setRailOpen(false);
  }

  async function handleAddRepo(repoText: string): Promise<string | null> {
    try {
      const name = await addRepo(repoText);
      setChosenRepo(name); // switch to it as soon as it's ready
      remember(name);
      await refreshRepos();
      return null;
    } catch (error) {
      return error instanceof ApiError ? error.message : "Couldn't add that repo.";
    }
  }

  function updateTurn(repo: string, turnId: string, change: (turn: Turn) => Turn) {
    setTurnsByRepo((previous) => ({
      ...previous,
      [repo]: (previous[repo] ?? []).map((turn) => (turn.id === turnId ? change(turn) : turn)),
    }));
  }

  async function ask(questionText: string) {
    const trimmed = questionText.trim();
    if (!selected || trimmed === "" || workingTurnId !== null) {
      return;
    }
    const repo = selected.repo;
    turnCounterRef.current += 1;
    const turnId = `turn-${turnCounterRef.current}`;
    const askedMode = effectiveMode;

    const newTurn: Turn = {
      id: turnId,
      repo,
      commit: selected.commit,
      question: trimmed,
      mode: askedMode,
      status: "working",
      answer: "",
      sources: [],
      steps: [],
      error: null,
      seconds: null,
    };
    setTurnsByRepo((previous) => ({ ...previous, [repo]: [...(previous[repo] ?? []), newTurn] }));
    setQuestion("");
    setWorkingTurnId(turnId);

    const controller = new AbortController();
    abortRef.current = controller;
    const path = askedMode === "agent" ? "/api/agent" : "/api/ask";
    const body = askedMode === "agent" ? { repo, question: trimmed } : { repo, question: trimmed, mode: "graph" };

    try {
      await streamAnswer(
        path,
        body,
        ({ event, data }) => {
          if (event === "meta") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, commit: data.commit }));
          } else if (event === "sources") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, sources: data.hits }));
          } else if (event === "token") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, answer: turn.answer + data.text }));
          } else if (event === "step") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, steps: [...turn.steps, data] }));
          } else if (event === "answer") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, answer: data.text }));
          } else if (event === "done") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, status: "done", seconds: data.seconds }));
            setWorkingTurnId(null); // free the question box right away, don't wait for the socket to close
          } else if (event === "error") {
            updateTurn(repo, turnId, (turn) => ({ ...turn, status: "error", error: data.message }));
            setWorkingTurnId(null);
            refreshHealth();
          }
        },
        controller.signal,
      );
      // stream closed without a "done" (shouldn't happen, but don't leave it spinning)
      updateTurn(repo, turnId, (turn) => (turn.status === "working" ? { ...turn, status: "done" } : turn));
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        updateTurn(repo, turnId, (turn) => ({ ...turn, status: "stopped" }));
      } else {
        const message = error instanceof ApiError ? error.message : "The connection dropped before the answer finished.";
        updateTurn(repo, turnId, (turn) => ({ ...turn, status: "error", error: message }));
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      // only clear if a newer question hasn't already started
      setWorkingTurnId((current) => (current === turnId ? null : current));
    }
  }

  function stop() {
    abortRef.current?.abort();
  }

  // local Ollama and a cloud model fail in different ways, so the advice is different
  let llmNotice: string | null = null;
  if (health && health.llm.local && !health.llm.reachable) {
    llmNotice =
      "Ollama isn't running, so written answers are off. You'll still get the matching code. Start Ollama, then ask again.";
  } else if (health && health.llm.local && !health.llm.model_installed) {
    llmNotice = `Ollama is running but doesn't have the model yet. Run: ollama pull ${health.llm.model}`;
  } else if (health && !health.llm.local && !health.llm.reachable) {
    llmNotice =
      "This server has no language model set up, so written answers are off. You'll still get the matching code.";
  }

  const canAddRepos = health?.features.add_repos ?? true;
  const canUseAgent = health?.features.agent ?? true;
  const liteSearch = health?.features.search === "lite";
  const effectiveMode: Mode = canUseAgent ? mode : "ask";

  const indexingNow = repos.filter(isBusy);

  return (
    <div className="grid h-dvh grid-cols-[minmax(0,1fr)] grid-rows-[auto_minmax(0,1fr)] md:grid-cols-[288px_minmax(0,1fr)] md:grid-rows-1">
      <aside className="max-h-[60dvh] overflow-y-auto border-b border-rule bg-wash px-5 py-3 md:max-h-none md:border-b-0 md:border-r md:p-5">
        {/* on a phone the repo list folds away so the answer gets the screen */}
        <div className="flex items-center justify-between md:hidden">
          <p className="font-mono text-[16px] font-medium tracking-tight">RepoLens</p>
          <button
            type="button"
            aria-expanded={railVisible}
            aria-controls="repo-rail"
            onClick={() => setRailOpen(!railVisible)}
            className="text-[13.5px] text-link underline-offset-2 hover:underline"
          >
            {railVisible ? "Hide repos" : "Change repo"}
          </button>
        </div>
        <div id="repo-rail" className={`${railVisible ? "mt-3 block" : "hidden"} md:mt-0 md:block md:h-full`}>
          <RepoRail
            repos={repos}
            selected={selected?.repo ?? null}
            onSelect={selectRepo}
            onAdd={handleAddRepo}
            canAdd={canAddRepos}
          />
        </div>
      </aside>

      <main className="flex min-h-0 flex-col">
        {serverError ? (
          <p role="alert" className="border-b border-bad bg-bad/5 px-5 py-2.5 text-[13.5px] text-bad sm:px-8">
            {serverError}
          </p>
        ) : null}

        {selected ? (
          <>
            <header className="border-b border-rule px-5 py-4 sm:px-8">
              <div className="mx-auto max-w-[860px]">
                <h1 className="break-all font-mono text-[20px] font-medium tracking-tight">
                  <a
                    href={`https://github.com/${selected.repo}`}
                    target="_blank"
                    rel="noreferrer"
                    className="underline-offset-4 hover:underline"
                  >
                    {selected.repo}
                  </a>
                </h1>
                <dl className="mt-1 flex flex-wrap gap-x-5 gap-y-0.5 text-[13px] text-muted">
                  <RepoFact term="Commit" value={selected.commit?.slice(0, 7) ?? ""} mono />
                  <RepoFact term="Files" value={selected.files.toLocaleString()} />
                  <RepoFact term="Functions" value={selected.functions.toLocaleString()} />
                  <RepoFact term="Call links" value={selected.call_edges.toLocaleString()} />
                  {selected.languages.length > 0 ? (
                    <RepoFact term="Languages" value={selected.languages.join(", ")} />
                  ) : null}
                  {liteSearch ? <RepoFact term="Search" value="keywords + call graph" /> : null}
                </dl>
                {canAddRepos ? (
                  <button
                    type="button"
                    onClick={() => handleAddRepo(selected.repo)}
                    disabled={isBusy(selected)}
                    className="mt-1.5 text-[13px] text-link underline-offset-2 enabled:hover:underline disabled:text-muted"
                  >
                    {isBusy(selected) ? selected.stage || "Updating" : "Check GitHub for new commits"}
                  </button>
                ) : null}
              </div>
            </header>

            <div ref={threadRef} className="min-h-0 flex-1 overflow-y-auto px-5 [container-type:size] sm:px-8">
              <div className="mx-auto max-w-[860px] pb-6 pt-4">
                {turns.length === 0 ? (
                  <div className="py-10">
                    <p className="max-w-[60ch] text-[17px] leading-relaxed">
                      Ask anything about this codebase. Every answer points to the exact lines it came
                      from, <span className="border-l-2 border-mark-edge bg-mark px-1.5 font-mono text-[14px]">like this</span>, so
                      you can check it on GitHub.
                    </p>
                    <p className="mt-6 text-[13px] font-medium">Try one of these</p>
                    <ul className="mt-2 space-y-1.5">
                      {STARTER_QUESTIONS.map((starter) => (
                        <li key={starter}>
                          <button
                            type="button"
                            onClick={() => ask(starter)}
                            className="text-left text-[15px] text-link underline-offset-2 hover:underline"
                          >
                            {starter}
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : (
                  turns.map((turn) => <TurnView key={turn.id} turn={turn} />)
                )}
              </div>
            </div>

            <Composer
              repo={selected.repo}
              mode={effectiveMode}
              onModeChange={setMode}
              agentAvailable={canUseAgent}
              question={question}
              onQuestionChange={setQuestion}
              onSubmit={() => ask(question)}
              onStop={stop}
              working={workingTurnId !== null}
              notice={llmNotice}
            />
          </>
        ) : (
          <div className="min-h-0 flex-1 overflow-y-auto px-5 py-12 sm:px-8">
            <div className="mx-auto max-w-[860px]">
              <h1 className="max-w-[22ch] text-[34px] font-semibold leading-[1.15] tracking-tight">
                Ask a codebase where things are.
              </h1>
              <p className="mt-4 max-w-[58ch] text-[16.5px] leading-relaxed text-muted">
                RepoLens reads a GitHub repo function by function, then answers questions about it and
                points to the exact file and lines.
              </p>

              {indexingNow.length > 0 ? (
                <div className="mt-10 max-w-[520px]" aria-live="polite">
                  {indexingNow.map((repo) => (
                    <div key={repo.repo} className="mb-5">
                      <p className="font-mono text-[15px]">{repo.repo}</p>
                      <div className="mt-2 h-1.5 w-full bg-rule">
                        <div
                          className="h-1.5 bg-link transition-[width] duration-500"
                          style={{ width: `${Math.max(2, Math.round(repo.progress * 100))}%` }}
                        />
                      </div>
                      <p className="mt-1.5 text-[13.5px] text-muted">
                        {repo.stage || "Waiting in line"}. You can ask as soon as this finishes.
                      </p>
                    </div>
                  ))}
                </div>
              ) : loaded && !canAddRepos ? (
                <p className="mt-10 text-[14.5px] text-muted">
                  No repos are indexed on this server yet, and adding them here is turned off.
                </p>
              ) : loaded ? (
                <div className="mt-10">
                  <p className="text-[13px] font-medium">Start with a repo</p>
                  <ul className="mt-2 flex flex-wrap gap-2">
                    {STARTER_REPOS.map((starter) => (
                      <li key={starter}>
                        <button
                          type="button"
                          onClick={() => handleAddRepo(starter)}
                          className="border border-ink px-3 py-1.5 font-mono text-[13.5px] hover:bg-ink hover:text-paper"
                        >
                          {starter}
                        </button>
                      </li>
                    ))}
                  </ul>
                  <p className="mt-3 text-[13.5px] text-muted">
                    Or add any public repo with the form in the repo list. Indexing takes about a minute.
                  </p>
                </div>
              ) : null}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function RepoFact({ term, value, mono }: { term: string; value: string; mono?: boolean }) {
  return (
    <div className="flex gap-1.5">
      <dt>{term}</dt>
      <dd className={`text-ink ${mono ? "font-mono" : ""}`}>{value}</dd>
    </div>
  );
}
