// shapes of what the RepoLens API sends back (see repolens/server.py)

export type RepoStatus = "ready" | "queued" | "indexing" | "error";

export interface Repo {
  repo: string; // "psf/requests"
  status: RepoStatus;
  stage: string; // human text like "Embedding 120 of 355 code chunks"
  progress: number; // 0..1
  error: string | null;
  commit: string | null;
  files: number;
  chunks: number;
  functions: number;
  call_edges: number;
  languages: string[];
}

export interface Hit {
  file_path: string;
  start_line: number;
  end_line: number;
  symbol: string;
  kind: string;
  score: number;
  url: string;
  code: string;
}

export interface AgentStep {
  step: number;
  tool: string;
  arguments: Record<string, unknown>;
  result_preview: string;
}

export interface Health {
  status: string;
  version: string;
  llm: { provider: string; local: boolean; reachable: boolean; model: string; model_installed: boolean };
  // what this server allows. a public demo can turn things off to protect its free quota
  features: { add_repos: boolean; agent: boolean; search: "full" | "lite" };
}

export type Mode = "ask" | "agent";

export type TurnStatus = "working" | "done" | "error" | "stopped";

// one question + everything that came back for it
export interface Turn {
  id: string;
  repo: string;
  commit: string | null;
  question: string;
  mode: Mode;
  status: TurnStatus;
  answer: string;
  sources: Hit[];
  steps: AgentStep[];
  error: string | null;
  seconds: number | null;
}
