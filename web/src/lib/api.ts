import type { Health, Repo } from "./types";

// where the Python API lives. change it with NEXT_PUBLIC_API_URL in web/.env.local
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {}

// API_URL is "" when the website is served by the API server itself (the deployed setup)
const SERVER_DOWN_MESSAGE =
  API_URL === ""
    ? "Can't reach the RepoLens server right now. If it was asleep, it needs about a minute to wake up."
    : `Can't reach the RepoLens server at ${API_URL}. Start it with: python -m repolens serve`;

// FastAPI puts the reason in "detail": a string for our own errors, a list for validation errors
async function readErrorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail) && body.detail.length > 0 && typeof body.detail[0].msg === "string") {
      return body.detail[0].msg;
    }
  } catch {
    // not JSON, fall through
  }
  return `The server answered with an error (${response.status}).`;
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error; // the user pressed Stop, not a real failure
    }
    throw new ApiError(SERVER_DOWN_MESSAGE);
  }
  if (!response.ok) {
    throw new ApiError(await readErrorMessage(response));
  }
  return response;
}

export async function fetchRepos(): Promise<Repo[]> {
  const response = await request("/api/repos");
  const body = await response.json();
  return body.repos as Repo[];
}

export async function fetchHealth(): Promise<Health> {
  const response = await request("/api/health");
  return (await response.json()) as Health;
}

// asks the server to index a repo. returns its clean "owner/name"
export async function addRepo(repo: string): Promise<string> {
  const response = await request("/api/repos", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo }),
  });
  const body = await response.json();
  return body.repo as string;
}

export interface StreamEvent {
  event: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  data: any;
}

/*
  POST a question and read the answer as it streams back.
  The server sends Server-Sent Events: blocks separated by a blank line, each like
      event: token
      data: {"text": "Red"}
  We can't use the browser's EventSource (it only does GET), so we read the body stream ourselves.
*/
export async function streamAnswer(
  path: "/api/ask" | "/api/agent",
  body: Record<string, unknown>,
  onEvent: (event: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.body) {
    throw new ApiError("The server sent an empty answer.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });

    // a network chunk can hold half an event or several, so only handle complete blocks
    let separatorIndex = buffer.indexOf("\n\n");
    while (separatorIndex !== -1) {
      const block = buffer.slice(0, separatorIndex);
      buffer = buffer.slice(separatorIndex + 2);
      const parsed = parseEventBlock(block);
      if (parsed) {
        onEvent(parsed);
      }
      separatorIndex = buffer.indexOf("\n\n");
    }
  }
}

function parseEventBlock(block: string): StreamEvent | null {
  let eventName = "message";
  const dataLines: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trim());
    }
  }
  if (dataLines.length === 0) {
    return null;
  }
  try {
    return { event: eventName, data: JSON.parse(dataLines.join("\n")) };
  } catch {
    return null;
  }
}
