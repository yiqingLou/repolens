import type { AgentStep } from "@/lib/types";

// plain-English names for the agent's tools
const TOOL_VERBS: Record<string, string> = {
  search_code: "Searched the code",
  read_file: "Read a file",
  grep: "Searched for text",
  find_references: "Looked up uses",
  call_graph: "Checked the call graph",
  list_files: "Listed files",
};

function describeArguments(step: AgentStep): string {
  const args = step.arguments;
  if (step.tool === "read_file") {
    return `${args.path}:${args.start_line}–${args.end_line}`;
  }
  if (step.tool === "call_graph") {
    return `${args.direction} of ${args.symbol}`;
  }
  const firstValue = Object.values(args)[0];
  return firstValue === undefined ? "" : String(firstValue);
}

interface AgentStepsProps {
  steps: AgentStep[];
  working: boolean;
}

// what the agent did, in order. it really is a sequence, so it's a numbered list
export function AgentSteps({ steps, working }: AgentStepsProps) {
  if (steps.length === 0 && !working) {
    return null;
  }
  return (
    <section aria-label="What the agent did" className="mb-4">
      <ol className="space-y-1.5 border-l-2 border-rule pl-4">
        {steps.map((step, index) => (
          <li key={index} className="text-[13.5px]">
            <span className="text-muted">{index + 1}.</span>{" "}
            <span className="font-medium">{TOOL_VERBS[step.tool] ?? step.tool}</span>{" "}
            <code className="break-all font-mono text-[12.5px]">{describeArguments(step)}</code>
            <span className="block truncate font-mono text-[12px] text-muted">
              {step.result_preview.split("\n")[0]}
            </span>
          </li>
        ))}
        {working ? (
          <li className="text-[13.5px] text-muted">
            {steps.length === 0 ? "Deciding where to look" : "Reading the results"}
            <span className="caret" aria-hidden="true" />
          </li>
        ) : null}
      </ol>
    </section>
  );
}
