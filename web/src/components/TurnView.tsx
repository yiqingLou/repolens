"use client";

import { useState } from "react";

import { type Citation, allCitations } from "@/lib/citations";
import type { Turn } from "@/lib/types";

import { AgentSteps } from "./AgentSteps";
import { AnswerText } from "./AnswerText";
import { SourceList } from "./SourceList";

// one question and its answer
export function TurnView({ turn }: { turn: Turn }) {
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);

  const working = turn.status === "working";
  const citations = allCitations(turn.answer);
  const waitingForFirstWord = working && turn.answer === "" && turn.mode === "ask";

  let statusLine = "";
  if (turn.status === "done" && turn.seconds !== null) {
    const how = turn.mode === "agent" ? `Agent, ${turn.steps.length} tool calls` : "One search";
    statusLine = `${how}, ${turn.seconds.toFixed(1)} s`;
  } else if (turn.status === "stopped") {
    statusLine = "Stopped";
  }

  return (
    <article className="scroll-mt-2 border-b border-rule py-7 last:min-h-[100cqh] last:border-b-0">
      <h2 className="max-w-[72ch] text-[19px] font-semibold leading-snug">{turn.question}</h2>

      <div className="mt-4">
        {turn.mode === "agent" ? (
          <AgentSteps steps={turn.steps} working={working && turn.answer === ""} />
        ) : null}

        {waitingForFirstWord ? (
          <p className="text-[14px] text-muted">
            {turn.sources.length > 0 ? "Reading the code" : "Searching the code"}
            <span className="caret" aria-hidden="true" />
          </p>
        ) : null}

        {turn.answer !== "" ? (
          <AnswerText
            answer={turn.answer}
            repo={turn.repo}
            commit={turn.commit}
            streaming={working}
            onCitationFocus={setActiveCitation}
          />
        ) : null}

        {turn.error ? (
          <p role="alert" className="mt-3 max-w-[72ch] border-l-4 border-bad pl-3 text-[14px] text-bad">
            {turn.error}
            {turn.sources.length > 0 ? " The search still worked, so the matching code is below." : ""}
          </p>
        ) : null}

        {statusLine ? <p className="mt-3 text-[13px] text-muted">{statusLine}</p> : null}

        <SourceList
          sources={turn.sources}
          citations={citations}
          activeCitation={activeCitation}
          openCited={!working}
          openFirst={turn.status === "error" ? 3 : 0}
        />
      </div>
    </article>
  );
}
