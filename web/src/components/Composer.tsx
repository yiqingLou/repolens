"use client";

import { type FormEvent, type KeyboardEvent, useRef } from "react";

import type { Mode } from "@/lib/types";

interface ComposerProps {
  repo: string;
  mode: Mode;
  onModeChange: (mode: Mode) => void;
  question: string;
  onQuestionChange: (question: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  working: boolean;
  notice: string | null; // e.g. "Ollama isn't running"
  agentAvailable: boolean; // a public demo can turn agent mode off
}

const MAX_QUESTION_CHARS = 500; // same limit as the server

// the question box at the bottom
export function Composer(props: ComposerProps) {
  const { repo, mode, onModeChange, question, onQuestionChange, onSubmit, onStop, working, notice } = props;
  const { agentAvailable } = props;
  const formRef = useRef<HTMLFormElement>(null);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!working) {
      onSubmit();
    }
  }

  // Enter sends, Shift+Enter makes a new line (and don't send while typing Chinese/Japanese with an IME)
  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      formRef.current?.requestSubmit();
    }
  }

  return (
    <form ref={formRef} onSubmit={handleSubmit} className="border-t border-rule bg-paper px-5 py-4 sm:px-8">
      <div className="mx-auto max-w-[860px]">
        {notice ? (
          <p className="mb-3 border-l-4 border-mark-edge bg-mark/50 py-1.5 pl-3 pr-2 text-[13px]">{notice}</p>
        ) : null}

        <label htmlFor="question" className="block text-[13px] font-medium">
          Ask about <span className="font-mono">{repo}</span>
        </label>
        <textarea
          id="question"
          name="question"
          required
          rows={2}
          maxLength={MAX_QUESTION_CHARS}
          value={question}
          onChange={(event) => onQuestionChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Where are redirects handled?"
          enterKeyHint="send"
          className="mt-1.5 block w-full resize-y border border-rule bg-paper px-3 py-2 text-[15px] placeholder:text-muted/70"
        />

        <div className="mt-3 flex flex-wrap items-end justify-between gap-3">
          {agentAvailable ? (
            <fieldset>
              <legend className="text-[13px] font-medium">How to answer</legend>
              <div className="mt-1 flex flex-wrap gap-x-5 gap-y-1">
                <ModeOption
                  value="ask"
                  current={mode}
                  onChange={onModeChange}
                  title="Ask"
                  detail="one search, fast"
                />
                <ModeOption
                  value="agent"
                  current={mode}
                  onChange={onModeChange}
                  title="Agent"
                  detail="several searches, slower"
                />
              </div>
            </fieldset>
          ) : (
            <p className="text-[13px] text-muted">One search per question. Agent mode is off on this server.</p>
          )}

          {working ? (
            <button
              type="button"
              onClick={onStop}
              className="border border-ink bg-paper px-5 py-2 text-[14px] font-medium hover:bg-ink hover:text-paper"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              className="border border-link bg-link px-5 py-2 text-[14px] font-medium text-paper hover:border-link-deep hover:bg-link-deep"
            >
              {mode === "agent" ? "Run agent" : "Ask"}
            </button>
          )}
        </div>
      </div>
    </form>
  );
}

function ModeOption({
  value,
  current,
  onChange,
  title,
  detail,
}: {
  value: Mode;
  current: Mode;
  onChange: (mode: Mode) => void;
  title: string;
  detail: string;
}) {
  const id = `mode-${value}`;
  return (
    <div className="flex items-baseline gap-1.5">
      <input
        id={id}
        type="radio"
        name="mode"
        value={value}
        checked={current === value}
        onChange={() => onChange(value)}
        className="translate-y-[1px] accent-link"
      />
      <label htmlFor={id} className="text-[13.5px]">
        <span className="font-medium">{title}</span> <span className="text-muted">({detail})</span>
      </label>
    </div>
  );
}
