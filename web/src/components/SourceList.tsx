"use client";

import { useState } from "react";

import { type Citation, citationMatchesHit } from "@/lib/citations";
import type { Hit } from "@/lib/types";

const PREVIEW_LINES = 16;

interface SourceListProps {
  sources: Hit[];
  citations: Citation[]; // every citation in the answer
  activeCitation: Citation | null; // the one the mouse / keyboard is on right now
  openCited: boolean; // open cited sources by default (off while the answer is still being written)
  openFirst: number; // open this many by default even if uncited (used when there's no answer)
}

// the code the answer was built from. cited ones open by default and get the yellow gutter
export function SourceList({ sources, citations, activeCitation, openCited, openFirst }: SourceListProps) {
  // what the user opened/closed by hand wins over the automatic choice
  const [manualOpen, setManualOpen] = useState<Record<number, boolean>>({});

  if (sources.length === 0) {
    return null;
  }

  return (
    <section aria-label="Code the answer was based on" className="mt-5">
      <h3 className="text-[13px] font-medium text-muted">
        Code searched for this answer ({sources.length})
      </h3>
      <ul className="mt-2 border-t border-rule">
        {sources.map((hit, index) => {
          const cited = citations.some((citation) => citationMatchesHit(citation, hit));
          const active = activeCitation !== null && citationMatchesHit(activeCitation, hit);
          const automaticOpen = (cited && openCited) || index < openFirst;
          const open = manualOpen[index] ?? automaticOpen;
          const panelId = `source-${hit.file_path}-${hit.start_line}`.replace(/[^a-zA-Z0-9-]/g, "-");

          return (
            <li
              key={`${hit.file_path}:${hit.start_line}`}
              className={`border-b border-rule border-l-4 ${cited ? "border-l-mark-edge" : "border-l-transparent"} ${active ? "bg-mark/40" : ""}`}
            >
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 py-2 pl-3 pr-1">
                <button
                  type="button"
                  aria-expanded={open}
                  aria-controls={panelId}
                  onClick={() => setManualOpen((previous) => ({ ...previous, [index]: !open }))}
                  className="flex min-w-0 flex-1 items-baseline gap-2 text-left"
                >
                  <span aria-hidden="true" className="w-3 shrink-0 font-mono text-[12px] text-muted">
                    {open ? "−" : "+"}
                  </span>
                  <span className="min-w-0 break-all font-mono text-[13px]">
                    {hit.file_path}
                    <span className="text-muted">
                      :{hit.start_line}–{hit.end_line}
                    </span>
                  </span>
                  {hit.symbol && !hit.symbol.startsWith("<module") ? (
                    <span className="hidden shrink-0 font-mono text-[13px] font-medium sm:inline">
                      {hit.symbol}
                    </span>
                  ) : null}
                </button>
                {cited ? <span className="bg-mark px-1.5 text-[12px] font-medium">Cited</span> : null}
                <a
                  href={hit.url}
                  target="_blank"
                  rel="noreferrer"
                  className="shrink-0 text-[13px] text-link underline-offset-2 hover:underline"
                >
                  Open on GitHub
                </a>
              </div>
              {open ? <SourceCode id={panelId} hit={hit} marked={cited} /> : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function SourceCode({ id, hit, marked }: { id: string; hit: Hit; marked: boolean }) {
  const [showAll, setShowAll] = useState(false);

  // the indexer adds two helper lines that aren't in the real file:
  //   "# (continued) def foo(...)" on top of part 2+ of a long function
  //   "# methods: a, b, c" at the bottom of a class header
  // they must not get a line number, or every number after them would be off by one
  let lines = hit.code.split("\n");
  let leadingNote: string | null = null;
  let trailingNote: string | null = null;
  if (/^\s*(#|\/\/) \(continued\)/.test(lines[0] ?? "")) {
    leadingNote = lines[0];
    lines = lines.slice(1);
  }
  if (/^\s*(#|\/\/) methods: /.test(lines[lines.length - 1] ?? "")) {
    trailingNote = lines[lines.length - 1];
    lines = lines.slice(0, -1);
  }

  const tooLong = lines.length > PREVIEW_LINES + 4;
  const visibleLines = tooLong && !showAll ? lines.slice(0, PREVIEW_LINES) : lines;
  const numberWidth = String(hit.start_line + lines.length).length;

  return (
    <div id={id} className="pb-2 pl-3">
      <div className="overflow-x-auto bg-wash py-2 font-mono text-[12.5px] leading-[1.6]">
        {leadingNote ? <div className="px-3 text-muted">{leadingNote.trim()}</div> : null}
        {visibleLines.map((line, index) => (
          <div key={index} className="flex">
            <span
              aria-hidden="true"
              className={`shrink-0 select-none border-r-2 px-2 text-right text-muted ${marked ? "border-mark-edge bg-mark" : "border-rule"}`}
              style={{ minWidth: `${numberWidth + 2}ch` }}
            >
              {hit.start_line + index}
            </span>
            <code className="whitespace-pre px-3" style={{ tabSize: 4 }}>
              {line === "" ? " " : line}
            </code>
          </div>
        ))}
        {trailingNote && (showAll || !tooLong) ? (
          <div className="px-3 text-muted">{trailingNote.trim()}</div>
        ) : null}
      </div>
      {tooLong ? (
        <button
          type="button"
          onClick={() => setShowAll(!showAll)}
          className="mt-1 text-[13px] text-link underline-offset-2 hover:underline"
        >
          {showAll ? "Show fewer lines" : `Show all ${lines.length} lines`}
        </button>
      ) : null}
    </div>
  );
}
