import type { ReactNode } from "react";

import {
  type AnswerPiece,
  type Citation,
  citationLabel,
  citationUrl,
  parseAnswer,
} from "@/lib/citations";

interface AnswerTextProps {
  answer: string;
  repo: string;
  commit: string | null;
  streaming: boolean;
  onCitationFocus: (citation: Citation | null) => void;
}

// the answer, with [file:lines] turned into yellow-marked links to those lines on GitHub
export function AnswerText({ answer, repo, commit, streaming, onCitationFocus }: AnswerTextProps) {
  const blocks = parseAnswer(answer);

  const renderPieces = (pieces: AnswerPiece[]): ReactNode[] =>
    pieces.map((piece, index) => {
      if (piece.kind === "code") {
        return (
          <code key={index} className="rounded-sm bg-wash px-1 py-0.5 font-mono text-[0.9em]">
            {piece.text}
          </code>
        );
      }
      if (piece.kind === "bold") {
        return (
          <strong key={index} className="font-semibold">
            {piece.text}
          </strong>
        );
      }
      if (piece.kind === "citation") {
        const citation = piece.citation;
        return (
          <a
            key={index}
            href={citationUrl(repo, commit, citation)}
            target="_blank"
            rel="noreferrer"
            title={`Open ${citation.file} lines ${citation.start}-${citation.end} on GitHub`}
            onMouseEnter={() => onCitationFocus(citation)}
            onMouseLeave={() => onCitationFocus(null)}
            onFocus={() => onCitationFocus(citation)}
            onBlur={() => onCitationFocus(null)}
            className="mx-0.5 inline-block border-l-2 border-mark-edge bg-mark px-1.5 font-mono text-[0.85em] leading-snug text-ink no-underline hover:underline"
          >
            {citationLabel(citation)}
          </a>
        );
      }
      return <span key={index}>{piece.text}</span>;
    });

  const lastBlockIndex = blocks.length - 1;
  const caret = streaming ? <span className="caret" aria-hidden="true" /> : null;

  return (
    <div className="max-w-[72ch] space-y-3 text-[15.5px] leading-[1.65]">
      {blocks.map((block, blockIndex) => {
        const isLast = blockIndex === lastBlockIndex;
        if (block.kind === "codeblock") {
          return (
            <pre
              key={blockIndex}
              className="overflow-x-auto bg-wash px-3 py-2 font-mono text-[13px] leading-relaxed"
            >
              <code>{block.text}</code>
            </pre>
          );
        }
        if (block.kind === "list") {
          const ListTag = block.ordered ? "ol" : "ul";
          return (
            <ListTag
              key={blockIndex}
              className={`space-y-1 pl-5 ${block.ordered ? "list-decimal" : "list-disc"}`}
            >
              {block.items.map((item, itemIndex) => (
                <li key={itemIndex}>
                  {renderPieces(item)}
                  {isLast && itemIndex === block.items.length - 1 ? caret : null}
                </li>
              ))}
            </ListTag>
          );
        }
        return (
          <p key={blockIndex}>
            {renderPieces(block.pieces)}
            {isLast ? caret : null}
          </p>
        );
      })}
      {blocks.length === 0 && streaming ? <p>{caret}</p> : null}
    </div>
  );
}
