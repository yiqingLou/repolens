import type { Hit } from "./types";

// "[src/requests/sessions.py:186-265]" in an answer -> a link to those exact lines on GitHub

export interface Citation {
  file: string;
  start: number;
  end: number;
}

export type AnswerPiece =
  | { kind: "text"; text: string }
  | { kind: "code"; text: string }
  | { kind: "bold"; text: string }
  | { kind: "citation"; citation: Citation };

export type AnswerBlock =
  | { kind: "paragraph"; pieces: AnswerPiece[] }
  | { kind: "list"; ordered: boolean; items: AnswerPiece[][] }
  | { kind: "codeblock"; text: string };

const ONE_CITATION = /^\s*([^\s:,[\]]+):(\d+)(?:\s*[-–]\s*(\d+))?\s*$/;

// "src/a.py:12-40" or "src/a.py:12-40, src/b.py:5" -> citations, or null if it isn't one
function parseBracketContent(content: string): Citation[] | null {
  const citations: Citation[] = [];
  for (const part of content.split(",")) {
    const match = ONE_CITATION.exec(part);
    if (!match) {
      return null;
    }
    const start = Number(match[2]);
    const end = match[3] ? Number(match[3]) : start;
    citations.push({ file: match[1], start: Math.min(start, end), end: Math.max(start, end) });
  }
  return citations.length > 0 ? citations : null;
}

// split one line of text into plain text, `code`, **bold** and [citations]
export function parseInline(text: string): AnswerPiece[] {
  const pieces: AnswerPiece[] = [];
  const tokenPattern = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\[([^[\]\n]+)\]/g;
  let lastIndex = 0;
  let match = tokenPattern.exec(text);

  while (match !== null) {
    let replacement: AnswerPiece[] | null = null;
    if (match[1] !== undefined) {
      replacement = [{ kind: "code", text: match[1] }];
    } else if (match[2] !== undefined) {
      replacement = [{ kind: "bold", text: match[2] }];
    } else if (match[3] !== undefined) {
      const citations = parseBracketContent(match[3]);
      if (citations) {
        replacement = citations.map((citation) => ({ kind: "citation", citation }));
      }
    }

    if (replacement) {
      if (match.index > lastIndex) {
        pieces.push({ kind: "text", text: text.slice(lastIndex, match.index) });
      }
      pieces.push(...replacement);
      lastIndex = match.index + match[0].length;
    }
    match = tokenPattern.exec(text);
  }

  if (lastIndex < text.length) {
    pieces.push({ kind: "text", text: text.slice(lastIndex) });
  }
  return pieces;
}

// the small slice of markdown that LLM answers actually use: paragraphs, lists, ``` code fences
export function parseAnswer(answer: string): AnswerBlock[] {
  const blocks: AnswerBlock[] = [];
  const fenceParts = answer.split("```");

  fenceParts.forEach((part, partIndex) => {
    const insideFence = partIndex % 2 === 1;
    if (insideFence) {
      // drop the language name on the first line (```python)
      const withoutLanguage = part.replace(/^[a-zA-Z0-9_+-]*\n/, "");
      blocks.push({ kind: "codeblock", text: withoutLanguage.replace(/\n$/, "") });
      return;
    }

    let paragraphLines: string[] = [];
    let listItems: AnswerPiece[][] = [];
    let listIsOrdered = false;

    const flushParagraph = () => {
      if (paragraphLines.length > 0) {
        blocks.push({ kind: "paragraph", pieces: parseInline(paragraphLines.join(" ")) });
        paragraphLines = [];
      }
    };
    const flushList = () => {
      if (listItems.length > 0) {
        blocks.push({ kind: "list", ordered: listIsOrdered, items: listItems });
        listItems = [];
      }
    };

    for (const rawLine of part.split("\n")) {
      const line = rawLine.trim();
      const bullet = /^[-*]\s+(.*)$/.exec(line);
      const numbered = /^\d+[.)]\s+(.*)$/.exec(line);

      if (line === "") {
        flushParagraph();
        flushList();
      } else if (bullet || numbered) {
        flushParagraph();
        const ordered = numbered !== null;
        if (listItems.length > 0 && ordered !== listIsOrdered) {
          flushList();
        }
        listIsOrdered = ordered;
        listItems.push(parseInline((bullet ?? numbered)![1]));
      } else if (/^#{1,6}\s+/.test(line)) {
        // headings in a short answer are overkill, show them as a bold line
        flushParagraph();
        flushList();
        blocks.push({ kind: "paragraph", pieces: [{ kind: "bold", text: line.replace(/^#{1,6}\s+/, "") }] });
      } else {
        flushList();
        paragraphLines.push(line);
      }
    }
    flushParagraph();
    flushList();
  });

  return blocks;
}

export function allCitations(answer: string): Citation[] {
  const found: Citation[] = [];
  for (const block of parseAnswer(answer)) {
    const pieceLists = block.kind === "paragraph" ? [block.pieces] : block.kind === "list" ? block.items : [];
    for (const pieces of pieceLists) {
      for (const piece of pieces) {
        if (piece.kind === "citation") {
          found.push(piece.citation);
        }
      }
    }
  }
  return found;
}

export function citationUrl(repo: string, commit: string | null, citation: Citation): string {
  const encodedPath = citation.file.split("/").map(encodeURIComponent).join("/");
  const ref = commit ?? "HEAD";
  const lines = citation.start === citation.end ? `L${citation.start}` : `L${citation.start}-L${citation.end}`;
  return `https://github.com/${repo}/blob/${ref}/${encodedPath}#${lines}`;
}

export function citationLabel(citation: Citation): string {
  const fileName = citation.file.split("/").pop() ?? citation.file;
  const lines = citation.start === citation.end ? `${citation.start}` : `${citation.start}–${citation.end}`;
  return `${fileName}:${lines}`;
}

// does this citation point into this search hit? (same file, lines overlap)
export function citationMatchesHit(citation: Citation, hit: Hit): boolean {
  const sameFile = citation.file === hit.file_path || hit.file_path.endsWith(`/${citation.file}`);
  return sameFile && citation.start <= hit.end_line && hit.start_line <= citation.end;
}
