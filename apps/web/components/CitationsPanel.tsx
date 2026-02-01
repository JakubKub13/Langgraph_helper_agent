import type { Citation } from "@/lib/types";

interface CitationsPanelProps {
  citations: Citation[];
}

function getHostname(url: string): string {
  try {
    return new URL(url).hostname;
  } catch {
    return url;
  }
}

function deduplicate(citations: Citation[]): Citation[] {
  const seen = new Set<string>();
  const result: Citation[] = [];
  for (const c of citations) {
    if (!seen.has(c.source_url)) {
      seen.add(c.source_url);
      result.push(c);
    }
  }
  return result;
}

export function CitationsPanel({ citations }: CitationsPanelProps) {
  const unique = deduplicate(citations);
  if (unique.length === 0) return null;

  return (
    <div className="mt-2 rounded-lg bg-slate-50 border border-slate-200 p-3">
      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">
        Sources
      </h4>
      <ul className="space-y-1">
        {unique.map((citation) => (
          <li key={citation.source_url}>
            <a
              href={citation.source_url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-sm text-indigo-600 hover:text-indigo-800 hover:underline"
            >
              {citation.title ?? getHostname(citation.source_url)}
            </a>
            {citation.line_range && (
              <span className="text-xs text-slate-400 ml-2">
                {citation.line_range}
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
