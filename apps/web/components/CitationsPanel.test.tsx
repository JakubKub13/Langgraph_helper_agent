import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { CitationsPanel } from "./CitationsPanel";
import type { Citation } from "@/lib/types";

describe("CitationsPanel", () => {
  it("returns null when citations array is empty", () => {
    const { container } = render(<CitationsPanel citations={[]} />);
    expect(container.innerHTML).toBe("");
  });

  it('renders a "Sources" heading when citations exist', () => {
    const citations: Citation[] = [
      { source_url: "https://example.com/docs" },
    ];
    render(<CitationsPanel citations={citations} />);

    expect(screen.getByText(/sources/i)).toBeInTheDocument();
  });

  it("renders each citation as a clickable link", () => {
    const citations: Citation[] = [
      { source_url: "https://example.com/a", title: "Page A" },
      { source_url: "https://example.com/b", title: "Page B" },
    ];
    render(<CitationsPanel citations={citations} />);

    const links = screen.getAllByRole("link");
    expect(links).toHaveLength(2);
    expect(links[0]).toHaveAttribute("href", "https://example.com/a");
    expect(links[1]).toHaveAttribute("href", "https://example.com/b");
  });

  it("displays citation title when available", () => {
    const citations: Citation[] = [
      { source_url: "https://example.com", title: "My Title" },
    ];
    render(<CitationsPanel citations={citations} />);

    expect(screen.getByText("My Title")).toBeInTheDocument();
  });

  it("falls back to URL hostname when title is missing", () => {
    const citations: Citation[] = [
      { source_url: "https://docs.langchain.com/guide" },
    ];
    render(<CitationsPanel citations={citations} />);

    expect(screen.getByText("docs.langchain.com")).toBeInTheDocument();
  });

  it('links open in new tab (target="_blank", rel="noopener noreferrer")', () => {
    const citations: Citation[] = [
      { source_url: "https://example.com", title: "Docs" },
    ];
    render(<CitationsPanel citations={citations} />);

    const link = screen.getByRole("link");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("displays line_range when available", () => {
    const citations: Citation[] = [
      { source_url: "https://example.com", title: "Docs", line_range: "L10-L20" },
    ];
    render(<CitationsPanel citations={citations} />);

    expect(screen.getByText("L10-L20")).toBeInTheDocument();
  });

  it("handles citations with only source_url", () => {
    const citations: Citation[] = [
      { source_url: "https://example.com/page" },
    ];
    render(<CitationsPanel citations={citations} />);

    const link = screen.getByRole("link");
    expect(link).toHaveAttribute("href", "https://example.com/page");
    expect(screen.getByText("example.com")).toBeInTheDocument();
  });

  it("deduplicates citations by source_url", () => {
    const citations: Citation[] = [
      { source_url: "https://example.com", title: "First" },
      { source_url: "https://example.com", title: "Duplicate" },
      { source_url: "https://other.com", title: "Other" },
    ];
    render(<CitationsPanel citations={citations} />);

    const links = screen.getAllByRole("link");
    expect(links).toHaveLength(2);
    // Keeps the first occurrence
    expect(screen.getByText("First")).toBeInTheDocument();
    expect(screen.getByText("Other")).toBeInTheDocument();
  });
});
