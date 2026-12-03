import { useCallback, useEffect, useState } from "react";

export interface Metrics {
  grounded: number;
  current: number;
  conflict: number;
  ndcg: number;
  rr: number;
  dup_share: number;
  spam_share: number;
}

export interface Page {
  url: string;
  age_days: number;
  label:
    | "current answer"
    | "stale or corrupted value"
    | "keyword-stuffed"
    | "no answer";
  kind: string;
  cluster: number;
  snippet: string;
}

export interface Example {
  qid: string;
  question: string;
  answers: string[];
  cause: string;
  lists: { production: Page[]; standard: Page[] };
}

export interface Tier {
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
  usd_per_1k: number;
  cross_depth: number;
  ranker: string;
  runtime: string;
}

export interface Gate {
  gate: string;
  value: number;
  limit: string;
  pass: boolean;
}

export interface Run {
  split: "dev" | "heldout";
  queries: number;
  index_pages: number;
  page_kinds: Record<string, number>;
  slices: Record<string, number>;
  table: Record<string, Record<string, Metrics>>;
  ci_vs_production: Record<string, [number, number, number]>;
  latency: Record<string, Tier>;
  label_audit: {
    candidates: number;
    naive_positive: number;
    agree: number;
    naive_precision: number;
    false_positive_kinds: Record<string, number>;
    stale_or_corrupted_invisible_to_naive: number;
    naive_hit_at_5: Record<string, number>;
  };
  causes: {
    production: Record<string, number>;
    standard: Record<string, number>;
  };
  examples: Example[];
  gates: { rows: Gate[]; pass: boolean };
}

export interface Report {
  dev: Run | null;
  heldout: Run | null;
}

export type Load =
  | { state: "loading" }
  | { state: "error"; message: string }
  | { state: "ready"; report: Report };

export function useReport(url = "./data/report.json"): [Load, () => void] {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => {
    setLoad({ state: "loading" });
    setAttempt((a) => a + 1);
  }, []);
  useEffect(() => {
    let live = true;
    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`${url} answered ${r.status}`);
        return r.json() as Promise<Report>;
      })
      .then((report) => live && setLoad({ state: "ready", report }))
      .catch(
        (e: unknown) =>
          live &&
          setLoad({
            state: "error",
            message: e instanceof Error ? e.message : String(e),
          }),
      );
    return () => {
      live = false;
    };
  }, [url, attempt]);
  return [load, retry];
}
