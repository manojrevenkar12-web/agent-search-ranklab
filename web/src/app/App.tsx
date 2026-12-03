import { useState } from "react";
import { Audit } from "../features/audit/Audit";
import { Causes } from "../features/causes/Causes";
import { DesignBars } from "../features/designs/DesignBars";
import { Serp } from "../features/serp/Serp";
import { Ablation } from "../features/signals/Ablation";
import { TierChart } from "../features/tiers/TierChart";
import { type Report, type Run, useReport } from "../shared/data/report";
import { int, pct, pts } from "../shared/format";
import { Empty, ErrorState, Loading } from "../shared/ui/states";
import s from "./App.module.css";

type Split = "heldout" | "dev";

function Lede({ run }: { run: Run }) {
  const p = run.table.production?.all;
  const sh = run.table.standard?.all;
  const ci = run.ci_vs_production.standard;
  if (!p || !sh || !ci) return null;
  return (
    <p className={s.lede}>
      On {int(run.queries)} questions about topics no model trained on, the
      first page an agent reads states the current answer {pct(sh.grounded)} of
      the time with the shipped ranker, against {pct(p.grounded)} with
      relevance-only ranking ({pts(ci[0])}, 95% interval {pts(ci[1])} to{" "}
      {pts(ci[2])}).
    </p>
  );
}

function Gates({ run }: { run: Run }) {
  return (
    <ul className={s.gates} aria-label="Gates">
      {run.gates.rows.map((g) => (
        <li key={g.gate} className={s.gate}>
          <span className={g.pass ? s.pass : s.fail}>
            {g.pass ? "Pass" : "Fail"}
          </span>
          <span>{g.gate}</span>
        </li>
      ))}
    </ul>
  );
}

function Console({ report }: { report: Report }) {
  const [split, setSplit] = useState<Split>(report.heldout ? "heldout" : "dev");
  const run = report[split];
  return (
    <main className={s.page}>
      <header className={s.top}>
        <div>
          <h1 className={s.title}>What the agent reads first</h1>
          <p className={s.sub}>
            Ranking for AI-agent web search: real questions and paragraphs
            (SQuAD 2.0), a simulated web of copies, stale pages and keyword
            stuffing around them.
          </p>
        </div>
        <div className={s.toggle} role="group" aria-label="Split">
          {(
            [
              ["heldout", "Held-out topics"],
              ["dev", "Development"],
            ] as const
          ).map(([id, name]) => (
            <button
              key={id}
              type="button"
              aria-pressed={split === id}
              disabled={!report[id]}
              onClick={() => setSplit(id)}
            >
              {name}
            </button>
          ))}
        </div>
      </header>
      {!run ? (
        <Empty title="This split has not run yet">
          Run <code>rank run {split}</code>, then <code>rank report</code>.
        </Empty>
      ) : (
        <>
          <Lede run={run} />
          <section className={s.section} aria-labelledby="serp">
            <h2 id="serp">Same question, two rankers</h2>
            <p className={s.note}>
              Questions where production and the shipped ranker disagree. The
              outlined result is the first one that states a value: the one an
              agent would quote.
            </p>
            {run.examples.length ? (
              <Serp examples={run.examples} />
            ) : (
              <p>The two rankers agree on every question in this split.</p>
            )}
          </section>
          <section className={s.section} aria-labelledby="designs">
            <h2 id="designs">Every design, same candidates</h2>
            <DesignBars run={run} />
          </section>
          <section className={s.section} aria-labelledby="gates">
            <h2 id="gates">Gates, fixed before the held-out run</h2>
            <Gates run={run} />
          </section>
          <section className={s.section} aria-labelledby="tiers">
            <h2 id="tiers">Tiers: quality against latency</h2>
            <TierChart run={run} />
          </section>
          <section className={s.section} aria-labelledby="signals">
            <h2 id="signals">What each signal group is worth</h2>
            <Ablation run={run} />
          </section>
          <section className={s.section} aria-labelledby="audit">
            <h2 id="audit">Checking the labels behind the numbers</h2>
            <Audit run={run} />
          </section>
          <section className={s.section} aria-labelledby="causes">
            <h2 id="causes">Failures, attributed</h2>
            <Causes run={run} />
          </section>
        </>
      )}
      <p className={s.limits}>
        The text is real; the web around it is simulated, so the size of each
        signal's gain depends on how much staleness, duplication and stuffing
        the simulation contains. Both neural models are small and trained from
        scratch; latency is one CPU thread, no GPU.
      </p>
    </main>
  );
}

export function App() {
  const [load, retry] = useReport();
  if (load.state === "loading")
    return (
      <main className={s.page}>
        <Loading />
      </main>
    );
  if (load.state === "error")
    return (
      <main className={s.page}>
        <ErrorState message={load.message} onRetry={retry} />
      </main>
    );
  return <Console report={load.report} />;
}
