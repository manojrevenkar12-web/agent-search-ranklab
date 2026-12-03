import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import type { Example, Page } from "../../shared/data/report";
import { host } from "../../shared/format";
import { dur, ease } from "../../shared/theme/motion";
import s from "./Serp.module.css";

const TAG: Record<Page["label"], { cls: string; text: string }> = {
  "current answer": { cls: s.current ?? "", text: "States the current value" },
  "stale or corrupted value": {
    cls: s.stale ?? "",
    text: "States an old or wrong value",
  },
  "keyword-stuffed": { cls: s.stuffed ?? "", text: "Keyword-stuffed" },
  "no answer": { cls: s.none ?? "", text: "No value for this fact" },
};

const WHY: Record<string, string> = {
  "stale or corrupted copy ranked first":
    "Production puts a copy with an old value first.",
  "duplicates above it":
    "Production fills the top 5 with copies of pages that do not answer.",
  "keyword-stuffed pages above it":
    "Production ranks keyword-stuffed pages above the answer.",
};

function firstStatement(pages: Page[]) {
  return pages.findIndex(
    (p) =>
      p.label === "current answer" || p.label === "stale or corrupted value",
  );
}

function verdict(pages: Page[]) {
  const i = firstStatement(pages);
  if (i < 0) return { ok: false, text: "No page in the top 5 states a value." };
  return pages[i]?.label === "current answer"
    ? {
        ok: true,
        text: `The agent reads result ${i + 1} first: the current value.`,
      }
    : {
        ok: false,
        text: `The agent reads result ${i + 1} first: a value that is out of date or wrong.`,
      };
}

function Column({ title, pages }: { title: string; pages: Page[] }) {
  const seen = new Set<number>();
  const v = verdict(pages);
  const first = firstStatement(pages);
  return (
    <section className={s.col} aria-label={title}>
      <h3 className={s.colTitle}>{title}</h3>
      <ol className={s.list}>
        <AnimatePresence initial={false}>
          {pages.map((p, i) => {
            const dup = seen.has(p.cluster);
            seen.add(p.cluster);
            const tag = TAG[p.label];
            return (
              <motion.li
                key={p.url}
                layout
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: dur.standard, ease }}
                className={`${s.row} ${i === first ? s.read : ""}`}
              >
                <span className={s.rank}>{i + 1}</span>
                <div className={s.body}>
                  <div className={s.meta}>
                    <span className={s.url}>{host(p.url)}</span>
                    <span>
                      {p.age_days.toLocaleString("en")}{" "}
                      {p.age_days === 1 ? "day" : "days"} old
                    </span>
                  </div>
                  <p className={s.snippet}>{p.snippet}…</p>
                  <div className={s.tags}>
                    <span className={`${s.tag} ${tag.cls}`}>{tag.text}</span>
                    {dup && (
                      <span className={`${s.tag} ${s.dup}`}>
                        Copy of a page above
                      </span>
                    )}
                  </div>
                </div>
              </motion.li>
            );
          })}
        </AnimatePresence>
      </ol>
      <p className={v.ok ? s.ok : s.bad}>{v.text}</p>
    </section>
  );
}

export function Serp({ examples }: { examples: Example[] }) {
  const [i, setI] = useState(0);
  const ex = examples[i];
  if (!ex) return null;
  return (
    <div>
      <div
        className={s.pick}
        role="tablist"
        aria-label="Questions where the two rankers disagree"
      >
        {examples.map((e, j) => (
          <button
            key={e.qid}
            type="button"
            role="tab"
            aria-selected={i === j}
            className={s.q}
            onClick={() => setI(j)}
          >
            {e.question}
          </button>
        ))}
      </div>
      <p className={s.answer}>
        Current answer: <b>{ex.answers.join(" / ")}</b>. {WHY[ex.cause] ?? ""}
      </p>
      <div className={s.cols}>
        <Column
          title="Production: relevance only"
          pages={ex.lists.production}
        />
        <Column title="Shipped ranker" pages={ex.lists.standard} />
      </div>
    </div>
  );
}
