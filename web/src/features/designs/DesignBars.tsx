import { motion } from "framer-motion";
import type { Run } from "../../shared/data/report";
import { pct } from "../../shared/format";
import { dur, ease } from "../../shared/theme/motion";
import s from "./DesignBars.module.css";

const ROWS: [string, string][] = [
  ["bm25", "Keyword search (BM25)"],
  ["hybrid", "Hybrid retrieval (BM25 + bi-encoder)"],
  ["cross-encoder", "Hybrid + cross-encoder rerank"],
  ["production", "Production: learned ranker, relevance features only"],
  ["flash", "Flash: learned ranker, no cross-encoder"],
  ["fast", "Fast: cross-encoder int8 on the top 10"],
  ["standard", "Standard: cross-encoder on the top 30 (shipped)"],
];

export function DesignBars({ run }: { run: Run }) {
  return (
    <table className={s.table}>
      <caption className="sr-only">
        Grounded answer at 5 for every design, same candidates, same questions
      </caption>
      <thead>
        <tr>
          <th scope="col">Design</th>
          <th scope="col">Grounded@5</th>
          <th scope="col" className={s.num}>
            Stale copy in top 5
          </th>
          <th scope="col" className={s.num}>
            Duplicate slots @10
          </th>
        </tr>
      </thead>
      <tbody>
        {ROWS.map(([k, label]) => {
          const m = run.table[k]?.all;
          if (!m) return null;
          return (
            <tr key={k} className={k === "standard" ? s.shipped : undefined}>
              <th scope="row">{label}</th>
              <td>
                <div className={s.track}>
                  <motion.div
                    className={s.bar}
                    initial={false}
                    animate={{ width: `${70 * m.grounded}%` }}
                    transition={{ duration: dur.standard, ease }}
                  />
                  <span>{pct(m.grounded)}</span>
                </div>
              </td>
              <td className={s.num}>{pct(m.conflict)}</td>
              <td className={s.num}>{pct(m.dup_share)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
