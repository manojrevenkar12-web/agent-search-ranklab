import type { Run } from "../../shared/data/report";
import { pct, pts } from "../../shared/format";
import s from "./Ablation.module.css";

const GROUPS: [string, string][] = [
  ["freshness", "Freshness: page age, age against other copies"],
  ["duplicates", "Duplicates: cluster size, copies collapsed"],
  ["source", "Source: domain agreement with other copies"],
  ["stuffing", "Stuffing: repeated terms, vocabulary spread"],
  ["freshness+source", "Freshness and source together"],
];

/** Grounded@5 lost when one signal group is removed from the shipped ranker and it is retrained. */
export function Ablation({ run }: { run: Run }) {
  const full = run.table.standard?.all?.grounded ?? 0;
  const rows = GROUPS.map(([g, label]) => ({
    g,
    label,
    d: (run.table[`standard-no-${g}`]?.all?.grounded ?? full) - full,
  }));
  const max = Math.max(0.01, ...rows.map((r) => Math.abs(r.d)));
  return (
    <ul
      className={s.list}
      aria-label="Change in grounded answer at 5 without each signal group"
    >
      {rows.map((r) => (
        <li key={r.g} className={s.row}>
          <span className={s.label}>{r.label}</span>
          <span className={s.track} aria-hidden="true">
            <span
              className={r.d < 0 ? s.neg : s.pos}
              style={{ width: `${(48 * Math.abs(r.d)) / max}%` }}
            />
          </span>
          <span className={s.val}>{pts(r.d)}</span>
        </li>
      ))}
      <li className={s.note}>Shipped ranker with every group: {pct(full)}.</li>
    </ul>
  );
}
