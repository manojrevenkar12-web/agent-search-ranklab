import type { Run } from "../../shared/data/report";
import { int, pct } from "../../shared/format";
import s from "./Audit.module.css";

/** String-match labels, checked against provenance on every candidate the rankers saw. */
export function Audit({ run }: { run: Run }) {
  const a = run.label_audit;
  const p = run.table.production?.all?.grounded ?? 0;
  const sh = run.table.standard?.all?.grounded ?? 0;
  const kinds = Object.entries(a.false_positive_kinds).sort(
    (x, y) => y[1] - x[1],
  );
  return (
    <div className={s.grid}>
      <div>
        <h3>
          String matching calls {int(a.naive_positive)} pages answer-bearing
        </h3>
        <p>
          {int(a.agree)} of them are ({pct(a.naive_precision)}). The rest
          contain the answer's words by accident:
        </p>
        <ul className={s.kinds}>
          {kinds.map(([k, v]) => (
            <li key={k}>
              <span>{k}</span>
              <b>{int(v)}</b>
            </li>
          ))}
        </ul>
      </div>
      <div>
        <h3>It cannot see a wrong answer</h3>
        <p>
          {int(a.stale_or_corrupted_invisible_to_naive)} candidates state an old
          or corrupted value. To string matching they are misses, so it never
          penalises a ranker for putting them first.
        </p>
      </div>
      <div>
        <h3>So it flatters every ranker</h3>
        <p>
          &ldquo;Answer string in the top 5&rdquo; reports production at{" "}
          {pct(a.naive_hit_at_5.production ?? 0)} and the shipped ranker at{" "}
          {pct(a.naive_hit_at_5.standard ?? 0)}. Grounded@5 is {pct(p)} and{" "}
          {pct(sh)}.
        </p>
      </div>
    </div>
  );
}
