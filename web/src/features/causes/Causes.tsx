import type { Run } from "../../shared/data/report";
import { int } from "../../shared/format";
import s from "../designs/DesignBars.module.css";

/** Every question the ranker got wrong, with the reason found by inspecting its top 5. */
export function Causes({ run }: { run: Run }) {
  const c = run.causes;
  const keys = [
    ...new Set([...Object.keys(c.production), ...Object.keys(c.standard)]),
  ].sort((a, b) => (c.production[b] ?? 0) - (c.production[a] ?? 0));
  if (!keys.length) return <p>No failures to attribute.</p>;
  return (
    <table className={s.table}>
      <caption className="sr-only">
        Failed questions by cause, production against the shipped ranker
      </caption>
      <thead>
        <tr>
          <th scope="col">Why grounded@5 failed</th>
          <th scope="col" className={s.num}>
            Production
          </th>
          <th scope="col" className={s.num}>
            Shipped
          </th>
        </tr>
      </thead>
      <tbody>
        {keys.map((k) => (
          <tr key={k}>
            <th scope="row">{k}</th>
            <td className={s.num}>{int(c.production[k] ?? 0)}</td>
            <td className={s.num}>{int(c.standard[k] ?? 0)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
