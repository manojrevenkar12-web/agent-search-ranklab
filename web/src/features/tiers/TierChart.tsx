import { useState } from "react";
import type { Run } from "../../shared/data/report";
import { ms, pct } from "../../shared/format";
import s from "./TierChart.module.css";

const W = 560;
const H = 240;
const M = { l: 56, r: 90, t: 20, b: 40 };

/** Each tier as a point: p95 latency against grounded@5. Up and to the left is better. */
export function TierChart({ run }: { run: Run }) {
  const [hover, setHover] = useState<string | null>(null);
  const tiers = Object.entries(run.latency).map(([name, t]) => ({
    name,
    t,
    g: run.table[name]?.all?.grounded ?? 0,
  }));
  if (!tiers.length) return null;
  const raw = Math.max(...tiers.map((d) => d.t.p95_ms)) * 1.1;
  const mag = 10 ** Math.floor(Math.log10(raw / 4));
  const step = ([1, 2, 2.5, 5, 10].find((m) => m * mag * 4 >= raw) ?? 10) * mag;
  const maxX = step * 4;
  const gs = tiers.map((d) => d.g);
  const lo = Math.floor((Math.min(...gs) - 0.02) * 50) / 50;
  const hi = Math.ceil((Math.max(...gs) + 0.01) * 50) / 50;
  const x = (v: number) => M.l + ((W - M.l - M.r) * v) / maxX;
  const y = (v: number) => M.t + (H - M.t - M.b) * (1 - (v - lo) / (hi - lo));
  const yt = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4);
  const xt = Array.from({ length: 5 }, (_, i) => (maxX * i) / 4);
  const shown = tiers.find((d) => d.name === hover);
  return (
    <div className={s.wrap}>
      <svg
        className={s.svg}
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Grounded answer at 5 against p95 latency for each tier"
      >
        {yt.map((v) => (
          <g key={v}>
            <line
              className={s.grid}
              x1={M.l}
              x2={W - M.r}
              y1={y(v)}
              y2={y(v)}
            />
            <text className={s.axis} x={M.l - 8} y={y(v) + 4} textAnchor="end">
              {pct(v, 0)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text
            key={v}
            className={s.axis}
            x={x(v)}
            y={H - M.b + 18}
            textAnchor="middle"
          >
            {Math.round(v)}
          </text>
        ))}
        <text className={s.axis} x={W - M.r} y={H - 4} textAnchor="end">
          p95 ms, one CPU thread
        </text>
        {tiers.map((d) => (
          <g
            key={d.name}
            tabIndex={0}
            onMouseEnter={() => setHover(d.name)}
            onMouseLeave={() => setHover(null)}
            onFocus={() => setHover(d.name)}
            onBlur={() => setHover(null)}
          >
            <circle cx={x(d.t.p95_ms)} cy={y(d.g)} r={14} fill="transparent" />
            <circle
              cx={x(d.t.p95_ms)}
              cy={y(d.g)}
              r={hover === d.name ? 7 : 5.5}
              className={d.name === "standard" ? s.shipped : s.dot}
            />
            <text x={x(d.t.p95_ms) + 10} y={y(d.g) + 4} className={s.label}>
              {d.name}
            </text>
          </g>
        ))}
      </svg>
      <p className={s.read} aria-live="polite">
        {shown
          ? `${shown.name}: grounded@5 ${pct(shown.g)}, p50 ${ms(shown.t.p50_ms)}, p95 ${ms(shown.t.p95_ms)}, $${shown.t.usd_per_1k.toFixed(4)} of CPU per 1,000 queries.`
          : "Hover or focus a tier for its latency and cost."}
      </p>
    </div>
  );
}
