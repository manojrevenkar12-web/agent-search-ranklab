export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
export const pts = (x: number) =>
  `${x >= 0 ? "+" : "\u2212"}${Math.abs(100 * x).toFixed(1)}\u00a0pts`;
export const ms = (x: number) => `${Math.round(x)}\u00a0ms`;
export const int = (x: number) => Math.round(x).toLocaleString("en");
export const host = (url: string) => url.replace(/^https?:\/\//, "");
