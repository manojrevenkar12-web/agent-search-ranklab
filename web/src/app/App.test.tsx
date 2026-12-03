import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import fixture from "../test/report.fixture.json";
import { App } from "./App";

function serve(body: unknown, ok = true) {
  vi.stubGlobal(
    "fetch",
    vi.fn(() =>
      Promise.resolve({
        ok,
        status: ok ? 200 : 404,
        json: () => Promise.resolve(body),
      }),
    ),
  );
}

afterEach(() => vi.unstubAllGlobals());

test("leads with what the agent reads first", async () => {
  serve(fixture);
  render(<App />);
  expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
    "What the agent reads first",
  );
  expect(screen.getByRole("list", { name: "Gates" })).toBeInTheDocument();
});

test("switches between questions where the rankers disagree", async () => {
  serve(fixture);
  render(<App />);
  await screen.findByRole("heading", { level: 1 });
  const tab = screen.getAllByRole("tab").at(-1) as HTMLElement;
  await userEvent.click(tab);
  expect(tab).toHaveAttribute("aria-selected", "true");
  expect(
    screen.getByRole("region", { name: "Shipped ranker" }),
  ).toBeInTheDocument();
});

test("lists every design", async () => {
  serve(fixture);
  render(<App />);
  await screen.findByRole("heading", { level: 1 });
  expect(
    screen.getByRole("table", {
      name: /Grounded answer at 5 for every design/,
    }),
  ).toBeInTheDocument();
});

test("a missing report offers a retry", async () => {
  serve({}, false);
  render(<App />);
  expect(await screen.findByRole("alert")).toHaveTextContent("rank report");
});
