import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

const hoisted = vi.hoisted(() => ({
  invokeCalls: [] as { cmd: string; args?: Record<string, unknown> }[],
  loadGlossaryResult: "" as string | Error,
  saveGlossaryResult: undefined as undefined | Error,
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args?: Record<string, unknown>) => {
    hoisted.invokeCalls.push({ cmd, args });
    if (cmd === "load_glossary") {
      if (hoisted.loadGlossaryResult instanceof Error) throw hoisted.loadGlossaryResult;
      return hoisted.loadGlossaryResult;
    }
    if (cmd === "save_glossary") {
      if (hoisted.saveGlossaryResult instanceof Error) throw hoisted.saveGlossaryResult;
      return undefined;
    }
    return null;
  },
}));

import { GlossaryEditor } from "../src/components/GlossaryEditor";

beforeEach(() => {
  hoisted.invokeCalls.length = 0;
  hoisted.loadGlossaryResult = "";
  hoisted.saveGlossaryResult = undefined;
});

afterEach(() => {
  cleanup();
});

function lastSavePayload(): { entries: { source: string; target: string | null }[] } {
  const call = [...hoisted.invokeCalls].reverse().find((c) => c.cmd === "save_glossary");
  if (!call || typeof call.args?.json !== "string") {
    throw new Error("save_glossary was not invoked with a json string arg");
  }
  return JSON.parse(call.args.json) as { entries: { source: string; target: string | null }[] };
}

describe("GlossaryEditor — load", () => {
  it("renders entries loaded from load_glossary on mount", async () => {
    hoisted.loadGlossaryResult = JSON.stringify({
      entries: [{ source: "ciao", target: "hello" }],
    });
    render(<GlossaryEditor onSaved={vi.fn()} />);

    await waitFor(() => expect(screen.getByDisplayValue("ciao")).toBeTruthy());
    expect(screen.getByDisplayValue("hello")).toBeTruthy();
  });

  it("an empty string from load_glossary yields an empty list, no error", async () => {
    hoisted.loadGlossaryResult = "";
    render(<GlossaryEditor onSaved={vi.fn()} />);

    await waitFor(() => expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy());
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("a load failure locks editing: error banner, no empty table, no Save that could overwrite the file (fix 7)", async () => {
    hoisted.loadGlossaryResult = "{not valid json";
    render(<GlossaryEditor onSaved={vi.fn()} />);

    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    // The editable table + Save stay hidden so a Save can't overwrite the
    // on-disk glossary we merely failed to read.
    expect(screen.queryByText(/no glossary entries yet/i)).toBeNull();
    expect(screen.queryByRole("button", { name: /save glossary/i })).toBeNull();
    expect(screen.getByRole("button", { name: /^retry$/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /start with an empty glossary/i })).toBeTruthy();
  });

  it("Retry re-invokes load_glossary and recovers when the file reads cleanly (fix 7)", async () => {
    hoisted.loadGlossaryResult = "{not valid json";
    render(<GlossaryEditor onSaved={vi.fn()} />);
    await waitFor(() => expect(screen.getByRole("button", { name: /^retry$/i })).toBeTruthy());

    hoisted.loadGlossaryResult = JSON.stringify({ entries: [{ source: "ciao", target: "hello" }] });
    fireEvent.click(screen.getByRole("button", { name: /^retry$/i }));

    await waitFor(() => expect(screen.getByDisplayValue("ciao")).toBeTruthy());
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("'Start with an empty glossary' opens an editable empty list with Save enabled (fix 7)", async () => {
    hoisted.loadGlossaryResult = "{not valid json";
    render(<GlossaryEditor onSaved={vi.fn()} />);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /start with an empty glossary/i })).toBeTruthy(),
    );

    fireEvent.click(screen.getByRole("button", { name: /start with an empty glossary/i }));

    expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy();
    const saveButton = screen.getByRole("button", { name: /^save glossary$/i }) as HTMLButtonElement;
    expect(saveButton.disabled).toBe(false);
  });
});

describe("GlossaryEditor — CRUD", () => {
  it("the Add row button is disabled until a non-empty source is typed, and adds the row on click", async () => {
    render(<GlossaryEditor onSaved={vi.fn()} />);
    await waitFor(() => expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy());

    const addButton = screen.getByRole("button", { name: /^add row$/i }) as HTMLButtonElement;
    expect(addButton.disabled).toBe(true);

    const sourceInput = screen.getByLabelText(/^source$/i);
    fireEvent.change(sourceInput, { target: { value: "buongiorno" } });
    expect(addButton.disabled).toBe(false);

    fireEvent.click(addButton);
    expect(screen.getByDisplayValue("buongiorno")).toBeTruthy();
  });

  it("adds a row with a target, edits its source inline, then deletes it", async () => {
    render(<GlossaryEditor onSaved={vi.fn()} />);
    await waitFor(() => expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy());

    fireEvent.change(screen.getByLabelText(/^source$/i), { target: { value: "buongiorno" } });
    fireEvent.change(screen.getByLabelText(/target \(blank/i), { target: { value: "good morning" } });
    fireEvent.click(screen.getByRole("button", { name: /^add row$/i }));

    const rowSource = screen.getByDisplayValue("buongiorno");
    expect(screen.getByDisplayValue("good morning")).toBeTruthy();

    fireEvent.change(rowSource, { target: { value: "buonasera" } });
    expect(screen.getByDisplayValue("buonasera")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /delete row 1/i }));
    expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy();
  });

  it("normalizes an empty target to null (never-translate) when adding a row, and the payload reflects it", async () => {
    render(<GlossaryEditor onSaved={vi.fn()} />);
    await waitFor(() => expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy());

    fireEvent.change(screen.getByLabelText(/^source$/i), { target: { value: "SottoVoce" } });
    fireEvent.click(screen.getByRole("button", { name: /^add row$/i }));
    expect(screen.getByDisplayValue("SottoVoce")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^save glossary$/i }));
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "save_glossary")).toBe(true));

    expect(lastSavePayload()).toEqual({ entries: [{ source: "SottoVoce", target: null }] });
  });

  it("normalizes an existing row's target back to null when the field is cleared inline", async () => {
    hoisted.loadGlossaryResult = JSON.stringify({
      entries: [{ source: "ciao", target: "hello" }],
    });
    render(<GlossaryEditor onSaved={vi.fn()} />);
    await waitFor(() => expect(screen.getByDisplayValue("ciao")).toBeTruthy());

    fireEvent.change(screen.getByDisplayValue("hello"), { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: /^save glossary$/i }));
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "save_glossary")).toBe(true));

    expect(lastSavePayload()).toEqual({ entries: [{ source: "ciao", target: null }] });
  });

  it("Save invokes save_glossary with the exact payload shape, calls onSaved, and shows a saved indicator", async () => {
    hoisted.loadGlossaryResult = JSON.stringify({
      entries: [{ source: "ciao", target: "hello" }],
    });
    const onSaved = vi.fn();
    render(<GlossaryEditor onSaved={onSaved} />);
    await waitFor(() => expect(screen.getByDisplayValue("ciao")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /^save glossary$/i }));

    await waitFor(() => expect(screen.getByText(/^saved$/i)).toBeTruthy());
    expect(lastSavePayload()).toEqual({ entries: [{ source: "ciao", target: "hello" }] });
    expect(onSaved).toHaveBeenCalledTimes(1);
    const saveCall = hoisted.invokeCalls.find((c) => c.cmd === "save_glossary");
    expect(typeof saveCall?.args?.json).toBe("string");
  });

  it("disables Save and shows a warning when a row's source is blank", async () => {
    hoisted.loadGlossaryResult = JSON.stringify({
      entries: [{ source: "ciao", target: "hello" }],
    });
    render(<GlossaryEditor onSaved={vi.fn()} />);
    const rowSource = await screen.findByDisplayValue("ciao");

    fireEvent.change(rowSource, { target: { value: "   " } });

    expect(screen.getByText(/every row needs a source term/i)).toBeTruthy();
    const saveButton = screen.getByRole("button", { name: /^save glossary$/i }) as HTMLButtonElement;
    expect(saveButton.disabled).toBe(true);
  });

  it("shows a save-error banner when save_glossary rejects, without calling onSaved", async () => {
    hoisted.loadGlossaryResult = JSON.stringify({
      entries: [{ source: "ciao", target: "hello" }],
    });
    hoisted.saveGlossaryResult = new Error("disk full");
    const onSaved = vi.fn();
    render(<GlossaryEditor onSaved={onSaved} />);
    await waitFor(() => expect(screen.getByDisplayValue("ciao")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /^save glossary$/i }));

    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("disk full"));
    expect(onSaved).not.toHaveBeenCalled();
  });
});
