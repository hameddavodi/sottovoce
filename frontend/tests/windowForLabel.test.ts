import { describe, expect, it } from "vitest";
import { windowForLabel } from "../src/windowForLabel";

describe("windowForLabel", () => {
  it("routes the overlay label to the overlay window", () => {
    expect(windowForLabel("overlay")).toBe("overlay");
  });

  it("routes every other label to the main window", () => {
    expect(windowForLabel("main")).toBe("main");
    expect(windowForLabel("settings")).toBe("main");
    expect(windowForLabel("")).toBe("main");
  });
});
