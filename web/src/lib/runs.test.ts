import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { featureDim, Metrics } from "./runs";

const metrics = (run: string): Metrics => JSON.parse(fs.readFileSync(path.resolve(__dirname, `../../../data/runs/${run}/metrics.json`), "utf8"));

describe("featureDim", () => {
  it("reads each run's own feature width from its logged spectrum (K differs between runs)", () => {
    expect(featureDim(metrics("lejepa-K16"), "z")).toBe(16);
    expect(featureDim(metrics("lejepa-base"), "z")).toBe(32);
    expect(featureDim(metrics("lejepa-K64"), "z")).toBe(64);
    expect(featureDim(metrics("lejepa-K16"), "backbone")).toBe(64);
    expect(featureDim(metrics("ijepa-base"), "target")).toBe(64);
  });

  it("is null when the metrics have not loaded or lack the key", () => {
    expect(featureDim(null, "z")).toBeNull();
    expect(featureDim(metrics("ijepa-base"), "z")).toBeNull();
  });
});
