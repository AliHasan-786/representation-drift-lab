import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import benchmark from "../../../public/data/benchmark-local.json";
import detail from "../../../public/data/reproduction-local.json";
import warning from "../../../public/data/early-warning-methodology.json";
import methods from "../../../public/data/method-comparison-local.json";
import interpolation from "../../../public/data/interpolation-local.json";
import domains from "../../../public/data/domain-comparison-local.json";
import gallery from "../../../public/data/dataset-gallery.json";
import expanded from "../../../public/data/benchmark-expanded-local.json";
import App from "./App";

const response = (payload: unknown) =>
  Promise.resolve({ ok: true, json: () => Promise.resolve(payload) } as Response);

describe("portfolio visitor flow", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("benchmark-local")) return response(benchmark);
      if (url.includes("early-warning")) return response(warning);
      if (url.includes("method-comparison")) return response(methods);
      if (url.includes("interpolation-local")) return response(interpolation);
      if (url.includes("domain-comparison")) return response(domains);
      if (url.includes("dataset-gallery")) return response(gallery);
      if (url.includes("benchmark-expanded-local")) return response(expanded);
      if (url.includes("reproduction-local")) return response(detail);
      return Promise.resolve({ ok: false } as Response);
    }));
  });

  it("loads evidence, synchronizes checkpoint controls, and opens details on demand", async () => {
    render(<App />);
    expect(await screen.findByRole("heading", { name: /Can teaching an AI/i })).toBeInTheDocument();
    const checkpoint = screen.getByLabelText(/Training checkpoint/i);
    fireEvent.change(checkpoint, { target: { value: "3" } });
    expect(screen.getByText("step 20", { selector: "strong" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Load microscope/i }));
    expect(await screen.findByRole("heading", { name: "Class microscope" })).toBeInTheDocument();
    expect(screen.getByText(/Error anatomy/i)).toBeInTheDocument();
  });

  it("teaches one progressive story and links the complete report", async () => {
    render(<App />);
    expect(await screen.findByText(/Assume nothing/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /CLIP connects pictures with words/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /model cannot practice on its final exam/i })).toBeInTheDocument();
    expect(screen.getByText(/Locked final check/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /What are Food-101, CIFAR/i })).toBeInTheDocument();
    const twist = screen.getByRole("heading", { name: /The first result was real/i });
    const methods = screen.getByRole("heading", { name: /There is no single/i });
    expect(twist).toBeInTheDocument();
    expect(twist.compareDocumentPosition(methods) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByText(/Change could accompany forgetting, little performance loss, or improvement/i)).toBeInTheDocument();
    expect(screen.getAllByText(/separate memory-reference set/i)).toHaveLength(2);
    expect(screen.queryByRole("button", { name: /Technical depth/i })).not.toBeInTheDocument();
    const reportLinks = screen.getAllByRole("link", { name: /report/i });
    expect(reportLinks.some((link) => link.getAttribute("href") === "/report/representation-drift-lab-report.pdf")).toBe(true);
    expect(reportLinks.some((link) => link.getAttribute("href") === "/report/original-course-report.pdf")).toBe(true);
    expect(screen.getByRole("link", { name: "All projects" })).toHaveAttribute("href", "https://ali-hasan-ai.vercel.app/#labs");
  });

  it("uses percentage points for checkpoint changes and percent for accuracy levels", async () => {
    const { container } = render(<App />);
    const slider = await screen.findByRole("slider", { name: /Training checkpoint/i });
    const start = benchmark.checkpoints.find(({ step }) => step === 0)!;
    const end = benchmark.checkpoints.find(({ step }) => step === 20)!;
    // Use the raw endpoint accuracies, not the stored deltas or UI formatter.
    const gain = ((end.adaptation.top1_accuracy.mean - start.adaptation.top1_accuracy.mean) * 100).toFixed(1);
    const loss = ((end.retained.top1_accuracy.mean - start.retained.top1_accuracy.mean) * 100).toFixed(1);
    expect([gain, loss]).toEqual(["6.9", "-3.3"]);
    const hero = within(screen.getByLabelText("Primary local result"));
    expect(hero.getByText(`+${gain} pp`)).toBeInTheDocument();
    expect(hero.getByText(`${loss} pp`)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Try the checkpoint slider" })).toHaveAttribute("href", "#checkpoint");
    const readout = within(container.querySelector(".insight-callout")! as HTMLElement);
    expect(readout.getAllByText("0.0 pp")).toHaveLength(2);
    fireEvent.change(slider, { target: { value: String(benchmark.checkpoints.indexOf(end)) } });
    expect(readout.getByText(`+${gain} pp`)).toBeInTheDocument();
    expect(readout.getByText(`${loss} pp`)).toBeInTheDocument();
    const accuracy = within(container.querySelector(".metric-grid")! as HTMLElement);
    expect(accuracy.getByText(`${(end.adaptation.top1_accuracy.mean * 100).toFixed(1)}%`, { selector: "strong" })).toBeInTheDocument();
  });

  it("keeps the checkpoint explorer available when the microscope fails and can retry", async () => {
    render(<App />);
    const button = await screen.findByRole("button", { name: "Load microscope" });
    vi.mocked(fetch).mockResolvedValueOnce({ ok: false } as Response);
    fireEvent.click(button);
    expect(await screen.findByText(/microscope could not load/i)).toBeInTheDocument();
    expect(screen.getByRole("slider", { name: /Training checkpoint/i })).toBeInTheDocument();
    fireEvent.click(button);
    expect(await screen.findByRole("heading", { name: "Class microscope" })).toBeInTheDocument();
    expect(screen.queryByText(/microscope could not load/i)).not.toBeInTheDocument();
  });

  it("keeps preliminary evidence behind a human release review gate", async () => {
    render(<App />);
    expect(await screen.findByRole("heading", { name: /score is evidence\. it is not permission to ship/i })).toBeInTheDocument();
    expect(screen.getByText("Needs human review")).toBeInTheDocument();
    const retentionFloor = screen.getByLabelText(/Minimum retained accuracy/i);
    fireEvent.change(retentionFloor, { target: { value: "0.72" } });
    expect(screen.getByText("At least one numeric gate failed")).toBeInTheDocument();
    expect(screen.getByText(/thresholds are illustrative, not a validated safety standard/i)).toBeInTheDocument();
    expect(screen.getByText("Open the deterministic review brief")).toBeInTheDocument();
  });

  it("labels interactive evidence with its tier and keeps internal method identifiers out of view", async () => {
    render(<App />);
    expect((await screen.findAllByRole("link", { name: /Local tier · 20 updates · 3 seeds/i })).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByRole("link", { name: /Method-comparison tier · 200 updates · 3 seeds/i })).toBeInTheDocument();
    expect(screen.getByText(/ZSCL-inspired distillation · not a reproduction/i)).toBeInTheDocument();
    expect(screen.queryByText("inspired-baseline-not-exact-zscl")).not.toBeInTheDocument();
    expect(screen.getAllByText(/95% t-interval \(unclipped\)/i).length).toBeGreaterThan(0);
  });

  it("distinguishes benchmark checks from fairness claims about people", async () => {
    render(<App />);
    expect(await screen.findByRole("heading", { name: /This project tests models, not people/i })).toBeInTheDocument();
    expect(screen.getByText(/not proof of fairness in a human setting/i)).toBeInTheDocument();
    expect(screen.getByText(/Reporting a fairness score anyway would create false precision/i)).toBeInTheDocument();
    expect(screen.getByText(/Read the full fairness and feedback-loop scope audit/i)).toBeInTheDocument();
  });

  it("keeps synthetic early-warning diagnostics subordinate to measured failure cases", async () => {
    render(<App />);
    expect(await screen.findByRole("heading", { name: /The prediction idea failed its first test/i })).toBeInTheDocument();
    expect(screen.getByText(/Geometry moved; accuracy did not/i)).toBeInTheDocument();
    expect(screen.getByText(/Inspect the synthetic evaluator\. It is not a real forecasting result/i)).toBeInTheDocument();
    expect(screen.getByText(/synthetic methodology validation/i)).toBeInTheDocument();
  });

  it("loads the preregistered expanded confirmation check only on request", async () => {
    render(<App />);
    expect(await screen.findByRole("button", { name: "Load expanded confirmation" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Load expanded confirmation" }));
    expect(await screen.findByRole("heading", { name: /larger local probe reproduced the trade-off/i })).toBeInTheDocument();
    expect(screen.getByText(/-11\.4 pp–\+46\.8 pp/)).toBeInTheDocument();
    expect(screen.getByText(/one backbone, one domain pair, and three seeds/i)).toBeInTheDocument();
  });

  it("shows real dataset examples and answers beginner questions offline", async () => {
    render(<App />);
    expect((await screen.findAllByAltText(/real Food-101 example/i)).length).toBeGreaterThanOrEqual(4);
    const question = screen.getByLabelText("Your question");
    fireEvent.change(question, { target: { value: "What is LoRA?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask the project" }));
    expect((await screen.findAllByText(/about 0.34% of the model/i)).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/works offline/i)).toBeInTheDocument();
  });

  it("keeps apparent sensitive input in the browser instead of sending it to the guide", async () => {
    render(<App />);
    await screen.findByRole("heading", { name: /Can teaching an AI/i });
    const callsBefore = vi.mocked(fetch).mock.calls.length;
    const question = screen.getByLabelText("Your question");
    fireEvent.change(question, { target: { value: "My email is ali@example.com. Explain LoRA." } });
    fireEvent.click(screen.getByRole("button", { name: "Ask the project" }));
    expect(screen.getByText(/Potential an email address detected/i)).toBeInTheDocument();
    expect(screen.getByText(/kept on this device/i)).toBeInTheDocument();
    expect(vi.mocked(fetch).mock.calls).toHaveLength(callsBefore);
  });

  it("explains the recovered source scaffold without presenting it as new results", async () => {
    render(<App />);
    expect(await screen.findByRole("heading", { name: /newly recovered source folder/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /What did not run/i }));
    expect(screen.getByRole("heading", { name: /could not complete as written/i })).toBeInTheDocument();
    expect(screen.getByText(/7 explicit placeholders/i)).toBeInTheDocument();
  });

  it("supports keyboard navigation across teaching tabs", async () => {
    render(<App />);
    await screen.findByRole("heading", { name: /Can teaching an AI/i });
    const accuracyTab = screen.getByRole("tab", { name: "Accuracy lines" });
    fireEvent.keyDown(accuracyTab, { key: "ArrowRight" });
    expect(screen.getByRole("tab", { name: "Layer map" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("heading", { name: /Where inside the 12-block/i })).toBeInTheDocument();
  });

  it("shows a recoverable artifact failure state", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new Error("offline"))));
    render(<App />);
    expect(await screen.findByRole("heading", { name: /could not load/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
    await waitFor(() => expect(fetch).toHaveBeenCalled());
  });
});
