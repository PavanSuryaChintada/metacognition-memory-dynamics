// Numbers for new memories test 3 and run C tests 3 and 4, all from one notebook,
// notebooks/colab/4,5,6/4,5,6.ipynb: the JSON it wrote and its printed output. Worked-out values are marked as such.
import { checks, checksOutput, paperTuned } from "./results";

/** A line of the printed output. A missing one throws, so a changed file can't put a wrong number on the page. */
const printed = (re: RegExp) => {
  const m = checksOutput.match(re);
  if (!m) throw new Error(`results/experiments_4_5_6_output.txt has no line matching ${re}`);
  return m;
};
/** Highest final activation at N = 1000 for each setting, printed to six decimals. */
export const printedMax1000 = {
  paper: Number(printed(/Paper \(γ=0\.2,δ=0\.1\)\s+0\/1000\s+nan\s+([\d.]+)/)[1]),
  tuned: Number(printed(/Tuned \(γ=0\.05,δ=0\.001\)\s+\d+\/1000\s+-?[\d.]+\s+([\d.]+)/)[1]),
  scaled: Number(printed(/δ\/N scaled\s+\d+\/1000\s+-?[\d.]+\s+([\d.]+)/)[1]),
};
/** Each encoding pass: images, numbers per image, seconds. */
export const ENCODED = [...checksOutput.matchAll(/Done: torch\.Size\(\[(\d+), (\d+)\]\) in ([\d.]+)s/g)].map((m) => ({
  n: Number(m[1]),
  dim: Number(m[2]),
  seconds: Number(m[3]),
}));
if (ENCODED.length !== 3) throw new Error("results/experiments_4_5_6_output.txt: expected three encoding passes");
export const onGpu = /Device: cuda/.test(checksOutput);

/** The notebook's settings. The JSON doesn't record them, so they are copied from its code. */
export const CS = {
  eta: 0.8,
  p: 0.3,
  beta: 3,
  h: 0.01,
  seed: 42,
  line: 0.001,
  steps: 3000,
  time: 30, // 3,000 steps of h = 0.01
  meanDecay: 1, // decay rates evenly spaced from 0.5 to 1.5
  gamma: 0.05,
  delta: 0.001,
  paper: { gamma: 0.2, delta: 0.1 },
  inject: { old: 100, new: 100, at: 1000 },
  big: 1000,
  ref: 200, // δ/N on N = 1000 scales from N = 200: δ = 0.001 × 200 / 1000
};
export const etaP = CS.eta * CS.p;

/* ------------------------------------------------ new memories, test 3: δ/N with 100 + 100 memories */

const e4 = checks.experiment_4;
export type ArmKey = keyof typeof e4.configs;
export const ARMS4: { key: ArmKey; name: string; start: string; delta: string; scaled: boolean }[] = [
  { key: "Original", name: "Start at 1", start: "1", delta: `${CS.delta}`, scaled: false },
  { key: "Mean Init", name: "Start at the mean", start: "The old memories' mean at step 1,000", delta: `${CS.delta}`, scaled: false },
  { key: "δ/N Scaling", name: "δ/N", start: "1", delta: `${CS.delta} × 100/200 = ${CS.delta / 2}`, scaled: true },
  {
    key: "δ/N + Mean Init",
    name: "δ/N, start at the mean",
    start: "The old memories' mean at step 1,000",
    delta: `${CS.delta} × 100/200 = ${CS.delta / 2}`,
    scaled: true,
  },
];
export const arm = (k: ArmKey) => e4.configs[k];
export const keptFixed = e4.configs["Original"].retention;
export const keptScaled = e4.configs["δ/N Scaling"].retention;

/** Worked out from the equation for the total: δ/N raises the total by (1 + δN) / (1 + δN/2) once N doubles. */
export const predictedGain = (n: number) => (1 + CS.delta * n) / (1 + (CS.delta * n) / 2);
export const SCALING = (Object.keys(e4.scaling) as (keyof typeof e4.scaling)[]).map((k) => {
  const n = Number(k);
  const r = e4.scaling[k];
  const measured = r.scaled.retention / r.fixed.retention;
  return { n, old: r.fixed.old_alive, fixed: r.fixed.retention, scaled: r.scaled.retention, measured, predicted: predictedGain(n) };
});
export const worstGainGap = Math.max(...SCALING.map((s) => Math.abs(s.measured / s.predicted - 1)));

/* ------------------------------------------------ run C, test 3: N = 1000 */

const e5 = checks.experiment_5;
export const SETTINGS5 = [
  { key: "paper", name: "The paper's", gamma: CS.paper.gamma, delta: CS.paper.delta, r: e5.paper },
  { key: "tuned", name: "Test 2's best", gamma: CS.gamma, delta: CS.delta, r: e5.tuned },
  { key: "scaled", name: "δ/N", gamma: CS.gamma, delta: (CS.delta * CS.ref) / CS.big, r: e5.scaled },
] as const;
export const cosineByN = e5.cosine_vs_N;

/** Worked out: the long-run average per memory, ηp / (N (mean α + δN)). */
export const levelEach = (n: number, deltaN: number) => etaP / (n * (CS.meanDecay + deltaN));
/** Worked out: the most memories whose average can reach the line, solving N (1 + δN) = ηp / line for N. */
export const capacity = (delta: number) =>
  delta === 0 ? etaP / CS.line : (-1 + Math.sqrt(1 + (4 * delta * etaP) / CS.line)) / (2 * delta);
/** Worked out: the ηp that would hold N memories at the line on average. */
export const etaPNeeded = (n: number, deltaN: number) => CS.line * n * (CS.meanDecay + deltaN);

/* ------------------------------------------------ run C, test 4: Euler against RK45 */

const e6 = checks.experiment_6;
export const euler = e6.euler;
export const rk45 = e6.rk45;
export const solverGap = { rmse: e6.rmse, max: e6.max_diff };
export const STEP_SIZES = (Object.keys(e6.dt_sensitivity) as (keyof typeof e6.dt_sensitivity)[]).map((k) => ({
  h: Number(k),
  label: k,
  steps: Math.round(CS.time / Number(k)),
  ...e6.dt_sensitivity[k],
  max: Number(printed(new RegExp(`dt=${k.replace(".", "\\.")}: Alive=\\d+/200, ρ=-?[\\d.]+, max=([\\d.]+)`))[1]),
}));
const rhos6 = [...STEP_SIZES.map((s) => s.rho), euler.rho, rk45.rho].map((r) => Math.abs(r ?? NaN));
export const rhoRange6 = [Math.min(...rhos6), Math.max(...rhos6)] as const;
export const fewestEuler = STEP_SIZES.reduce((a, b) => (b.alive < a.alive ? b : a));

/** Run C test 2's cell for the same γ and δ, which test 4's Euler run repeats. */
export const test2Cell = paperTuned.grid.find((c) => c.gamma === CS.gamma && c.delta === CS.delta)!;

/** ρ as the other runs show it: its size, since lower decay with higher activation is the expected sign. */
export const rho = (r: number | null, digits = 4) => (r === null ? "not defined" : Math.abs(r).toFixed(digits));
export const pct = (v: number, digits = 1) => `${v.toFixed(digits)}%`;
export const n0 = (v: number) => v.toLocaleString("en");
