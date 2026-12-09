// Everything on the page comes from the recorded Colab run in ../results.
import metrics from "../../../results/metrics.json";
import replayRun from "../../../results/replay_tracking.json";
import normalisedRun from "../../../results/normalised_replay.json";
import normalisedFigure from "../../../results/figures/colab/normalised/normalised.png";
import tenRun from "../../../results/normalised_10_memories.json";
import tenFigure from "../../../results/figures/colab/normalised/normalised_10_memories.png";
import forgettingRun from "../../../results/forgetting_5_plus_5.json";
import forgettingFigure from "../../../results/figures/colab/normalised/beyond_paper/forgetting_5_plus_5.png";
import fixesRun from "../../../results/forgetting_fixes.json";
import fixesFigure from "../../../results/figures/colab/normalised/beyond_paper/forgetting_fixes.png";
import paperScaleRun from "../../../results/paper_scale.json";
import paperScaleFigure from "../../../results/figures/colab/paper/paper_scale.png";
import paperTunedRun from "../../../results/paper_tuned.json";
import tunedSweepFigure from "../../../results/figures/colab/paper/paper_tuned_sweep.png";
import tunedCompareFigure from "../../../results/figures/colab/paper/paper_tuned_comparison.png";
import demoFigure from "../../../results/figures/metacognition/dynamics_demo.png";
import sweepAFigure from "../../../results/figures/metacognition/three_regimes_sweep_a.png";
import sweepBFigure from "../../../results/figures/metacognition/three_regimes_sweep_b.png";
import softmaxFigure from "../../../results/figures/colab/unnormalised/softmax_results.png";
import bayesFourRun from "../../../results/bayesian_4_memories.json";
import bayesFourFigure from "../../../results/figures/colab/baysian/baysian 4 mem.png";
import bayes200Run from "../../../results/bayesian_200.json";
import bayes200Figure from "../../../results/figures/colab/baysian/baysian 200 mem.png";
import bayesRelativeRun from "../../../results/bayesian_200_fixed.json";
import bayesRelativeFigure from "../../../results/figures/colab/baysian/baysian 200 fixed.png";
// The notebook wrote this file with json.dump, which writes NaN for an undefined ρ. That isn't JSON, so the
// file is read as text and NaN read as null; the file itself is kept exactly as the run wrote it.
import checksText from "../../../results/experiments_4_5_6_results.json?raw";
import checksOutputText from "../../../results/experiments_4_5_6_output.txt?raw";
import exp4a from "../../../results/figures/colab/4,5,6/exp4a_forgetting_four_approaches.png";
import exp4b from "../../../results/figures/colab/4,5,6/exp4b_retention_comparison.png";
import exp4c from "../../../results/figures/colab/4,5,6/exp4c_before_after_distribution.png";
import exp4d from "../../../results/figures/colab/4,5,6/exp4d_delta_n_scaling_vs_N.png";
import exp4e from "../../../results/figures/colab/4,5,6/exp4e_old_new_equilibrium.png";
import exp5a from "../../../results/figures/colab/4,5,6/exp5a_n1000_activation_curves.png";
import exp5b from "../../../results/figures/colab/4,5,6/exp5b_n_scaling_survivors_rho.png";
import exp5c from "../../../results/figures/colab/4,5,6/exp5c_n1000_final_distribution.png";
import exp5d from "../../../results/figures/colab/4,5,6/exp5d_cosine_survival_vs_N.png";
import exp6a from "../../../results/figures/colab/4,5,6/exp6a_euler_vs_rk45_curves.png";
import exp6b from "../../../results/figures/colab/4,5,6/exp6b_euler_rk45_final_comparison.png";
import exp6c from "../../../results/figures/colab/4,5,6/exp6c_trajectory_difference_over_time.png";
import exp6d from "../../../results/figures/colab/4,5,6/exp6d_dt_sensitivity.png";
import type {
  ScaleChecks,
  Bayes200,
  BayesFour,
  BayesRelative,
  ForgettingFixes,
  ForgettingTest,
  PaperScale,
  PaperTuned,
  NormalisedComparison,
  Recorded,
  ReplayTracking,
  TenMemories,
} from "./types";

export const recorded = metrics as Recorded;
/** The second Colab run, which logged the softmax replay weights at every step. */
export const replay = replayRun as ReplayTracking;
/** The third Colab run: the same run with raw and with unit-length replay scores. */
export const normalised = normalisedRun as NormalisedComparison;
/** The 10-memory run: the same comparison with six more photos. */
export const ten = tenRun as TenMemories;
/** A test beyond the paper: five memories at step 0, five more added at step 250. */
export const forgetting = forgettingRun as ForgettingTest;
/** The same test run three ways: new memories start at 1, at the mean, or warm up. */
export const fixes = fixesRun as ForgettingFixes;
/** Run C: the paper's N = 200 and T = 3000 with real images. */
export const paperScale = paperScaleRun as PaperScale;
/** Run C, test 2: the same run over five values of gamma and five of delta. */
export const paperTuned = paperTunedRun as PaperTuned;
/** Bayesian confidence, test 1: Bayes' rule on run B's four photos. */
export const bayesFour = bayesFourRun as BayesFour;
/** Bayesian confidence, test 2: the same rule on run C's 200 images. */
export const bayes200 = bayes200Run as Bayes200;
/** Bayesian confidence, test 3: confidence from relative evidence, on the same 200 images. */
export const bayesRelative = bayesRelativeRun as BayesRelative;
/** New memories test 3 and run C tests 3 and 4, from one notebook: δ/N with new memories, N = 1000, Euler against RK45. */
export const checks = JSON.parse(checksText.replace(/\bNaN\b/g, "null")) as ScaleChecks;
/** The same run's printed output, word for word. A few numbers are only printed, not saved to the JSON. */
export const checksOutput = checksOutputText;
/** The 13 figures that notebook saved, by its own names. */
export const checkFigures = { exp4a, exp4b, exp4c, exp4d, exp4e, exp5a, exp5b, exp5c, exp5d, exp6a, exp6b, exp6c, exp6d };
export const figures = {
  demo: demoFigure,
  sweepA: sweepAFigure,
  sweepB: sweepBFigure,
  softmax: softmaxFigure,
  normalised: normalisedFigure,
  ten: tenFigure,
  forgetting: forgettingFigure,
  fixes: fixesFigure,
  paperScale: paperScaleFigure,
  tunedSweep: tunedSweepFigure,
  tunedCompare: tunedCompareFigure,
  bayesFour: bayesFourFigure,
  bayes200: bayes200Figure,
  bayesRelative: bayesRelativeFigure,
};

/**
 * Replay weights with unit-length scores while every activation is still 1: the score of
 * memory i is the sum of its cosine similarities (including 1 with itself), then
 * softmax(beta * s). Worked out from the measured similarity matrix, not a separate run.
 */
export function normalisedStartShares(beta: number) {
  const s = replay.cosine_similarity.map((row) => row.reduce((a, b) => a + b, 0));
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(beta * (v - m)));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
}

/** Display names and thumbnails for every Unsplash photo used in the runs. */
export const PHOTOS: Record<string, { name: string; thumb: string }> = {
  beagle: { name: "Beagle", thumb: "/memories/beagle.jpg" },
  cat: { name: "Cat", thumb: "/memories/cat.jpg" },
  person: { name: "Person", thumb: "/memories/person.jpg" },
  french_bulldog: { name: "French bulldog", thumb: "/memories/french_bulldog.jpg" },
  horse: { name: "Horse", thumb: "/memories/horse.jpg" },
  kitten: { name: "Kitten", thumb: "/memories/kitten.jpg" },
  landscape: { name: "Landscape", thumb: "/memories/landscape.jpg" },
  armchair: { name: "Armchair", thumb: "/memories/armchair.jpg" },
  car: { name: "Car", thumb: "/memories/car.jpg" },
  puppy: { name: "Puppy", thumb: "/memories/puppy.jpg" },
  tabby_cat: { name: "Tabby cat", thumb: "/memories/tabby_cat.jpg" },
};

export const nameOf = (label: string) => PHOTOS[label]?.name ?? label;

export const memories = recorded.memories.map((m) => ({
  ...m,
  ...PHOTOS[m.label],
  final: recorded.single_run.final_activations[m.label],
}));

export const REPO = "https://github.com/PavanSuryaChintada/metacognition-memory-dynamics";
export const AUTHOR = "Pavan Surya Chintada";
export const AUTHOR_GITHUB = "https://github.com/PavanSuryaChintada";

/**
 * The forgetting test's ten memories. "horse_random" is the random vector the notebook used when the
 * horse photo's link was dead, so it has no thumbnail.
 */
export const forgettingMemories = forgetting.memories.map((m) => ({
  ...m,
  name: m.no_photo ? "Random vector" : PHOTOS[m.label].name,
  thumb: m.no_photo ? undefined : PHOTOS[m.label].thumb,
}));

/** The fix test's ten memories, every one a photo. */
export const fixMemories = fixes.memories.map((m) => ({ ...m, ...PHOTOS[m.label] }));

/** The ten memories of the 10-memory run, with names, thumbnails and printed decay rates. */
export const tenMemories = ten.memories.map((m) => ({
  label: m.label,
  label_in_run: m.label_in_run,
  ...PHOTOS[m.label],
  decay_rate: m.decay_rate_printed,
}));

/** GitHub links to the executed Colab notebooks. Some paths have spaces, so they are encoded. */
const nb = (path: string) => `${REPO}/blob/main/notebooks/${encodeURI(path)}`;
export const NOTEBOOKS = {
  original: nb("metacognition.ipynb"),
  unnormalised4: nb("colab/unnormalised/metacognition_4_memories.ipynb"),
  normalised4: nb("colab/normalised/normalised_metacognition.ipynb"),
  normalised10: nb("colab/normalised/metacognition_10_mem.ipynb"),
  forgetting: nb("colab/normalised/beyond_paper/5_5_forgetting_test.ipynb"),
  forgettingFixes: nb("colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb"),
  paperScale: nb("colab/paper/paper_scale_real_jepa.ipynb"),
  paperTuned: nb("colab/paper/paper_scale_tuned.ipynb"),
  bayesFour: nb("colab/baysian approach/baysian_4_mem.ipynb"),
  bayes200: nb("colab/baysian approach/baysian_200_mem.ipynb"),
  bayesRelative: nb("colab/baysian approach/baysian 200 fixed.ipynb"),
  scaleChecks: nb("colab/4,5,6/4,5,6.ipynb"),
  ijepaSample: nb("colab/_facebook_ijepa_vith14_1k.ipynb"),
  vjepaSample: nb("colab/facebook_vjepa2_vitl_fpc64_256.ipynb"),
};
