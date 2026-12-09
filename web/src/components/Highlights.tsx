import type { ReactNode } from "react";
import { bayesFour, bayesRelative, fixes, forgetting, normalised, paperScale, paperTuned, ten } from "../data/results";
import { winnerShare } from "../data/derived";
import { capacity, CS, euler, fewestEuler, keptFixed, keptScaled, n0, pct, rk45 } from "../data/checks";
import { neg } from "../pages/RunBayes";
import { d } from "./ui";

/* All numbers come from the recorded runs; "worked out" marks the one that comes from the equation instead. */
const ps = paperScale.setup;
const lowDelta = Math.min(...paperTuned.setup.deltas);
const best = paperTuned.best_printed;
const fewestAtLow = paperTuned.grid.filter((c) => c.delta === lowDelta).reduce((a, b) => (b.alive < a.alive ? b : a));
const ret = fixes.retention_pct_printed;
const newCount = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][forgetting.survivors.new_total];

type Point = { title: string; text: ReactNode; href: string; open: string };

const GROUPS: { name: string; points: Point[] }[] = [
  {
    name: "Three failures",
    points: [
      {
        title: "Raw replay picks one memory.",
        text: (
          <>
            On I-JEPA's 1,280-number embeddings the replay scores are large dot products, and β = 3 gives {(winnerShare * 100).toFixed(1)}%
            of replay to one memory. {normalised.survivors_above_0_001.unnormalised} of 4 stay;{" "}
            {ten.survivors_above_0_001.unnormalised} of {ten.memories.length} with ten photos.
          </>
        ),
        href: "#/unnormalised",
        open: "Run A",
      },
      {
        title: "The paper's δ empties memory at its own scale.",
        text: (
          <>
            With N = {ps.n} and δ = {ps.delta}, {paperScale.survivors} of {ps.n} stay above {ps.alive_threshold}. Inhibition takes δN ={" "}
            {Math.round(ps.delta * ps.n)} times the total away per unit of time.
          </>
        ),
        href: "#/paper",
        open: "Run C",
      },
      {
        title: `${n0(CS.big)} memories: none left.`,
        text: (
          <>
            None of {n0(CS.big)} stays above {CS.line}, with every δ tried. Worked out from the equation: replay's push is shared by all
            memories, so about {Math.round(capacity(CS.delta))} fit at δ = {CS.delta}.
          </>
        ),
        href: "#/paper/1000",
        open: "Run C test 3",
      },
    ],
  },
  {
    name: "Two fixes",
    points: [
      {
        title: "Unit-length replay.",
        text: (
          <>
            Scaling each embedding to length 1 inside replay keeps {normalised.survivors_above_0_001.normalised} of 4, and{" "}
            {ten.survivors_above_0_001.normalised} of {ten.memories.length} with ten photos.
          </>
        ),
        href: "#/normalised",
        open: "Run B",
      },
      {
        title: `δ = ${lowDelta}.`,
        text: (
          <>
            Of five δ values, swept with five γ values, only {lowDelta} keeps any: {best.alive} of {ps.n}. δ is the lever; with less γ,
            fewer stay ({fewestAtLow.alive} at γ = {fewestAtLow.gamma}).
          </>
        ),
        href: "#/paper/tuned",
        open: "The sweep",
      },
    ],
  },
  {
    name: "Beyond the paper",
    points: [
      {
        title: "New memories mid-run.",
        text: (
          <>
            After {newCount} new memories arrived at activation 1, the old memories' total fell{" "}
            {Math.abs(forgetting.old_total_printed.change_pct).toFixed(1)}%, and every old photo stayed above{" "}
            {forgetting.setup.alive_threshold}. No run left the new ones out, so how much of the fall they cause isn't measured.
          </>
        ),
        href: "#/beyond",
        open: "Test 1",
      },
      {
        title: "Letting them in gently.",
        text: (
          <>
            New memories starting at the mean keep {ret.mean}% of the old activation instead of {ret.raw}%. Scaling δ as δ/N keeps{" "}
            {pct(keptScaled)} instead of {pct(keptFixed)}, with {CS.inject.old} + {CS.inject.new} images. Both shrink the loss; neither
            removes it.
          </>
        ),
        href: "#/beyond/fix",
        open: "Tests 2 and 3",
      },
      {
        title: "Bayesian confidence.",
        text: (
          <>
            Bayes' rule, with a memory's replay share as the likelihood, sends every confidence to the {bayesFour.bayes.floor} floor.
            Counting evidence against the average spreads it from 0 to 1, unrelated to decay rate (ρ ={" "}
            {neg(bayesRelative.confidence_decay_rho.toFixed(3))}). What sets it looks like each memory's similarity to the others; that
            isn't measured yet.
          </>
        ),
        href: "#/bayes",
        open: "The tests",
      },
    ],
  },
  {
    name: "Still open",
    points: [
      {
        title: "Scaling.",
        text: <>None of the δ settings tried fixes the third failure: δ/N keeps inhibition per memory steady, not the replay each memory gets.</>,
        href: "#/paper/1000",
        open: "Run C test 3",
      },
      {
        title: "The count sits on the line.",
        text: (
          <>
            {euler.alive} of {ps.n} holds with Euler at h = {CS.h}; at h = {fewestEuler.label} it is {fewestEuler.alive}, and with RK45{" "}
            {rk45.alive}. The order by decay rate holds every time.
          </>
        ),
        href: "#/paper/steps",
        open: "Run C test 4",
      },
      {
        title: "Scope.",
        text: <>One image model, CIFAR-100 images and a few photos, one seed per run.</>,
        href: "#reproduce",
        open: "Notebooks",
      },
    ],
  },
];

/** Two of the four limitations Ghosh, Jaiswal and Gupta list in their section 6.6, quoted, and how far these runs go on each. */
export function PaperLimits() {
  return (
    <div className="paper-limits rise" style={d(3)}>
      <p className="label">Two of the paper's four limitations (§6.6)</p>
      <div className="paper-limits-grid">
        <div>
          <div className="limit-status">Third · Addressed for one image model</div>
          <p>
            “…the experiments presented in this work focus on synthetic memory patterns.” Here the memories are I-JEPA ViT-H/14
            embeddings of real photos and CIFAR-100 images, in place of Gaussian vectors. The language-model and multimodal embeddings
            §6.6 suggests aren't tried.
          </p>
        </div>
        <div>
          <div className="limit-status">Fourth · Partly addressed</div>
          <p>
            “…the graph diffusion operator used here assumes a static similarity structure.” In the three new-memory tests the graph is
            rebuilt as memories arrive, so it grows mid-run. Edges between memories already stored don't change, so it doesn't co-evolve
            with the dynamics.
          </p>
        </div>
      </div>
    </div>
  );
}

/** The findings in brief, above the run cards, each linking to the run it comes from. */
export function Highlights() {
  return (
    <div className="highlights rise" style={d(4)}>
      <p className="label">What this found</p>
      <p className="highlights-lead">
        On real embeddings the model fails in three places. Two changes fix the first two, for up to {ps.n} memories. At{" "}
        {n0(CS.big)} none stay with any δ tried, so scaling is still open.
      </p>
      <div className="highlights-grid">
        {GROUPS.map((g) => (
          <div key={g.name}>
            <div className="label">{g.name}</div>
            <ul className="points">
              {g.points.map((p) => (
                <li key={p.title}>
                  <b>{p.title}</b> {p.text}{" "}
                  <a className="hl-open" href={p.href}>
                    {p.open} <span aria-hidden="true">→</span>
                  </a>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
