import type { ReactNode } from "react";
import { checkFigures, NOTEBOOKS, paperTuned } from "../data/results";
import { file } from "../data/derived";
import {
  capacity,
  cosineByN,
  CS,
  ENCODED,
  etaP,
  etaPNeeded,
  euler,
  fewestEuler,
  levelEach,
  n0,
  onGpu,
  printedMax1000,
  rho,
  rhoRange6,
  rk45,
  SETTINGS5,
  solverGap,
  STEP_SIZES,
  test2Cell,
} from "../data/checks";
import { Card, Section } from "../components/Layout";
import { ScaleBars, StepBars } from "../components/Bars";
import { Tex } from "../components/Tex";
import { N } from "../components/ui";

const best = paperTuned.best_printed;
const cosines = Object.entries(cosineByN).map(([n, c]) => ({ n: Number(n), c }));
const cosRange = [Math.min(...cosines.map((x) => x.c)), Math.max(...cosines.map((x) => x.c))] as const;
const NOTEBOOK_PATH = "notebooks/colab/4,5,6/4,5,6.ipynb";

/** What the three tests from 4,5,6.ipynb run on, and how: the data, the encoder, and that nothing is trained. */
export function DataApproach({ n, sameAsRunC = false }: { n: number; sameAsRunC?: boolean }) {
  const times = [...ENCODED]
    .sort((a, b) => a.n - b.n)
    .map((e) => `${n0(e.n)} images in ${e.seconds} s`)
    .join(", ");
  return (
    <Card label="Data and approach" meta="From the notebook's code and printed output">
      <ul className="points">
        <li>
          <b>Data.</b> The first {n0(n)} images of the CIFAR-100 test set{sameAsRunC ? ", the same ones as run C" : ""}: 32 × 32 photos from
          100 classes, each enlarged to 224 × 224. The class labels aren't used.
        </li>
        <li>
          <b>Embeddings.</b> Each image goes once through I-JEPA ViT-H/14 (<code>facebook/ijepa_vith14_1k</code>). Its 256 patch outputs
          are averaged into one vector of {ENCODED[0].dim.toLocaleString("en")} numbers, then scaled to length 1 for replay and for the
          similarity graph.
        </li>
        <li>
          <b>No training.</b> I-JEPA is used as released and frozen: the code calls <code>model.eval()</code> and encodes under{" "}
          <code>torch.no_grad()</code>. The memory model has no learned weights either. It is the paper's equation stepped forward in time,
          with γ, δ, η, β and p set by hand or taken from run C's sweep.
        </li>
        <li>
          <b>Compute.</b> Encoding ran on {onGpu ? "a Colab GPU" : "Colab"}: {times}.
        </li>
      </ul>
    </Card>
  );
}

/** One of the notebook's own PNGs, unchanged. */
export function CheckFigure({ n, label, src, alt, note }: { n: number; label: string; src: string; alt: string; note: ReactNode }) {
  return (
    <Card label={`Figure ${n} · ${label}`} meta="Colab output" note={note}>
      <div className="plate">
        <img src={src} alt={alt} />
      </div>
    </Card>
  );
}

/** Where the numbers for the three tests from 4,5,6.ipynb come from. */
export function ChecksCode({ num, back, next }: { num: number; back: { href: string; text: string }; next?: { href: string; text: string } }) {
  return (
    <Section id="run-code" label="The code" num={num} headline="Where these numbers come from.">
      <div className="grid">
        <div className="indent stack">
          <ul className="points" data-reveal>
            <li>
              <b>The notebook.</b> <a href={NOTEBOOKS.scaleChecks}>{NOTEBOOK_PATH}</a> runs run C's tests 3 and 4 and new-memories test
              3 in one go. The notebook file was saved without its output.
            </li>
            <li>
              <b>Recorded copies.</b> Printed output, copied word for word from the Colab run, in{" "}
              <a href={file("results/experiments_4_5_6_output.txt")}>results/experiments_4_5_6_output.txt</a>; numbers in the JSON file
              the run wrote, <a href={file("results/experiments_4_5_6_results.json")}>results/experiments_4_5_6_results.json</a>, kept as
              written; its 13 figures in <a href={file("results/figures/colab/4,5,6")}>results/figures/colab/4,5,6/</a>. Neither file
              records the settings, so the settings on this page are read from the notebook's code.
            </li>
          </ul>
          <div className="btn-row">
            <a className="btn btn-primary" href={NOTEBOOKS.scaleChecks}>
              Open the Colab notebook on GitHub
            </a>
            <a className="btn btn-text" href={back.href}>
              <span aria-hidden="true">←</span> {back.text}
            </a>
            {next && (
              <a className="btn btn-text" href={next.href}>
                {next.text} <span aria-hidden="true">→</span>
              </a>
            )}
          </div>
        </div>
      </div>
    </Section>
  );
}

/* ------------------------------------------------------------------ test 3: N = 1000 */

/** Worked out from the equation for the total, for each δ, at N = 1000. */
const CAPACITY_ROWS = [
  { name: "The paper's", delta: String(CS.paper.delta), deltaN: CS.paper.delta * CS.big, most: capacity(CS.paper.delta) },
  { name: "Test 2's best", delta: String(CS.delta), deltaN: CS.delta * CS.big, most: capacity(CS.delta) },
  { name: "δ/N", delta: String((CS.delta * CS.ref) / CS.big), deltaN: CS.delta * CS.ref, most: etaP / CS.line / (1 + CS.delta * CS.ref) },
  { name: "No inhibition", delta: "0", deltaN: 0, most: capacity(0) },
];
const sci = (v: number) => v.toPrecision(2);

export function Test3View() {
  return (
    <>
      <BigSetupSection num={1} />
      <BigResultSection num={2} />
      <BudgetSection num={3} />
      <BigFiguresSection num={4} />
      <BigFindingsSection num={5} />
      <ChecksCode num={6} back={{ href: "#/paper/tuned", text: "Test 2" }} next={{ href: "#/paper/steps", text: "Next: test 4, Euler against RK45" }} />
    </>
  );
}

function BigSetupSection({ num }: { num: number }) {
  return (
    <Section
      id="setup"
      label="The setup"
      num={num}
      headline="Five times the memories, three settings."
      lead={`The first ${n0(CS.big)} CIFAR-100 test images, encoded with I-JEPA the same way as run C's ${CS.ref}, which are the first ${CS.ref} of them. Decay rates are evenly spaced from 0.5 to 1.5, and every run is ${n0(CS.steps)} steps of h = ${CS.h} with seed ${CS.seed}, as in tests 1 and 2.`}
    >
      <div className="grid">
        <div className="indent stack">
          <DataApproach n={CS.big} />
          <Card label="Three settings" meta={`N = ${n0(CS.big)}`} note={`δ/N scales test 2's δ from N = ${CS.ref} to N = ${n0(CS.big)}: δ = ${CS.delta} × ${CS.ref} / ${n0(CS.big)}. That keeps δN, what inhibition takes per unit of the total, at ${CS.delta * CS.ref}, its value in test 2.`}>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Setting</th>
                    <th className="num">
                      <N>γ</N>
                    </th>
                    <th className="num">
                      <N>δ</N>
                    </th>
                    <th className="num">
                      <N>δ</N>N
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {SETTINGS5.map((s) => (
                    <tr key={s.key}>
                      <td>{s.name}</td>
                      <td className="num">{s.gamma}</td>
                      <td className="num">{s.delta}</td>
                      <td className="num">{+(s.delta * CS.big).toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          <Card label="How alike the images are" meta="Mean cosine similarity" note="Each mean is over every pair of different images, worked out by the notebook for the first 200, 500 and 1,000 test images.">
            <div className="stats">
              {cosines.map((x) => (
                <div key={x.n}>
                  <div className="stat-value">{x.c.toFixed(4)}</div>
                  <div className="stat-sub">N = {n0(x.n)}</div>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </Section>
  );
}

function BigResultSection({ num }: { num: number }) {
  return (
    <Section
      id="result"
      label="The result"
      num={num}
      headline={`0 of ${n0(CS.big)} above ${CS.line}, with every setting.`}
      lead={`At N = ${CS.ref}, test 2's γ = ${CS.gamma} and δ = ${CS.delta} kept ${test2Cell.alive} of ${CS.ref}. At N = ${n0(CS.big)} the same values keep none, and scaling δ down doesn't change that.`}
    >
      <div className="grid">
        <div className="indent stack">
          <div className="stats">
            {SETTINGS5.map((s, i) => (
              <Card key={s.key} label={s.name} meta={`γ = ${s.gamma}, δ = ${s.delta}`} delay={i}>
                <div className={`stat-value${i === 0 ? "" : " ember"}`}>
                  {s.r.alive}
                  <span className="unit">of {n0(CS.big)}</span>
                </div>
                <div className="stat-sub">
                  Highest {printedMax1000[s.key].toFixed(6)}.{" "}
                  {s.r.rho === null ? (
                    <>
                      ρ not defined: the run prints nan, which Spearman's ρ gives when every final activation is equal. The notebook's figure
                      shows all {n0(CS.big)} at 0.
                    </>
                  ) : (
                    <>Order by decay rate, ρ = {rho(s.r.rho)}.</>
                  )}
                </div>
              </Card>
            ))}
          </div>
          <ScaleBars />
          <p className="muted" data-reveal>
            The first row is test 2's recorded count at N = {CS.ref}. The notebook also reran the N = {CS.ref} settings for its figure 2
            below; those counts are in the figure, not the saved file.
          </p>
        </div>
      </div>
    </Section>
  );
}

function BudgetSection({ num }: { num: number }) {
  return (
    <Section
      id="why"
      label="Why"
      num={num}
      headline="Replay's budget is shared by every memory."
      lead={`Test 1's equation for the total doesn't depend on the embeddings. Replay adds ηp = ${CS.eta} × ${CS.p} = ${etaP.toFixed(2)} to the total per unit of time, whatever N is, so each memory's share falls as 1/N.`}
    >
      <div className="grid">
        <div className="indent stack">
          <Card label="Average per memory" meta="Worked out from the equation, not a run">
            <Tex block>{String.raw`\bar a \;\approx\; \frac{\eta p}{N\,(\bar\alpha + \delta N)}`}</Tex>
            <p className="card-note" style={{ marginTop: 4 }}>
              With mean decay rate <Tex>{"\\bar\\alpha = 1"}</Tex>. It holds while no memory is held at 0 by the clamp. Measured levels sit a
              little above it: at N = {CS.ref} and δ = {CS.delta}, test 2's mean is {best.mean_alive.toFixed(6)} against{" "}
              {levelEach(CS.ref, CS.delta * CS.ref).toFixed(6)}.
            </p>
          </Card>
          <Card
            label="Each δ at N = 1,000"
            meta="Worked out, not a run"
            note={`"Most memories" solves N (1 + δN) = ηp / ${CS.line} = ${Math.round(etaP / CS.line)} for N. δ/N keeps δN at ${CS.delta * CS.ref} at any N. Measured at N = 1,000, the highest memory ends at ${printedMax1000.tuned.toFixed(6)} with δ = ${CS.delta} and ${printedMax1000.scaled.toFixed(6)} with δ/N, a little above these averages, as the slowest-decaying memories end highest.`}
          >
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Setting</th>
                    <th className="num">
                      <N>δ</N>
                    </th>
                    <th className="num">
                      <N>δ</N>N at 1,000
                    </th>
                    <th className="num">Average per memory at 1,000</th>
                    <th className="num">Most memories that can average {CS.line}</th>
                    <th className="num">
                      <N>η</N>p to hold 1,000 at {CS.line}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {CAPACITY_ROWS.map((r) => (
                    <tr key={r.name}>
                      <td>{r.name}</td>
                      <td className="num">{r.delta}</td>
                      <td className="num">{+r.deltaN.toFixed(4)}</td>
                      <td className="num">{sci(levelEach(CS.big, r.deltaN))}</td>
                      <td className="num big">{Math.round(r.most)}</td>
                      <td className="num">{+etaPNeeded(CS.big, r.deltaN).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          <ul className="points" data-reveal>
            <li>
              <b>δ/N keeps inhibition per memory the same, not replay.</b> It holds δN at {CS.delta * CS.ref} as N grows, but the{" "}
              {etaP.toFixed(2)} of replay is still split {n0(CS.big)} ways: about {levelEach(CS.big, CS.delta * CS.ref).toFixed(4)} each,
              a fifth of the line.
            </li>
            <li>
              <b>Even with no inhibition, 1,000 don't fit.</b> With <N>δ</N> = 0 each memory would average {levelEach(CS.big, 0).toFixed(5)}. Holding 1,000
              at {CS.line} needs <N>η</N>p of at least {etaPNeeded(CS.big, 0).toFixed(1)}; with <N>η</N> = {CS.eta}, even replay at every step
              gives {CS.eta}.
            </li>
            <li>
              <b>The images aren't the reason.</b> Their mean cosine similarity stays between {cosRange[0].toFixed(4)} and{" "}
              {cosRange[1].toFixed(4)} for 200, 500 and 1,000 images, and the total doesn't depend on it.
            </li>
          </ul>
        </div>
      </div>
    </Section>
  );
}

function BigFiguresSection({ num }: { num: number }) {
  const f = checkFigures;
  return (
    <Section id="figure" label="Figures" num={num} headline="1,000 memories, step by step.">
      <div className="grid">
        <div className="indent stack">
          <CheckFigure
            n={1}
            label="Activation curves"
            src={f.exp5a}
            alt="Three panels of 20 activation curves each. The paper's values: every curve drops to 0 at once. Test 2's values and δ/N: the curves fall from 1 and settle near 0. Each panel reads Alive: 0/1000."
            note={`The notebook's own figure. 20 of the ${n0(CS.big)} memories (every 50th) for each setting. No memory is above ${CS.line} at step ${n0(CS.steps)} with any of them.`}
          />
          <CheckFigure
            n={2}
            label="Survivors and ρ at N = 200 and 1,000"
            src={f.exp5b}
            alt="Bars for memories above 0.001 at N = 200 and N = 1,000 for three settings, with |ρ| as markers. At N = 200 the tuned and δ/N bars reach 200; at N = 1,000 every bar is 0."
            note={`The notebook's own figure. Bars: memories above ${CS.line}; markers: |ρ|. At N = ${CS.ref}, δ/N scaled from N = ${CS.ref} is test 2's setting itself. At N = ${n0(CS.big)} no setting keeps a memory; |ρ| is ${rho(SETTINGS5[1].r.rho)} for test 2's values and δ/N.`}
          />
          <CheckFigure
            n={3}
            label="Final activations at N = 1,000"
            src={f.exp5c}
            alt="Final activations of all 1,000 memories, sorted, for each setting, with the 0.001 line far above all of them."
            note={`The notebook's own figure. Sorted final activations, all below the ${CS.line} line. Highest, as printed: ${printedMax1000.paper.toFixed(6)} with the paper's values, ${printedMax1000.tuned.toFixed(6)} with test 2's and ${printedMax1000.scaled.toFixed(6)} with δ/N.`}
          />
          <CheckFigure
            n={4}
            label="Similarity and survival against N"
            src={f.exp5d}
            alt="Mean cosine similarity (left axis) rising slightly from 0.681 to 0.686 between N = 200 and N = 500, then flat to 1,000, and survival with test 2's values (right axis) falling from 100% at N = 200 to 0% at 500 and 1,000."
            note={`The notebook's own figure, with test 2's γ and δ. Similarity changes by at most ${(cosRange[1] - cosRange[0]).toFixed(4)}; the left axis spans only about 0.681 to 0.686. Survival falls from 100% at N = 200 to 0%. The N = 500 run's count is in this figure only; the saved file doesn't record it.`}
          />
        </div>
      </div>
    </Section>
  );
}

function BigFindingsSection({ num }: { num: number }) {
  return (
    <Section id="findings" label="Findings" num={num} headline="What it shows, and what it doesn't.">
      <div className="grid">
        <div className="indent two-col">
          <div data-reveal>
            <div className="label">Shows</div>
            <ul className="points">
              <li>
                With {n0(CS.big)} images, none of the three settings keeps any memory above {CS.line} at step {n0(CS.steps)}: the paper's γ
                and δ, test 2's γ = {CS.gamma} and δ = {CS.delta}, or δ/N.
              </li>
              <li>
                With δ = {CS.delta} and with δ/N the memories still end in decay-rate order, ρ = {rho(SETTINGS5[1].r.rho)}.
              </li>
              <li>The images are about as alike at 1,000 as at 200, so what changes is N.</li>
            </ul>
          </div>
          <div data-reveal>
            <div className="label">Doesn't show</div>
            <ul className="points">
              <li>
                Whether more replay keeps 1,000 memories: not run. By the equation, with δ/N it would take <N>η</N>p of about{" "}
                {etaPNeeded(CS.big, CS.delta * CS.ref).toFixed(1)}, five times the {etaP.toFixed(2)} used.
              </li>
              <li>Where between 200 and 1,000 memories the count drops: only N = 500 is in between, in the figure.</li>
              <li>Other images or seeds: the first 1,000 CIFAR-100 test images, one seed.</li>
            </ul>
          </div>
        </div>
      </div>
    </Section>
  );
}

/* ------------------------------------------------------------------ test 4: Euler against RK45 */

export function Test4View() {
  return (
    <>
      <SolverSetupSection num={1} />
      <SolverResultSection num={2} />
      <StepSizeSection num={3} />
      <OnTheLineSection num={4} />
      <SolverFiguresSection num={5} />
      <SolverFindingsSection num={6} />
      <ChecksCode num={7} back={{ href: "#/paper/1000", text: "Test 3" }} />
    </>
  );
}

function SolverSetupSection({ num }: { num: number }) {
  return (
    <Section
      id="setup"
      label="The test"
      num={num}
      headline="Test 2's best run, solved two ways."
      lead={`Run C's ${CS.ref} images with γ = ${CS.gamma} and δ = ${CS.delta}, over the same ${CS.time} units of time. Every other run on this site steps with Euler's method at h = ${CS.h}. Here the same equation is also solved with RK45, an adaptive solver, and with Euler at four more step sizes.`}
    >
      <div className="grid">
        <div className="indent stack">
          <DataApproach n={CS.ref} sameAsRunC />
          <Card
            label="The solvers"
            meta={`t from 0 to ${CS.time}`}
            note={
              <>
                Replay is not drawn the same way in every run. Euler draws one number per step from PyTorch's generator, so each step size
                gets its own sequence. RK45 draws one per 0.01 of time from NumPy's, seeded with {CS.seed} plus the slot number, and holds
                that replay over the slot. The notebook's comment says this was meant to match Euler's steps; the draws come from different
                generators, so they don't. On average both add the same replay.
              </>
            }
          >
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Solver</th>
                    <th>Step</th>
                    <th className="num">Steps</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Euler, as in every other run</td>
                    <td>h = {CS.h}</td>
                    <td className="num">{n0(CS.steps)}</td>
                  </tr>
                  <tr>
                    <td>Euler</td>
                    <td>h = {STEP_SIZES.filter((s) => s.h !== CS.h).map((s) => s.label).join(", ")}</td>
                    <td className="num">{STEP_SIZES.filter((s) => s.h !== CS.h).map((s) => n0(s.steps)).join(", ")}</td>
                  </tr>
                  <tr>
                    <td>RK45 (SciPy solve_ivp)</td>
                    <td>Adaptive, at most 0.1; tolerance 10⁻⁶ relative, 10⁻⁹ absolute</td>
                    <td className="num">{n0(rk45.nfev)} evaluations</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </div>
    </Section>
  );
}

function SolverResultSection({ num }: { num: number }) {
  return (
    <Section
      id="result"
      label="The result"
      num={num}
      headline={`Euler keeps ${euler.alive} of ${CS.ref}; RK45 keeps ${rk45.alive}.`}
      lead={`Euler at h = ${CS.h} repeats test 2's cell: ${test2Cell.alive} of ${CS.ref}, ρ ${test2Cell.rho}, highest ${test2Cell.max} there; ${euler.alive}, ρ ${rho(euler.rho)}, highest ${euler.max.toFixed(7)} here. RK45 ends every memory below the line.`}
    >
      <div className="grid">
        <div className="indent stack">
          <div className="stats">
            <Card label={`Euler, h = ${CS.h}`} meta={`ρ = ${rho(euler.rho)}`}>
              <div className="stat-value">
                {euler.alive}
                <span className="unit">of {CS.ref}</span>
              </div>
              <div className="stat-sub">Highest {euler.max.toFixed(7)}.</div>
            </Card>
            <Card label="RK45" meta={`ρ = ${rho(rk45.rho)}`} delay={1}>
              <div className="stat-value ember">
                {rk45.alive}
                <span className="unit">of {CS.ref}</span>
              </div>
              <div className="stat-sub">Highest {rk45.max.toFixed(7)}.</div>
            </Card>
            <Card label="Gap between them" meta="Final activations" delay={2}>
              <div className="stat-value">{solverGap.rmse.toFixed(6)}</div>
              <div className="stat-sub">
                Root mean square; the largest is {solverGap.max.toFixed(6)}, so the gap is about the same for every memory.
              </div>
            </Card>
          </div>
        </div>
      </div>
    </Section>
  );
}

function StepSizeSection({ num }: { num: number }) {
  return (
    <Section
      id="step-size"
      label="Step size"
      num={num}
      headline={`Smaller Euler steps keep fewer: ${fewestEuler.alive} of ${CS.ref} at h = ${fewestEuler.label}.`}
      lead={`Every step size runs to t = ${CS.time}. The four largest keep all ${CS.ref}; the smallest keeps ${fewestEuler.alive}. Each smaller step ends lower, from a highest memory of ${STEP_SIZES[0].max.toFixed(6)} at h = ${STEP_SIZES[0].label} to ${fewestEuler.max.toFixed(6)} at h = ${fewestEuler.label}, and RK45 lower still at ${rk45.max.toFixed(6)}. The order by decay rate barely moves.`}
    >
      <div className="grid">
        <div className="indent stack">
          <div className="grid-2">
            <Card label={`Above ${CS.line}`} meta={`Of ${CS.ref}, at t = ${CS.time}`}>
              <StepBars />
            </Card>
            <Card label="Each run" meta="As recorded" delay={1} note="Highest is the run's printed value; the JSON file doesn't save it for the step sizes.">
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Solver</th>
                      <th className="num">Steps</th>
                      <th className="num">Above {CS.line}</th>
                      <th className="num">Highest</th>
                      <th className="num">
                        <N>ρ</N>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {STEP_SIZES.map((s) => (
                      <tr key={s.label}>
                        <td>Euler h = {s.label}</td>
                        <td className="num">{n0(s.steps)}</td>
                        <td className="num big">{s.alive}</td>
                        <td className="num">{s.max.toFixed(6)}</td>
                        <td className="num">{rho(s.rho)}</td>
                      </tr>
                    ))}
                    <tr>
                      <td>RK45</td>
                      <td className="num">adaptive</td>
                      <td className="num big">{rk45.alive}</td>
                      <td className="num">{rk45.max.toFixed(6)}</td>
                      <td className="num">{rho(rk45.rho)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
        </div>
      </div>
    </Section>
  );
}

function OnTheLineSection({ num }: { num: number }) {
  return (
    <Section
      id="why"
      label="Why"
      num={num}
      headline="The average sits on the line, so the count can't hold."
      lead={`Test 2 worked out that at δ = ${CS.delta} the average memory sits right on the ${CS.line} line: ${etaP.toFixed(2)} / (1 + ${CS.delta} × ${CS.ref}) / ${CS.ref} = ${levelEach(CS.ref, CS.delta * CS.ref).toFixed(4)}. A shift of about 0.0003, the size of the gap between the two solvers, moves all ${CS.ref} memories across it together.`}
    >
      <div className="grid">
        <div className="indent stack">
          <ul className="points" data-reveal>
            <li>
              <b>The count is fragile.</b> Whether {CS.ref}, {fewestEuler.alive} or {rk45.alive} memories count as alive at δ = {CS.delta}{" "}
              depends on the solver and its step size, not on anything about the memories.
            </li>
            <li>
              <b>The order is not.</b> Every run, both solvers and all five step sizes, ranks the memories by decay rate, ρ from{" "}
              {rhoRange6[0].toFixed(3)} to {rhoRange6[1].toFixed(3)}.
            </li>
            <li>
              <b>Which count is right isn't settled.</b> The more exact the solving, the lower the memories end, which points to fewer
              survivors. But each run also drew replay differently, so this test doesn't separate the solver's error from replay timing.
              One shared replay sequence for every run would.
            </li>
          </ul>
        </div>
      </div>
    </Section>
  );
}

function SolverFiguresSection({ num }: { num: number }) {
  const f = checkFigures;
  return (
    <Section id="figure" label="Figures" num={num} headline="Two solvers, step by step.">
      <div className="grid">
        <div className="indent stack">
          <CheckFigure
            n={1}
            label="Euler and RK45"
            src={f.exp6a}
            alt="Two panels of 20 activation curves each, Euler on the left reading Alive: 200/200 and RK45 on the right reading Alive: 0/200. Both fall from 1 and settle near 0."
            note={`The notebook's own figure. Every 10th of the ${CS.ref} memories. Euler, h = ${CS.h}: ${euler.alive} of ${CS.ref} above ${CS.line}. RK45: ${rk45.alive}.`}
          />
          <CheckFigure
            n={2}
            label="Final activations, both solvers"
            src={f.exp6b}
            alt="Final activation of each memory ordered by decay rate: the Euler line runs above the RK45 line the whole way, with their absolute difference on a second axis."
            note={`The notebook's own figure. Final activations ordered by decay rate, Euler and RK45, and their difference on the right axis. Every Euler value is above ${CS.line} (highest ${euler.max.toFixed(7)}); RK45's highest is ${rk45.max.toFixed(7)}. Both keep the decay-rate order.`}
          />
          <CheckFigure
            n={3}
            label="The gap over time"
            src={f.exp6c}
            alt="Five sample memories under Euler (solid) and RK45 (dashed), and the mean absolute difference over all 200 on a second axis, largest early on."
            note="The notebook's own figure. Five sample memories under each solver and the mean gap over all 200 (right axis). The gap is largest early, at about 0.0023 while activations are still large, then stays between about 0 and 0.0005 after step 500. Values read from the figure."
          />
          <CheckFigure
            n={4}
            label="Euler step size"
            src={f.exp6d}
            alt="Survivors against step size on a log axis: 200 from h = 0.1 to 0.005, then 79 at h = 0.001. |ρ| stays near 0.98 to 1.0 on the right axis; the maximum-activation line lies near 0 on the same axis."
            note={`The notebook's own figure. Survivors (left axis) and |ρ| (right axis) for each step size. The highest-activation line is drawn on the same right axis as |ρ|, which runs 0 to 1, so it lies near 0.`}
          />
        </div>
      </div>
    </Section>
  );
}

function SolverFindingsSection({ num }: { num: number }) {
  return (
    <Section id="findings" label="Findings" num={num} headline="What it shows, and what it doesn't.">
      <div className="grid">
        <div className="indent two-col">
          <div data-reveal>
            <div className="label">Shows</div>
            <ul className="points">
              <li>
                At γ = {CS.gamma} and δ = {CS.delta}, how many of {CS.ref} memories stay above {CS.line} depends on the solver: {euler.alive}{" "}
                with Euler from h = 0.1 to 0.005, {fewestEuler.alive} at h = {fewestEuler.label}, {rk45.alive} with RK45.
              </li>
              <li>
                The two solvers' final activations differ by about {solverGap.max.toFixed(4)}, nearly the same for every memory, on a level of
                about {CS.line}.
              </li>
              <li>
                The order by decay rate holds in every run, ρ {rhoRange6[0].toFixed(3)} to {rhoRange6[1].toFixed(3)}.
              </li>
            </ul>
          </div>
          <div data-reveal>
            <div className="label">Doesn't show</div>
            <ul className="points">
              <li>Which count is right: replay was drawn differently for each solver and step size.</li>
              <li>Other γ and δ: only test 2's best was checked, the one setting whose average sits on the line.</li>
              <li>Anything statistical: one seed.</li>
            </ul>
          </div>
        </div>
      </div>
    </Section>
  );
}
