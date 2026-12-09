import { checkFigures, fixes } from "../data/results";
import { ARMS4, arm, CS, etaP, keptFixed, keptScaled, levelEach, n0, pct, SCALING, worstGainGap } from "../data/checks";
import { Card, Section } from "../components/Layout";
import { DeltaNBars } from "../components/Bars";
import { Tex } from "../components/Tex";
import { N } from "../components/ui";
import { CheckFigure, ChecksCode, DataApproach } from "./PaperChecks";

const inj = CS.inject;
const total = inj.old + inj.new;
const timeAfter = ((CS.steps - inj.at) * CS.h).toFixed(0);
const fixedArm = arm("Original");
const scaledArm = arm("δ/N Scaling");
const meanArm = arm("Mean Init");
const aboveLine = (v: number) => `${Math.round((v / CS.line - 1) * 100)}%`;
const overFormula = (v: number, deltaN: number) => `${Math.round((v / levelEach(total, deltaN) - 1) * 100)}%`;

/** New memories, test 3: δ/N with 100 old and 100 new CIFAR-100 images. */
export function DeltaNView() {
  return (
    <>
      <InjectTestSection num={1} />
      <InjectResultSection num={2} />
      <WhyDeltaNSection num={3} />
      <AcrossNSection num={4} />
      <MeanStartSection num={5} />
      <InjectFiguresSection num={6} />
      <InjectFindingsSection num={7} />
      <ChecksCode num={8} back={{ href: "#/beyond/fix", text: "Test 2" }} />
    </>
  );
}

function InjectTestSection({ num }: { num: number }) {
  return (
    <Section
      id="arms"
      label="The test"
      num={num}
      headline={`${inj.old} memories, then ${inj.new} more at step ${n0(inj.at)}.`}
      lead={`Tests 1 and 2 at run C's scale. The first ${inj.old} of run C's ${total} images are stored at step 0, the other ${inj.new} are added at step ${n0(inj.at)}, and the run goes on to step ${n0(CS.steps)}, with run C test 2's γ = ${CS.gamma} and δ = ${CS.delta}. Four arms cross two choices: where the new memories start, and whether δ is scaled down when they arrive.`}
    >
      <div className="grid">
        <div className="indent stack">
          <DataApproach n={total} sameAsRunC />
          <Card
            label="The four arms"
            meta="4,5,6.ipynb"
            note={
              <>
                δ/N in this notebook multiplies δ by N<sub>old</sub> / N, the number of memories before the injection over the number after,
                so δ stays {CS.delta} until step {n0(inj.at)} and halves after it. The seed is reset before each arm, so steps 0 to{" "}
                {n0(inj.at - 1)} are the same run in all four, and replay fires at the same steps throughout.
              </>
            }
          >
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Arm</th>
                    <th>New memories start at</th>
                    <th>
                      <N>δ</N> after step {n0(inj.at)}
                    </th>
                    <th>Printed as</th>
                  </tr>
                </thead>
                <tbody>
                  {ARMS4.map((a) => (
                    <tr key={a.key}>
                      <td>
                        <b>{a.name}</b>
                      </td>
                      <td>{a.start}</td>
                      <td className="num">{a.delta}</td>
                      <td className="muted">
                        <code>{a.key}</code>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          <p className="muted" data-reveal>
            Decay rates are evenly spaced from 0.5 to 1.5 within each group of {inj.old}. <N>η</N> = {CS.eta}, <N>β</N> = {CS.beta}, p ={" "}
            {CS.p}, h = {CS.h}, seed {CS.seed}. Old activation kept is the old memories' summed activation at step {n0(CS.steps)} as a share of
            their sum at step {n0(inj.at)}, as the notebook computes it.
          </p>
        </div>
      </div>
    </Section>
  );
}

function InjectResultSection({ num }: { num: number }) {
  return (
    <Section
      id="result"
      label="The result"
      num={num}
      headline={`δ/N keeps ${pct(keptScaled)} of the old activation; fixed δ keeps ${pct(keptFixed)}.`}
      lead={`All ${inj.old} old and all ${inj.new} new memories are above ${CS.line} at step ${n0(CS.steps)} in every arm. Where the new memories start makes no visible difference.`}
    >
      <div className="grid">
        <div className="indent stack">
          <div className="stats">
            <Card label="Fixed δ" meta="Old activation kept">
              <div className="stat-value">{pct(keptFixed)}</div>
              <div className="stat-sub">Starting at 1 or at the mean.</div>
            </Card>
            <Card label="δ/N" meta="Old activation kept" delay={1}>
              <div className="stat-value ember">{pct(keptScaled)}</div>
              <div className="stat-sub">Starting at 1 or at the mean.</div>
            </Card>
            <Card label="Memories left" meta={`Above ${CS.line}`} delay={2}>
              <div className="stat-value">
                {total}
                <span className="unit">of {total}</span>
              </div>
              <div className="stat-sub">In every arm.</div>
            </Card>
          </div>
          <Card label={`At step ${n0(CS.steps)}`} meta="Each arm, as saved">
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Arm</th>
                    <th className="num">Old activation kept</th>
                    <th className="num">Old left</th>
                    <th className="num">New left</th>
                    <th className="num">Old mean</th>
                    <th className="num">New mean</th>
                  </tr>
                </thead>
                <tbody>
                  {ARMS4.map((a) => {
                    const r = arm(a.key);
                    return (
                      <tr key={a.key}>
                        <td>{a.name}</td>
                        <td className={`num big${a.scaled ? " ember-text" : ""}`}>{pct(r.retention)}</td>
                        <td className="num">
                          {r.old_alive} of {inj.old}
                        </td>
                        <td className="num">
                          {r.new_alive} of {inj.new}
                        </td>
                        <td className="num">{r.old_eq.toFixed(6)}</td>
                        <td className="num">{r.new_eq.toFixed(6)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
          <DeltaNBars />
        </div>
      </div>
    </Section>
  );
}

function WhyDeltaNSection({ num }: { num: number }) {
  return (
    <Section
      id="why"
      label="Why"
      num={num}
      headline="Halving δ keeps inhibition where it was before the new memories."
      lead={`Run C's equation for the total: inhibition takes δN times the total away per unit of time. Doubling N from ${inj.old} to ${total} doubles δN from ${CS.delta * inj.old} to ${CS.delta * total} with fixed δ. δ/N halves δ, so δN stays ${CS.delta * inj.old}.`}
    >
      <div className="grid">
        <div className="indent stack">
          <Card label="The gain from δ/N" meta="Worked out from the equation, not a run">
            <Tex block>{String.raw`\frac{\text{kept with } \delta/N}{\text{kept with fixed } \delta} \;\approx\; \frac{1 + \delta N}{1 + \delta N/2}`}</Tex>
            <p className="card-note" style={{ marginTop: 4 }}>
              The total settles near <N>η</N>p / (mean <N>α</N> + <N>δ</N>N), with mean <N>α</N> = 1. Both arms keep the same old sum at step{" "}
              {n0(inj.at)}, so the ratio of what they keep is the ratio of their totals. At N = {total}: (1 + {CS.delta * total}) / (1 +{" "}
              {(CS.delta * total) / 2}) = {SCALING[3].predicted.toFixed(4)}. Measured: {pct(keptScaled)} / {pct(keptFixed)} ={" "}
              {SCALING[3].measured.toFixed(4)}.
            </p>
          </Card>
          <p className="muted" data-reveal>
            The levels themselves sit above the formula, as in run C test 2: an old mean of {fixedArm.old_eq.toFixed(6)} against{" "}
            {levelEach(total, CS.delta * total).toFixed(6)} with fixed δ ({overFormula(fixedArm.old_eq, CS.delta * total)} above), and{" "}
            {scaledArm.old_eq.toFixed(6)} against {levelEach(total, (CS.delta * total) / 2).toFixed(6)} with δ/N (
            {overFormula(scaledArm.old_eq, (CS.delta * total) / 2)} above), with <N>η</N>p = {etaP.toFixed(2)}. The gain is the ratio of
            the two, and that matches.
          </p>
        </div>
      </div>
    </Section>
  );
}

function AcrossNSection({ num }: { num: number }) {
  return (
    <Section
      id="across-n"
      label="Across N"
      num={num}
      headline="The gain grows with N, as the equation says."
      lead={`The notebook ran the same test at four sizes, half old and half new, with new memories starting at the mean. Fixed δ keeps less as N grows; δ/N keeps more. The measured gain matches (1 + δN) / (1 + δN/2) to within ${(worstGainGap * 100).toFixed(2)}% at every size.`}
    >
      <div className="grid">
        <div className="indent stack">
          <Card label="Old activation kept, by N" meta="Measured, against the worked-out gain" note="Every old memory is above 0.001 at step 3,000 at every size. The N = 200 rows are the two start-at-the-mean arms above.">
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th className="num">N</th>
                    <th className="num">Old + new</th>
                    <th className="num">Fixed δ</th>
                    <th className="num">δ/N</th>
                    <th className="num">Measured gain</th>
                    <th className="num">Worked-out gain</th>
                  </tr>
                </thead>
                <tbody>
                  {SCALING.map((s) => (
                    <tr key={s.n}>
                      <td className="num">{s.n}</td>
                      <td className="num">
                        {s.old} + {s.n - s.old}
                      </td>
                      <td className="num">{s.fixed.toFixed(2)}%</td>
                      <td className="num ember-text">{s.scaled.toFixed(2)}%</td>
                      <td className="num big">{s.measured.toFixed(4)}</td>
                      <td className="num">{s.predicted.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </div>
    </Section>
  );
}

function MeanStartSection({ num }: { num: number }) {
  return (
    <Section
      id="mean-start"
      label="Starting at the mean"
      num={num}
      headline={`Starting at the mean changes nothing by step ${n0(CS.steps)}.`}
      lead={`Starting at 1 keeps ${fixedArm.retention.toFixed(6)}%; starting at the mean, ${meanArm.retention.toFixed(6)}%. Old and new memories end at the same mean, ${fixedArm.old_eq.toFixed(6)}, in both.`}
    >
      <div className="grid">
        <div className="indent stack">
          <ul className="points" data-reveal>
            <li>
              <b>The measurement comes {n0(CS.steps - inj.at)} steps later.</b> That is {timeAfter} units of time after the new memories
              arrive.
            </li>
            <li>
              <b>The start leaves no trace.</b> The old memories' mean at step {n0(CS.steps)} is the same in both arms to every digit the
              file saves, {fixedArm.old_eq}, and what they keep differs by {(fixedArm.retention - meanArm.retention).toFixed(6)} percentage
              points.
            </li>
            <li>
              <b>Test 2 measured sooner.</b> It ends {fixes.setup.steps - fixes.setup.inject_at} steps,{" "}
              {((fixes.setup.steps - fixes.setup.inject_at) * fixes.setup.h).toFixed(1)} units of time, after its new memories arrive, and there
              the start shows: {fixes.retention_pct_printed.raw}% at 1 against {fixes.retention_pct_printed.mean}% at the mean. The two tests'
              percentages aren't comparable: different images, N, δ and measuring time.
            </li>
          </ul>
        </div>
      </div>
    </Section>
  );
}

function InjectFiguresSection({ num }: { num: number }) {
  const f = checkFigures;
  return (
    <Section id="figure" label="Figures" num={num} headline="The four arms, step by step.">
      <div className="grid">
        <div className="indent stack">
          <CheckFigure
            n={1}
            label="The four arms"
            src={f.exp4a}
            alt="Four panels of activation curves, old memories in blue and new in red, with a dotted line at the injection. Each panel's title gives its retention: 56%, 56%, 61% and 61%."
            note={`The notebook's own figure. Old memories blue, new red; the dotted line is the injection at step ${n0(inj.at)} (its title says t=1000, meaning the step). When new memories start at 1, diffusion briefly pulls the old ones up before both groups fall.`}
          />
          <CheckFigure
            n={2}
            label="Old activation kept"
            src={f.exp4b}
            alt="Four bars of old activation kept: about 56% for the two fixed-δ arms and 61% for the two δ/N arms, each labelled with 100 of 100 old memories alive."
            note={`The notebook's own figure. ${pct(keptFixed)} with fixed δ and ${pct(keptScaled)} with δ/N, starting at 1 or at the mean. All ${inj.old} old memories stay above ${CS.line} in every arm.`}
          />
          <CheckFigure
            n={3}
            label="Old memories before and after"
            src={f.exp4c}
            alt="For each arm, the 100 old memories sorted from highest to lowest at step 1,000 and at step 3,000. The step-3,000 curves are higher with δ/N."
            note={`The notebook's own figure. Old memories at step ${n0(inj.at)} and at step ${n0(CS.steps)}, sorted from highest to lowest. The step-${n0(inj.at)} values are the same in all four arms; at step ${n0(CS.steps)} they are higher with δ/N.`}
          />
          <CheckFigure
            n={4}
            label="Kept against N"
            src={f.exp4d}
            alt="Old activation kept against total N from 50 to 200: the fixed-δ line falls from about 58% to 56%, the δ/N line rises from about 59.5% to 61%. Old memories alive on a second axis, all of them at every N."
            note={`The notebook's own figure. Half old, half new, new memories starting at the mean. Fixed δ: ${SCALING[0].fixed.toFixed(2)}% at N = ${SCALING[0].n} falling to ${SCALING[3].fixed.toFixed(2)}% at N = ${SCALING[3].n}. δ/N: ${SCALING[0].scaled.toFixed(2)}% rising to ${SCALING[3].scaled.toFixed(2)}%. Every old memory stays above ${CS.line} (right axis).`}
          />
          <CheckFigure
            n={5}
            label="Old and new levels against N"
            src={f.exp4e}
            alt="Mean activation of old and new memories at step 3,000 against total N, for fixed δ and δ/N. Old and new overlap, and the level falls as N grows."
            note={`The notebook's own figure. Mean old and new activation at step ${n0(CS.steps)} against N. Old and new end at the same level in every run, and the level falls as N grows. The notebook calls these levels equilibria; they are the means at the last step.`}
          />
        </div>
      </div>
    </Section>
  );
}

function InjectFindingsSection({ num }: { num: number }) {
  return (
    <Section id="findings" label="Findings" num={num} headline="What it shows, and what it doesn't.">
      <div className="grid">
        <div className="indent two-col">
          <div data-reveal>
            <div className="label">Shows</div>
            <ul className="points">
              <li>
                With {inj.old} old and {inj.new} new CIFAR-100 images, scaling δ down when new memories arrive keeps {pct(keptScaled)} of the
                old activation, against {pct(keptFixed)} with fixed δ.
              </li>
              <li>
                The gain grows with N as the equation for the total says, to within {(worstGainGap * 100).toFixed(2)}% at N = 50, 100, 150
                and 200.
              </li>
              <li>No memory, old or new, drops below {CS.line} in any arm; old and new end at the same mean.</li>
              <li>Where new memories start doesn't matter {n0(CS.steps - inj.at)} steps later.</li>
            </ul>
          </div>
          <div data-reveal>
            <div className="label">Doesn't show</div>
            <ul className="points">
              <li>How much of the old memories' loss the new ones cause: no arm leaves them out.</li>
              <li>
                That δ/N keeps memories at larger N: at N = 1,000 it keeps none (<a href="#/paper/1000">run C test 3</a>).
              </li>
              <li>
                That the counts are safe. The means sit {aboveLine(fixedArm.old_eq)} and {aboveLine(scaledArm.old_eq)} above the line, and{" "}
                <a href="#/paper/steps">run C test 4</a> finds counts this close to it change with the solver's step.
              </li>
              <li>Anything statistical: one seed.</li>
            </ul>
          </div>
        </div>
      </div>
    </Section>
  );
}
