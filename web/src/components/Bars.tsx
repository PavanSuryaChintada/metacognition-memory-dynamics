import type { ReactNode } from "react";
import { ARMS4, arm, CS, n0, rk45, SETTINGS5, STEP_SIZES, test2Cell } from "../data/checks";

type Bar = { name: ReactNode; share: number; text: string; accent?: boolean };

/** Rows of name, bar and value, styled like the new-memories retention bars. share is 0 to 1. */
function Bars({ rows, label, wide = false }: { rows: Bar[]; label: string; wide?: boolean }) {
  return (
    <ul className={`ret-bars${wide ? " ret-bars-wide" : ""}`} aria-label={label}>
      {rows.map((r, i) => (
        <li key={i} className={r.accent ? "fix" : undefined}>
          <span className="ret-name">{r.name}</span>
          <span className="ret-track">
            <span className="ret-fill" style={{ width: `${Math.min(1, Math.max(0, r.share)) * 100}%` }} />
          </span>
          <span className="ret-value">{r.text}</span>
        </li>
      ))}
    </ul>
  );
}

/** New memories test 3: old activation kept in each of the four arms. */
export function DeltaNBars() {
  return (
    <Bars
      label="Old activation kept from step 1,000 to step 3,000, by arm"
      rows={ARMS4.map((a) => ({
        name: a.key === "δ/N + Mean Init" ? "δ/N, at the mean" : a.key === "Mean Init" ? "At the mean" : a.name,
        share: arm(a.key).retention / 100,
        text: `${arm(a.key).retention.toFixed(1)}%`,
        accent: a.scaled,
      }))}
    />
  );
}

/** Run C test 3: memories above the line at N = 200 (test 2) and at N = 1000 with each setting. */
export function ScaleBars() {
  return (
    <Bars
      wide
      label={`Memories above ${CS.line} at step ${n0(CS.steps)}, at N = 200 and N = 1,000`}
      rows={[
        { name: "200, δ 0.001", share: test2Cell.alive / 200, text: `${test2Cell.alive} of 200` },
        ...SETTINGS5.map((s) => ({
          name: s.key === "paper" ? "1,000, δ 0.1" : s.key === "tuned" ? "1,000, δ 0.001" : "1,000, δ/N",
          share: s.r.alive / CS.big,
          text: `${s.r.alive} of ${n0(CS.big)}`,
        })),
      ]}
    />
  );
}

/** Run C test 4: memories above the line with each Euler step size and with RK45. */
export function StepBars() {
  return (
    <Bars
      label={`Memories above ${CS.line} of 200 at time ${CS.time}, by solver and step size`}
      rows={[
        ...STEP_SIZES.map((s) => ({ name: `Euler h ${s.label}`, share: s.alive / 200, text: `${s.alive}` })),
        { name: "RK45", share: rk45.alive / 200, text: `${rk45.alive}` },
      ]}
    />
  );
}
