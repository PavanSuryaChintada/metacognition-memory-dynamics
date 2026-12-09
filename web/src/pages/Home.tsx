import { fixes, fixMemories, NOTEBOOKS, paperScale, recorded, REPO, ten } from "../data/results";
import { CS, n0 } from "../data/checks";
import { file } from "../data/derived";
import { Card, Chapter, Section } from "../components/Layout";
import { HeroArt } from "../components/HeroArt";
import { RunCards } from "../components/RunCards";
import { Highlights, PaperLimits } from "../components/Highlights";
import { FORCES, ForcesScrolly } from "../components/Forces";
import { MemoryStack } from "../components/MemoryStack";
import { Flow } from "../components/Flow";
import { Pipeline } from "../components/Pipeline";
import { JourneyChapter } from "../components/Journey";
import { Tex } from "../components/Tex";
import { d } from "../components/ui";

/** The overview: what stays the same in every run, and the runs told as one journey. Results live on the run pages. */
export function Home() {
  return (
    <>
      <Hero />
      <DataSection />
      <ModelChapter />
      <MemoriesSection />
      <JourneyChapter num={4} />
      <HowItRunsSection />
      <PaperSection />
      <ReproduceSection />
    </>
  );
}

function Hero() {
  return (
    <section className="hero" id="top">
      <HeroArt />
      <div className="wrap hero-inner">
        <p className="label rise" style={d(0)}>
          A replication on real embeddings
        </p>
        <h1 className="display hero-title rise" style={d(1)}>
          13 Experiments That Break (and&nbsp;Fix) a Memory Dynamics Model
        </h1>
        <p className="hero-sub rise" style={d(2)}>
          Extending Ghosh, Jaiswal &amp; Gupta's replay-diffusion-decay framework with real I-JEPA ViT-H/14 embeddings. Three failure
          modes identified, two fixes proposed, one Bayesian confidence extension.
        </p>
        <PaperLimits />
        <div className="actions rise" style={d(3)}>
          <a className="btn btn-primary" href="#runs">
            Compare the runs
          </a>
          <a className="btn btn-text" href={REPO}>
            View the code <span aria-hidden="true">→</span>
          </a>
        </div>
        <Highlights />
        <div className="log-head" id="runs">
          <h2 className="highlights-lead">Experiment Log</h2>
          <p className="log-sub">Every experiment, from the first softmax collapse to the N = 1,000 capacity wall.</p>
        </div>
        <RunCards />
      </div>
    </section>
  );
}

/** Every image set behind the results, which runs use it, and how the runs work: frozen encoder, no training. */
function DataSection() {
  const photoSteps = recorded.steps;
  const cifarSteps = paperScale.setup.steps.toLocaleString("en");
  return (
    <Section
      id="data"
      label="Data and approach"
      num={1}
      headline="What the results are computed from."
      lead="Every result on this site comes from one of these image sets, each image encoded once by a frozen I-JEPA. Nothing is trained."
    >
      <div className="grid">
        <div className="indent stack">
          <Card
            label="Image sets"
            meta="Read from each notebook's code"
            note={`CIFAR-100 images are 32 × 32 colour photos from 100 classes, enlarged to 224 × 224 before encoding. The sets are nested: the first ${CS.ref} are also the start of the first ${n0(CS.big)}. Class names only label memories in printed tables; the model never sees them.`}
          >
            <div className="scroll">
              <table className="compare">
                <thead>
                  <tr>
                    <th>Images</th>
                    <th className="num">How many</th>
                    <th>Used in</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Unsplash photos: a beagle, a cat, a person and a French bulldog</td>
                    <td className="num" data-label="How many">
                      {recorded.memories.length}
                    </td>
                    <td data-label="Used in">
                      <a href="#/unnormalised">Run A</a>, <a href="#/normalised">run B</a>, <a href="#/bayes">confidence test 1</a>
                    </td>
                  </tr>
                  <tr>
                    <td>The four, plus a horse, a kitten, a landscape, an armchair, a car and a puppy</td>
                    <td className="num" data-label="How many">
                      {ten.memories.length}
                    </td>
                    <td data-label="Used in">
                      <a href="#/normalised/10">Runs A and B with ten photos</a>
                    </td>
                  </tr>
                  <tr>
                    <td>
                      The same ten, five stored at step 0 and five added at step {fixes.setup.inject_at}. The horse is replaced: by a random
                      vector in test 1, where its link was dead, and by a tabby cat in test 2.
                    </td>
                    <td className="num" data-label="How many">
                      {fixMemories.length}
                    </td>
                    <td data-label="Used in">
                      <a href="#/beyond">New-memory tests 1</a> and <a href="#/beyond/fix">2</a>
                    </td>
                  </tr>
                  <tr>
                    <td>CIFAR-100 test set, the first {CS.ref} images</td>
                    <td className="num" data-label="How many">
                      {CS.ref}
                    </td>
                    <td data-label="Used in">
                      <a href="#/paper">Run C tests 1</a>, <a href="#/paper/tuned">2</a> and <a href="#/paper/steps">4</a>;{" "}
                      <a href="#/beyond/delta-n">new-memory test 3</a> ({CS.inject.old} at step 0, {CS.inject.new} added at step{" "}
                      {n0(CS.inject.at)}); <a href="#/bayes/200">confidence tests 2</a> and <a href="#/bayes/relative">3</a>
                    </td>
                  </tr>
                  <tr>
                    <td>CIFAR-100 test set, the first 500 images</td>
                    <td className="num" data-label="How many">
                      500
                    </td>
                    <td data-label="Used in">
                      <a href="#/paper/1000">Run C test 3</a>, for its similarity and survival check
                    </td>
                  </tr>
                  <tr>
                    <td>CIFAR-100 test set, the first {n0(CS.big)} images</td>
                    <td className="num" data-label="How many">
                      {n0(CS.big)}
                    </td>
                    <td data-label="Used in">
                      <a href="#/paper/1000">Run C test 3</a>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </Card>
          <Card label="Approach" meta="The same in every run, except where noted">
            <ul className="points">
              <li>
                <b>Encoding.</b> Each image goes once through I-JEPA ViT-H/14 (<code>facebook/ijepa_vith14_1k</code>). Its patch outputs
                are averaged into one vector of 1,280 numbers. Run A uses these vectors as they are; every later run scales them to length
                1 for replay.
              </li>
              <li>
                <b>No training.</b> I-JEPA is used as released and frozen: every notebook used here calls <code>model.eval()</code> and encodes
                under <code>torch.no_grad()</code>. The memory model has no learned weights. It is the paper's equation stepped forward in
                time, with γ, δ, η, β and p set by hand or taken from run C's sweep.
              </li>
              <li>
                <b>Stepping.</b> Euler's method with h = {recorded.base_params.h} and a floor at 0: {photoSteps} steps for the photo
                runs, {cifarSteps} for the CIFAR-100 runs. <a href="#/paper/steps">Run C test 4</a> also tries four other step sizes and
                RK45.
              </li>
              <li>
                <b>Decay rates.</b> Drawn at random from U[0.5, 1.5] in the photo runs; evenly spaced from 0.5 to 1.5 in the CIFAR-100
                runs and in confidence test 1.
              </li>
              <li>
                <b>Seed and threshold.</b> One seed, {recorded.seed}, in every run. A memory counts as left when its activation is above
                0.001.
              </li>
            </ul>
          </Card>
        </div>
      </div>
    </Section>
  );
}

function ModelChapter() {
  return (
    <>
      <Chapter
        id="model"
        sub={
          <div className="grid term-row">
            {FORCES.map((f) => (
              <span key={f.key} className="label ink">
                {f.name}
              </span>
            ))}
          </div>
        }
      >
        Model
      </Chapter>
      <Section
        id="equation"
        label="Equation 2"
        num={2}
        headline="Four forces act on every memory."
        lead="Each stored memory has an activation. All four start at 1 and evolve under the paper's equation (2). Scroll to take the forces one at a time."
      >
        <div className="grid">
          <div className="indent stack">
            <Card label="Equation 2" meta="Ghosh, Jaiswal and Gupta, section 2.7" className="equation-card">
              <Tex block>{String.raw`\frac{da}{dt} = -Aa \;-\; \gamma L a \;-\; \delta\,(\mathbf{1}^\top a)\,\mathbf{1} \;+\; \eta\, S(t)\, F(a)`}</Tex>
            </Card>
            <div className="prose-cols" data-reveal>
              <p>
                The first three terms are minus the gradient of an energy,{" "}
                <Tex>{"E(a) = \\tfrac12 a^\\top A a + \\tfrac{\\gamma}{2} a^\\top L a + \\tfrac{\\delta}{2}(\\mathbf{1}^\\top a)^2"}</Tex>
                , so without replay the system only loses energy. Replay is an outside push and is not part of <Tex>{"E"}</Tex>.
              </p>
              <p>
                The code steps forward with Euler's method, <Tex>{"a \\leftarrow \\max(0,\\, a + h\\,\\dot a)"}</Tex> with h = 0.01,
                as in the paper's equation (5), plus a floor at zero. The two runs differ only in the replay scores inside{" "}
                <Tex>{"F(a)"}</Tex>: raw embeddings in run A, embeddings scaled to length 1 in run B. Run C's test 4 checks the stepping
                against an adaptive solver, RK45.
              </p>
            </div>
          </div>
        </div>
      </Section>
      <ForcesScrolly />
    </>
  );
}

function MemoriesSection() {
  return (
    <>
      <Section
        id="memories"
        label="The memories"
        num={3}
        headline="Four photos, four memories."
        lead="A beagle, a cat, a person and a French bulldog from Unsplash. Each is encoded once by I-JEPA and stored with its own decay rate, the same in both runs."
      />
      <MemoryStack />
    </>
  );
}

function HowItRunsSection() {
  return (
    <Section
      id="how-it-runs"
      label="Architecture"
      num={6}
      headline="From photo to memory to result."
      lead="Encoding needs the 2.5 GB I-JEPA checkpoint once. After that the dynamics are a few hundred lines of PyTorch that run in seconds."
    >
      <div className="grid">
        <div className="indent stack">
          <div className="card flow-card" data-reveal>
            <div className="card-head">
              <div className="label">The flow</div>
              <div className="meta">One pass, then 500 steps of the equation</div>
            </div>
            <Flow />
          </div>
          <div data-reveal>
            <Pipeline />
          </div>
        </div>
      </div>
    </Section>
  );
}

function PaperSection() {
  return (
    <Section
      id="paper"
      label="The paper"
      num={7}
      headline="Same equations, real embeddings."
      lead="The paper proves its results for any embeddings, then illustrates them with synthetic data. Everything here that isn't about the embeddings is the same."
    >
      <div className="grid">
        <div className="indent stack">
          <Card label="Setup" meta="Paper section 5 · these runs">
            <div className="scroll">
              <table className="compare">
                <thead>
                  <tr>
                    <th />
                    <th>Paper</th>
                    <th>These runs</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Embeddings</td>
                    <td data-label="Paper">Random draws from a standard Gaussian</td>
                    <td data-label="These runs">I-JEPA ViT-H/14 features of real photos, averaged over image patches</td>
                  </tr>
                  <tr>
                    <td>Dimension d</td>
                    <td data-label="Paper">64</td>
                    <td data-label="These runs">1,280</td>
                  </tr>
                  <tr>
                    <td>Memories N</td>
                    <td data-label="Paper">200</td>
                    <td data-label="These runs">
                      {recorded.memories.length}; {ten.memories.length} in the second run B experiment; 200 in run C, in new-memories test 3
                      (100 + 100) and in Bayesian confidence tests 2 and 3; 1,000 in run C test 3
                    </td>
                  </tr>
                  <tr>
                    <td>Training</td>
                    <td colSpan={2}>
                      None in these runs. I-JEPA is used as released, frozen, only to encode each image once. The memory model has no
                      learned weights: it is the paper's equation stepped forward in time, with its parameters set by hand or by run C's
                      sweep.
                    </td>
                  </tr>
                  <tr>
                    <td>What the graph encodes</td>
                    <td data-label="Paper">
                      Nothing. Cosine similarity between independent random vectors centres on 0 with a spread of about 1/√64 ≈ 0.13,
                      so roughly half the edges are cut to zero.
                    </td>
                    <td data-label="These runs">How alike I-JEPA finds the photos. Measured for the four photos: every pair between 0.30 and 0.47, so no edge is zero.</td>
                  </tr>
                  <tr>
                    <td>Replay scores</td>
                    <td data-label="Paper">
                      <Tex>{"F(a) = \\mathrm{softmax}(\\beta X^\\top X a)"}</Tex>, raw embeddings
                    </td>
                    <td data-label="These runs">Run A as the paper writes it; run B with each embedding scaled to length 1</td>
                  </tr>
                  <tr>
                    <td>Parameters</td>
                    <td colSpan={2}>
                      Same in both: γ = {recorded.base_params.gamma}, δ = {recorded.base_params.delta}, β = {recorded.base_params.beta}, h ={" "}
                      {recorded.base_params.h}, α ~ U[0.5, 1.5], S(t) ~ Bernoulli(p)
                    </td>
                  </tr>
                  <tr>
                    <td>Run length and seeds</td>
                    <td data-label="Paper">3,000 steps, averaged over 10 seeds</td>
                    <td data-label="These runs">
                      {recorded.steps} steps (3,000 at 200 memories and more), one seed ({recorded.seed})
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </div>
      <hr className="rule" />
      <div className="grid" style={{ marginTop: 40 }} data-reveal>
        <span className="label" style={{ gridColumn: "1 / 2", paddingTop: "0.5em" }}>
          Section 6.6
        </span>
        <blockquote className="quote indent">
          <p>
            “The experiments presented in this work focus on synthetic memory patterns. Applying the framework to realistic embeddings
            derived from language models or multimodal agents would provide a more direct evaluation of its practical relevance.”
          </p>
          <cite className="muted">
            Ghosh, Jaiswal and Gupta, Limitations and Future Directions. These runs are a small first step at that: one image model,
            up to 1,000 images, one seed.
          </cite>
        </blockquote>
      </div>
    </Section>
  );
}

const NOTEBOOK_ROWS: { path: string; href: string; what: string; output?: string }[] = [
  {
    path: "metacognition.ipynb",
    href: NOTEBOOKS.original,
    what: "Run A: one run of 500 steps, retrieval, and the three regime sweeps.",
    output: "results/notebook_output.txt",
  },
  {
    path: "colab/unnormalised/metacognition_4_memories.ipynb",
    href: NOTEBOOKS.unnormalised4,
    what: "Run A again, then replay tracking in the cell headed TRUE RUN 1 REPRODUCTION WITH F(a) TRACKING. The exploratory cells before that one use other settings and aren't used on this site.",
    output: "results/replay_tracking_output.txt",
  },
  {
    path: "colab/normalised/normalised_metacognition.ipynb",
    href: NOTEBOOKS.normalised4,
    what: "Run B with 4 memories: raw and normalised replay side by side.",
    output: "results/normalised_output.txt",
  },
  {
    path: "colab/normalised/metacognition_10_mem.ipynb",
    href: NOTEBOOKS.normalised10,
    what: "Run B with 10 memories: raw and normalised replay side by side.",
    output: "results/normalised_10_memories_output.txt",
  },
  {
    path: "colab/normalised/beyond_paper/5_5_forgetting_test.ipynb",
    href: NOTEBOOKS.forgetting,
    what: "Beyond the paper, test 1: five memories from step 0, five more added at step 250. The horse photo's link was dead, so a random vector stands in for it.",
    output: "results/forgetting_5_plus_5_output.txt",
  },
  {
    path: "colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb",
    href: NOTEBOOKS.forgettingFixes,
    what: "Beyond the paper, test 2: the same test with a photo in every slot, run three ways: new memories start at 1, at the mean activation, or warm up over 50 steps.",
    output: "results/forgetting_fixes_output.txt",
  },
  {
    path: "colab/paper/paper_scale_real_jepa.ipynb",
    href: NOTEBOOKS.paperScale,
    what: "Run C: the paper's N = 200 and 3,000 steps with normalised replay, on the first 200 CIFAR-100 test images encoded with I-JEPA.",
    output: "results/paper_scale_output.txt",
  },
  {
    path: "colab/paper/paper_scale_tuned.ipynb",
    href: NOTEBOOKS.paperTuned,
    what: "Run C, test 2: the same 200 images and settings, run 25 times over five values of γ and five of δ.",
    output: "results/paper_tuned_output.txt",
  },
  {
    path: "colab/baysian approach/baysian_4_mem.ipynb",
    href: NOTEBOOKS.bayesFour,
    what: "Bayesian confidence, test 1: run B's four photos for 500 steps, standard replay against the same run with a confidence per memory updated by Bayes' rule.",
    output: "results/bayesian_4_memories_output.txt",
  },
  {
    path: "colab/baysian approach/baysian_200_mem.ipynb",
    href: NOTEBOOKS.bayes200,
    what: "Bayesian confidence, test 2: the same rule on run C's 200 images for 3,000 steps, with γ = 0.05 and δ = 0.001.",
    output: "results/bayesian_200_output.txt",
  },
  {
    path: "colab/baysian approach/baysian 200 fixed.ipynb",
    href: NOTEBOOKS.bayesRelative,
    what: "Bayesian confidence, test 3: the same 200 images and settings, with confidence built from evidence relative to the average replay.",
    output: "results/bayesian_200_fixed_output.txt",
  },
  {
    path: "colab/4,5,6/4,5,6.ipynb",
    href: NOTEBOOKS.scaleChecks,
    what: "Three tests in one notebook: new memories test 3 (δ/N with 100 + 100 CIFAR-100 images), run C test 3 (1,000 images) and run C test 4 (Euler against RK45, five step sizes). The file was saved without its output; the printed output is copied from the Colab run, and the numbers it wrote are in results/experiments_4_5_6_results.json.",
    output: "results/experiments_4_5_6_output.txt",
  },
  {
    path: "colab/_facebook_ijepa_vith14_1k.ipynb",
    href: NOTEBOOKS.ijepaSample,
    what: "Encoder check: loads I-JEPA and prints the cosine similarity of a dog photo with a cat (0.3244) and with another dog (0.3804).",
  },
  {
    path: "colab/facebook_vjepa2_vitl_fpc64_256.ipynb",
    href: NOTEBOOKS.vjepaSample,
    what: "Video encoder trial: V-JEPA 2 returns an embedding of shape [1, 8192, 1024], then the classification step stops with an error because the model id it asks for isn't on Hugging Face. Not used here.",
  },
];

/** A path that may wrap after each slash, never inside a name. */
const breakAtSlashes = (path: string) =>
  path.split("/").flatMap((seg, i, all) => (i < all.length - 1 ? [`${seg}/`, <wbr key={i} />] : [seg]));

function ReproduceSection() {
  return (
    <Section
      id="reproduce"
      label="Notebooks"
      num={8}
      headline="Every Colab run, as it ran."
      lead="Each notebook is on GitHub with its code, and all but 4,5,6.ipynb with their printed output and figures exactly as they ran in Colab. The printed output of each run used on this site is also kept word for word in results/."
    >
      <div className="grid">
        <div className="indent stack">
          <div className="card" data-reveal>
            <div className="scroll">
              <table className="notebooks">
                <thead>
                  <tr>
                    <th>Notebook</th>
                    <th>What it runs</th>
                    <th>Recorded output</th>
                  </tr>
                </thead>
                <tbody>
                  {NOTEBOOK_ROWS.map((r) => (
                    <tr key={r.path}>
                      <td>
                        <a href={r.href}>
                          <code>{breakAtSlashes(r.path)}</code>
                        </a>
                      </td>
                      <td>{r.what}</td>
                      <td>
                        {r.output ? (
                          <a href={file(r.output)}>
                            <code>{r.output.replace("results/", "")}</code>
                          </a>
                        ) : (
                          <span className="muted">In the notebook</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <p className="muted" data-reveal>
            Paths are under <code>notebooks/</code>. The repository also has a script that reruns the original notebook's experiments
            locally:
          </p>
          <pre data-reveal>
            <code>
              {"pip install -r requirements.txt\n"}
              {"python run_experiments.py\n"}
              <span className="comment">{"# first run downloads I-JEPA (about 2.5 GB); later runs:\n"}</span>
              {"python run_experiments.py --embeddings outputs/embeddings.pt"}
            </code>
          </pre>
        </div>
      </div>
    </Section>
  );
}
