# Dynamical Memory with JEPA Embeddings

Implementation of the dynamical memory framework from
"The Dynamics of Memory: Replay, Diffusion, and Attractor Formation"
(Ghosh, Jaiswal, Gupta — MetaCognition Labs) using real I-JEPA
embeddings from Hugging Face instead of synthetic Gaussians.

The same results are also written up as a website in [`web/`](web/); see [Website](#website). Every Colab notebook behind them is in [`notebooks/`](notebooks/), with its outputs as it ran; see [Colab notebooks](#colab-notebooks).

## What This Implements

The core memory evolution equation:

$$
\frac{da}{dt} = -Aa \;-\; \gamma L a \;-\; \delta\,(\mathbf{1}^\top a)\,\mathbf{1} \;+\; \eta\,S(t)\,F(a)
$$

where $a \in \mathbb{R}^N$ holds one activation per stored memory and every memory starts at $a_i(0) = 1$.

| Term | What it does | Code |
|---|---|---|
| $-Aa$ | **Decay.** $A = \mathrm{diag}(\alpha_i)$, one rate per memory, drawn from $U(0.5,\ 1.5)$. | `decay` |
| $-\gamma L a$ | **Diffusion** over the semantic graph. $L = D - W$ with $W_{ij} = \max(0, \cos(x_i, x_j))$ and $W_{ii} = 0$. | `_build_laplacian` |
| $-\delta(\mathbf{1}^\top a)\mathbf{1}$ | **Global inhibition.** Total activation suppresses every memory equally. | `inhibition` |
| $\eta\,S(t)\,F(a)$ | **Replay.** $S(t) \sim \mathrm{Bernoulli}(p)$ at every step. $F(a) = \mathrm{softmax}(\beta X X^\top a)$, with $X$ the $N \times d$ matrix of raw embeddings. | `_replay_operator` |

- **Integration:** forward Euler, $a \leftarrow \max(0,\ a + h\,\dot a)$, with $h = 0.01$. So 500 steps cover $t \in [0, 5]$.
- **Energy:** $E(a) = \tfrac12 a^\top A a + \tfrac{\gamma}{2} a^\top L a + \tfrac{\delta}{2}(\mathbf{1}^\top a)^2$.
  - The decay, diffusion and inhibition terms of $\dot a$ are exactly $-\nabla E$. Without replay, the system is a gradient flow on $E$.
  - Replay is an external drive and is not part of $E$.
- **Retrieval:** the score of memory $i$ is $\cos(q, x_i) \cdot a_i$, i.e. similarity weighted by current activation.
- **Embeddings:** each image goes through [`facebook/ijepa_vith14_1k`](https://huggingface.co/facebook/ijepa_vith14_1k) (I-JEPA, ViT-H/14). The last hidden state is mean-pooled over patches to a 1280-d vector.

## Setup

Four Unsplash images, each encoded once and stored as a memory. All runs share these settings: $\gamma = 0.2$, $\delta = 0.1$, $\beta = 3.0$, $h = 0.01$, 500 steps, seed 42.

| # | Memory | Decay rate $\alpha$ |
|---|---|---|
| 0 | beagle | 0.87 |
| 1 | cat | 1.45 |
| 2 | person | 1.23 |
| 3 | French bulldog | 1.10 |

> **Labels in the recorded output.** The labels were renamed after the run to match the photos. The printed output and the Colab figures in [`results/`](results/) show the labels used when the notebook ran: `golden_retriever` (beagle), `cat`, `pug` (person) and `cute_dog` (French bulldog). Labels are only used for printing, so no number depends on them.

## Results

Sections 1 to 3 come from the notebook run in [`notebooks/metacognition.ipynb`](notebooks/metacognition.ipynb). Sections 4 to 13 come from the later Colab runs in [`notebooks/colab/`](notebooks/colab/). For sections 1 to 3:

- The printed output is in [`results/notebook_output.txt`](results/notebook_output.txt), copied verbatim.
- Every value is collected in [`results/metrics.json`](results/metrics.json).

### 1. Single run (η = 0.8, p = 0.3)

![Activation norm, energy and final activations for the single run](results/figures/metacognition/dynamics_demo.png)

| Memory | Decay $\alpha$ | Final activation |
|---|---|---|
| beagle | 0.87 | 0 |
| cat | 1.45 | 0 |
| person | 1.23 | **0.1379** |
| French bulldog | 1.10 | 0 |

Final energy is **0.0150**.

- **One memory survives.** Three of the four activations reach exactly 0. The survivor is not the memory with the slowest decay: that was the beagle ($\alpha = 0.87$). Replay picked the winner, not decay.
- **Activation norm.** ‖a‖ falls from 2.0 and settles into a noisy plateau around 0.15 from step ~280 onward.
- **Energy.** $E$ starts at about 3.13 and falls roughly 200× to 0.015. From step ~280 it fluctuates around 0.015–0.02, where replay puts in about as much as decay removes.

### 2. Retrieval

The query is the beagle image, the same image as memory 0.

| Rank | Memory | Score |
|---|---|---|
| 1 | person | 0.0414 |
| 2 | French bulldog | 0.0000 |
| 3 | beagle | 0.0000 |

**The exact-match memory ranks last.**

- The query is identical to the beagle memory (cosine similarity 1), but the beagle's activation decayed to 0.
- The score is cosine × activation, so once activations collapse, only the surviving memory can score above zero.
- Ranks 2 and 3 are tied at 0, so their order is arbitrary.
- The top score implies a cosine similarity between the beagle and person embeddings of about $0.0414 / 0.1379 \approx 0.30$.

### 3. Three dynamical regimes

The same four memories were run under three settings of replay strength $\eta$ and replay probability $p$. The notebook ran two sweeps of this.

#### Sweep B (final version, notebook cell 5)

![Collapse, balanced and runaway regimes, sweep B](results/figures/metacognition/three_regimes_sweep_b.png)

| Regime | η | p | η·p | Final ‖a‖ | Final E |
|---|---|---|---|---|---|
| Collapse | 0.05 | 0.05 | 0.0025 | 0.0048 | 0.000014 |
| Balanced | 2.0 | 0.4 | 0.8 | 0.5003 | 0.197150 |
| Runaway | 10.0 | 0.9 | 9.0 | 5.7369 | 25.923445 |

- **Collapse.** Replay is too weak to matter. Activation decays smoothly to about 0, as it would with decay alone.
- **Balanced.** ‖a‖ drops over the first ~100 steps, then hovers between about 0.45 and 0.65. Replay and decay offset each other.
- **Runaway.** ‖a‖ climbs from 2.0 to about 5.5–6.1 and stays there. Final energy is about 8× the starting energy. Replay dominates.
  - "Runaway" here means *replay-dominated*, not divergent. $F(a)$ sums to 1, so replay adds at most η per unit time in total, while decay and inhibition grow with $a$. That caps ‖a‖, which is why the curve levels off instead of blowing up.

> The final numbers in the table do **not** come from the plotted runs. Cell 5 plotted the three regimes, then ran each one again with fresh random draws to print the final state. That is why the plotted Balanced curve ends near 0.47 while the table says 0.5003. [`run_experiments.py`](run_experiments.py) takes the figure and the numbers from the same run.

#### Sweep A (first version, notebook cell 3)

![Collapse, balanced and runaway regimes, sweep A](results/figures/metacognition/three_regimes_sweep_a.png)

| Regime | η | p | η·p | Final ‖a‖ (read off the figure) |
|---|---|---|---|---|
| Collapse | 0.1 | 0.1 | 0.01 | ≈ 0.01 |
| Balanced | 2.0 | 0.5 | 1.0 | ≈ 0.6 (fluctuating 0.5–0.7) |
| Runaway | 8.0 | 0.9 | 7.2 | ≈ 4.7 |

This sweep printed no numbers. Both sweeps show the same three regimes. In both, the level where ‖a‖ settles rises with the replay drive η·p.

### 4. Replay tracking (second Colab run)

A second Colab run repeated the single run with the same images, seed and settings. At every step it logged the softmax replay weights $F(a)$, the pre-softmax scores and each force. It is the cell headed `TRUE RUN 1 REPRODUCTION WITH F(a) TRACKING` in [`notebooks/colab/unnormalised/metacognition_4_memories.ipynb`](notebooks/colab/unnormalised/metacognition_4_memories.ipynb). The earlier cells in that notebook repeat the original notebook's runs, and two exploratory cells just before it use other settings; their output isn't used here.

- **Printed output:** [`results/replay_tracking_output.txt`](results/replay_tracking_output.txt), copied word for word.
- **Numbers:** [`results/replay_tracking.json`](results/replay_tracking.json).
- **Labels:** that run's output and figure use `labrador` for the beagle and `cute_dog` for the French bulldog.

![Replay tracking: activations, replay weights, replay share, forces, energy and pre-softmax scores](results/figures/colab/unnormalised/softmax_results.png)

- **It reproduces the first run.** The person ends at 0.137944; the notebook printed 0.13794458.
- **Replay went to one memory.**
  - Replay fired at 154 of the 500 steps.
  - Printed to 4 decimals, the person's replay weight is 1.0000, averaged over the first 10% of events and again over the last 10%. The other three get 0.0000.
  - The figure shows the same split at every replay event.
- **The person's pre-softmax score is the highest at every replay event** (bottom-right panel). Near the start it is about 640, against about 625 for the next, read off the panel. Multiplied by β = 3, a gap that size leaves the others a vanishing share.

Measured cosine similarity between the 1,280-number embeddings:

| | beagle | cat | person | French bulldog |
|---|---|---|---|---|
| beagle | 1.0000 | 0.3188 | 0.3005 | 0.3701 |
| cat | 0.3188 | 1.0000 | 0.4488 | 0.4276 |
| person | 0.3005 | 0.4488 | 1.0000 | 0.4673 |
| French bulldog | 0.3701 | 0.4276 | 0.4673 | 1.0000 |

- Every pair is between 0.30 and 0.47, so no edge of the graph is zero.
- The French bulldog's closest match is the person (0.47), not the beagle (0.37).
- Beagle–person is 0.3005, which matches the 0.30 implied by the retrieval score in §2.

Mean force on each memory over the 500 steps:

| Memory | Decay | Diffusion | Inhibition | Replay | Net |
|---|---|---|---|---|---|
| beagle | −0.13657 | +0.00137 | −0.06559 | 0 | −0.20079 |
| cat | −0.15419 | +0.01930 | −0.06559 | 0 | −0.20047 |
| person | −0.32114 | −0.03209 | −0.06559 | +0.24640 | −0.17241 |
| French bulldog | −0.14586 | +0.01142 | −0.06559 | 0 | −0.20003 |

- **Inhibition is identical for every memory**, as the model says it should be.
- **Only the person receives replay.** Its decay is the largest because its activation stays highest.
- **Diffusion moves a little activation from the person to the other three.**

### 5. Raw vs normalised replay (third Colab run)

[`notebooks/colab/normalised/normalised_metacognition.ipynb`](notebooks/colab/normalised/normalised_metacognition.ipynb) runs the single run twice on the same encoded photos. The only difference is inside the replay operator:

- **Raw arm:** scores memories with the raw embeddings, $s = X X^\top a$, as the paper writes $F(a)$.
- **Normalised arm:** scales each embedding to length 1 first, so the scores are sums of cosine similarities weighted by activation.

Its printed output is in [`results/normalised_output.txt`](results/normalised_output.txt), and the numbers are in [`results/normalised_replay.json`](results/normalised_replay.json).

![Raw replay (top row) and normalised replay (bottom row)](results/figures/colab/normalised/normalised.png)

| Memory | Decay rate α | Raw arm | Normalised arm |
|---|---|---|---|
| beagle | 0.87 | 0 | 0.049097 |
| French bulldog | 1.10 | 0 | 0.039555 |
| person | 1.23 | 0.146975 | 0.035070 |
| cat | 1.45 | 0 | 0.030218 |

| Replay share, last 10% of events | beagle | cat | person | French bulldog |
|---|---|---|---|---|
| Raw arm | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| Normalised arm | 0.2511 | 0.2466 | 0.2491 | 0.2532 |

- **Memories above 0.001 at step 500:** 1 of 4 in the raw arm, 4 of 4 in the normalised arm.
- **Decay order:** in the normalised arm the final activations follow the decay rates, with the slowest-decaying memory highest.
- **Same replay timing:** the seed is reset before each arm, so replay fired at the same 154 steps in both.
- **Why the raw arm ends at 0.146975, not the original notebook's 0.137944:** that reset comes after the decay rates are drawn, so the coin flips start four draws earlier than in the original notebook.
- **A change to the model, not a code fix:** the paper writes $F(a)$ with raw embeddings.

### 6. Raw vs normalised replay with 10 memories (fourth Colab run)

[`notebooks/colab/normalised/metacognition_10_mem.ipynb`](notebooks/colab/normalised/metacognition_10_mem.ipynb) repeats §5 with ten photos: the four above plus a horse, a kitten, a landscape, an armchair, a car and a puppy. The settings are the same as §5: η = 0.8, β = 3, p = 0.3, 500 steps, seed 42.

- **Printed output:** [`results/normalised_10_memories_output.txt`](results/normalised_10_memories_output.txt), copied word for word.
- **Numbers:** [`results/normalised_10_memories.json`](results/normalised_10_memories.json).
- **Labels:** that run's output and figure use `labrador` for the beagle, `bulldog` for the French bulldog and `coffee` for the photo of an armchair on a cliff by the sea.

![Raw replay (top row) and normalised replay (bottom row) with 10 memories](results/figures/colab/normalised/normalised_10_memories.png)

In the order the notebook prints them, which is by unrounded decay rate:

| Memory | Decay rate α | Raw arm | Normalised arm |
|---|---|---|---|
| landscape | 0.56 | 0.1851 | 0.0170 |
| kitten | 0.66 | ≤ 0.001 | 0.0150 |
| horse | 0.66 | ≤ 0.001 | 0.0153 |
| beagle | 0.87 | ≤ 0.001 | 0.0122 |
| French bulldog | 1.10 | ≤ 0.001 | 0.0108 |
| car | 1.10 | ≤ 0.001 | 0.0106 |
| puppy | 1.21 | ≤ 0.001 | 0.0098 |
| person | 1.23 | ≤ 0.001 | 0.0102 |
| armchair | 1.37 | ≤ 0.001 | 0.0091 |
| cat | 1.45 | ≤ 0.001 | 0.0093 |

- **Memories above 0.001 at step 500:** 1 of 10 in the raw arm, 10 of 10 in the normalised arm.
- **The raw arm keeps only the landscape.** Here that is also the memory with the slowest decay. In the figure its replay weight is 1 at every replay event. In the 4-memory run the raw arm kept the person instead, which did not have the slowest decay.
- **Normalised replay weights even out.** In the figure they start between about 0.02 and 0.27 and settle near 0.10 each. The notebook doesn't print them, so these values are read off the figure.
- **Decay order is close, not exact.** Three neighbouring pairs end the other way round:
  - kitten 0.0150 below horse 0.0153 (both print α = 0.66);
  - puppy 0.0098 below person 0.0102;
  - armchair 0.0091 below cat 0.0093.

  The notebook prints "Decay rate predicts activation ranking (normalized): YES" because its check allows 0.001 of slack between neighbours, and every gap here is smaller than that.
- **"DEAD" in the printed table means at or below 0.001.** The raw arm's other nine values are only known to be at most 0.001.
- **Same replay timing in both arms**, as in §5: the seed is reset after the decay rates are drawn.

### 7. Beyond the paper: new memories added partway through (fifth Colab run)

Every run above stores all of its memories at step 0. [`notebooks/colab/normalised/beyond_paper/5_5_forgetting_test.ipynb`](notebooks/colab/normalised/beyond_paper/5_5_forgetting_test.ipynb) stores five at step 0 and runs for 250 steps, then adds five new ones at activation 1 and runs all ten to step 500. It uses normalised replay with the same settings as §5 and §6: η = 0.8, β = 3, γ = 0.2, δ = 0.1, h = 0.01, p = 0.3, seed 42.

- **Printed output:** [`results/forgetting_5_plus_5_output.txt`](results/forgetting_5_plus_5_output.txt), copied word for word.
- **Numbers:** [`results/forgetting_5_plus_5.json`](results/forgetting_5_plus_5.json).
- **Labels:** `labrador` is the beagle, `bulldog` the French bulldog and `coffee` the armchair, as in §6.
- **The horse is not a photo.** Its link returned 404 three times, so the notebook used a random vector, `torch.randn(1280)`, in its place. It is called the random vector below.

![Five old memories, five new ones added at step 250](results/figures/colab/normalised/beyond_paper/forgetting_5_plus_5.png)

| Memory | Group | Decay rate α | Step 250 | Step 500 | Change (printed) |
|---|---|---|---|---|---|
| beagle | old | 0.87 | 0.073327 | 0.007573 | −89.7% |
| cat | old | 1.45 | 0.026353 | 0.010322 | −60.8% |
| person | old | 1.23 | 0.039891 | 0.009057 | −77.3% |
| random vector (`horse`) | old | 1.10 | 0.024744 | 0.000389 | −98.4% |
| landscape | old | 0.66 | 0.125476 | 0.007487 | −94.0% |
| French bulldog | new | 0.66 | 1 (added) | 0.044735 | |
| kitten | new | 0.56 | 1 (added) | 0.055639 | |
| car | new | 1.37 | 1 (added) | 0.012323 | |
| armchair | new | 1.10 | 1 (added) | 0.018428 | |
| puppy | new | 1.21 | 1 (added) | 0.016772 | |

- **Above 0.001 at step 500:** 4 of 5 old memories and 5 of 5 new ones. The old memory below it is the random vector. All four old photos stay.
- **The old photos fall 61% to 94% from step 250 to step 500.** There is no copy of the run without the new memories, so this change also holds whatever decay would have happened anyway.
- **The figure shows when it happens.**
  - Before step 250 the old memories fall slowly. After it they bend down sharply.
  - The random vector drops to 0 almost at once. Within about 100 steps the photos are close to 0 on the panel's scale.
  - The old memories' replay weights drop at step 250, from between 0.15 and 0.24 to between 0 and 0.11. They climb back to between 0.08 and 0.11 by step 500.
  - These values are read off the figure; the notebook doesn't print them.
- **Summed activation goes from 0.290 to 5.290 at the injection, about 18 times.** The inhibition term $\delta(\mathbf{1}^\top a)$ is proportional to that sum and takes the same amount off every memory. The run didn't log forces, so each term's share isn't recorded.
- **New memories end above every old one, but they are 250 steps younger.**
  - Landscape (old) and French bulldog (new) both print α = 0.66. They end at 0.0075 and 0.0447.
  - Without a run that adds the same five at step 0, being younger and arriving late can't be told apart.
- **The printed verdict counts the random vector.** The notebook ends with "CATASTROPHIC FORGETTING: 1 old memories died after injection" and "Total old-memory activation: 0.2898 → 0.0348 (−88.0%)". The memory that died is the random vector.
  - In 1,280 dimensions, a random vector's cosine similarity with any fixed vector is close to 0, with a spread of about 0.028.
  - So its replay score gets almost nothing from the new memories.
- **Starting new memories lower** is tested in §8.

### 8. Beyond the paper: adding new memories gently (sixth Colab run)

[`notebooks/colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb`](notebooks/colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb) runs the §7 test three ways. Steps 0 to 249 are identical in every arm; only how the five new memories enter at step 250 changes. Same settings and seed as §7.

| Arm | How each new memory starts | Old activation kept (printed) | Old ÷ new at step 500 (printed) |
|---|---|---|---|
| Start at 1 | at activation 1, as in §7 | 14.6% | 0.32 |
| Start at the mean | at the mean activation when it is added (one line: `init_val = self.activations.mean().item()`) | 21.3% | 0.98 |
| Warm up | at 0.001, then gains target/50 per step for 50 steps, target being the mean when it is added | 21.2% | 0.96 |

- **Printed output:** [`results/forgetting_fixes_output.txt`](results/forgetting_fixes_output.txt), copied word for word.
- **Numbers:** [`results/forgetting_fixes.json`](results/forgetting_fixes.json).
- **Labels:**
  - `horse` is the spaniel puppy photo that the other runs label `puppy`.
  - `puppy` is a new photo of a tabby cat.
  - As before, `labrador` is the beagle, `bulldog` the French bulldog and `coffee` the armchair.
  - Every slot is a photo; there is no random vector.

![Three ways to add the new memories](results/figures/colab/normalised/beyond_paper/forgetting_fixes.png)

- **No memory drops below 0.001 in any arm**, even when new memories start at 1. §7's one loss was the random vector.
- **Starting at the mean keeps 46% more of the old activation:** an old sum of 0.0604 at step 500, against 0.0414 when starting at 1.
  - Warm up ends within 0.0008 of starting at the mean for every memory.
  - Old and new end at about the same level.
- **Why starting lower helps:** the inhibition term $-\delta(\mathbf{1}^\top a)\mathbf{1}$ takes δ times the summed activation off every memory.
  - The old memories' sum just before step 250 is not printed. Each arm's printed retention puts it at about 0.284, the same in every arm.
  - Starting at 1 takes the sum to about 5.284, ×18.6.
  - Starting at the mean doubles it, to about 0.568.
  - Warming up barely changes it at first.
  - In the figure, starting at 1, the old memories drop to near 0 within about 60 steps. In the other two arms they fall smoothly.
- **Most of the old activation still goes, and decay alone explains that.**
  - Over steps 250 to 500, decay on its own multiplies a memory by (1 − 0.01α)^250: about 0.19 for α = 0.66, down to 0.03 for α = 1.45.
  - So with decay alone, the old sum would keep between 2.6% and 19.1%.
  - Starting at the mean keeps 21.3%, so the loss that remains is no bigger than ordinary decay. It isn't shown to be a capacity limit.
- **Not tested:**
  - a run with no new memories at all;
  - scaling δ as δ/N (run later with 100 + 100 CIFAR-100 images, §14.1);
  - boosting old memories' replay (the notebook's header lists it, but it isn't run);
  - other seeds.

### 9. Run C, test 1: the paper's scale on real I-JEPA (seventh Colab run)

[`notebooks/colab/paper/paper_scale_real_jepa.ipynb`](notebooks/colab/paper/paper_scale_real_jepa.ipynb) uses the paper's N = 200 and T = 3,000 with real images.

- **Images:** the first 200 CIFAR-100 test images, each 32 × 32, enlarged to 224 × 224 and encoded with I-JEPA. Embeddings are mean-pooled, 1,280-d.
- **Replay:** normalised, as in run B.
- **Settings:** decay rates evenly spaced from 0.5 to 1.5; η = 0.8, β = 3, γ = 0.2, δ = 0.1, p = 0.3, h = 0.01, seed 42.
- **Printed output:** [`results/paper_scale_output.txt`](results/paper_scale_output.txt), copied word for word.
- **Numbers:** [`results/paper_scale.json`](results/paper_scale.json).

![Paper scale on real I-JEPA](results/figures/colab/paper/paper_scale.png)

| | Printed |
|---|---|
| Embedding lengths | 18.7 to 30.2, mean 23.3 |
| Cosine similarity between memories | 0.2589 to 0.9573, mean 0.6812, spread 0.1062 |
| Above 0.001 at steps 500, 1,000, … 3,000 | 0 of 200 every time |
| Highest activation at step 3,000 | 0.000081 |
| Mean activation at step 3,000 | 0.000079 |
| Spearman ρ, decay rate vs final activation | 0.9877 |

- **None of the 200 stays above 0.001.** In the figure every activation drops from 1 to near 0 within the first few dozen steps.
- **The paper's equation explains it on its own.** Summed over all memories, diffusion drops out (the similarity graph is symmetric) and the replay weights add up to 1:

  $$\frac{d}{dt}\sum_i a_i = -\sum_i \alpha_i a_i - \delta N \sum_i a_i + \eta S(t)$$

  - With δ = 0.1 and N = 200, inhibition removes 20 times the total per unit of time, against decay of 0.5 to 1.5. From 1, every memory is below 0.001 within about 30 steps.
  - In the long run replay holds the total near ηp / (mean α + δN) = 0.24 / 21 ≈ 0.011, about 0.000057 per memory.
  - Even with replay at every step, the average couldn't stay above about 0.00019.
  - All 200 above 0.001 needs a total of 0.2, about 17.5 times more.
  - The equation for the total doesn't contain the embeddings.
- **Replay is spread evenly.** With unit-length embeddings and every cosine above 0, each score lies between 0 and the total activation.
  - At step 3,000 the total is 0.0158, so no memory's share is more than 5% above another's.
  - The figure's replay entropy sits at its maximum, ln 200 ≈ 5.30. The notebook doesn't print it.
- **The order follows decay rate, by tiny margins.** ρ = 0.9877, but the top ten are equal to six decimals (0.000081).
- **The printed verdict is ρ alone.** The notebook prints "Does the balanced regime hold with real embeddings? YES" whenever ρ > 0.5, with 0 survivors.
- **The "Paper's setup / Paper's result" lines are fixed text in the notebook**, not computed.
- **Not run:**
  - the paper's own raw Gaussian setup with these settings;
  - a larger η;
  - other images or seeds.
- **Lower δ** is test 2, §10.

### 10. Run C, test 2: sweeping γ and δ (eighth Colab run)

[`notebooks/colab/paper/paper_scale_tuned.ipynb`](notebooks/colab/paper/paper_scale_tuned.ipynb) runs test 1 25 times, over five values of each:
- γ: 0.2, 0.05, 0.02, 0.01, 0.005;
- δ: 0.1, 0.05, 0.01, 0.005, 0.001.

The images and the other settings are the same as test 1. The seed is reset at the start of every run, so replay fires at the same steps in all 25.

- **Printed output:** [`results/paper_tuned_output.txt`](results/paper_tuned_output.txt), copied word for word.
- **Numbers:** [`results/paper_tuned.json`](results/paper_tuned.json).

![The sweep: survivors and Spearman ρ for each γ and δ](results/figures/colab/paper/paper_tuned_sweep.png)

![Paper's values against the tuned ones](results/figures/colab/paper/paper_tuned_comparison.png)

Memories above 0.001 at step 3,000:

| γ \ δ | 0.1 | 0.05 | 0.01 | 0.005 | 0.001 |
|---|---|---|---|---|---|
| 0.2 (paper) | 0 | 0 | 0 | 0 | 200 |
| 0.05 | 0 | 0 | 0 | 0 | 200 |
| 0.02 | 0 | 0 | 0 | 0 | 181 |
| 0.01 | 0 | 0 | 0 | 0 | 162 |
| 0.005 | 0 | 0 | 0 | 0 | 143 |

- **The γ = 0.2, δ = 0.1 cell reproduces test 1:** 0 alive, ρ 0.9877, highest 0.000081.
- **δ sets the level.** Test 1's equation for the total gives an average per memory of ηp / (mean α + δN) / N:

  | δ | 0.1 | 0.05 | 0.01 | 0.005 | 0.001 |
  |---|---|---|---|---|---|
  | Predicted average per memory | 0.000057 | 0.00011 | 0.0004 | 0.0006 | 0.0010 |

  The printed highest activations follow it, whatever γ is.
- **At δ = 0.001 the average sits exactly on the 0.001 line.**
  - In the notebook's chosen run (γ = 0.05), the 200 end between 0.001015 and 0.001182, mean 0.001109.
  - With random replay timing, the average per memory moves by about 0.00012 (one standard deviation) around 0.001. So at any given step it's about as likely to be below the line as above it.
  - 200 of 200 is the count at step 3,000 of this run, not a margin.
- **γ doesn't need lowering; less of it loses memories.** At δ = 0.001:
  - the paper's γ = 0.2 also keeps 200;
  - γ = 0.02, 0.01 and 0.005 keep 181, 162 and 143;
  - the highest activation climbs from 0.001121 to 0.001583.
  - Diffusion pulls memories together. With less of it they spread apart, and the fast-decaying ones drop below the line.
- **The notebook's "best" is γ = 0.05** because its rule is most survivors, then the higher ρ: 0.9869, against 0.9847 for γ = 0.2.
- **Order by decay rate holds in every run:** ρ between 0.9847 and 0.9889.
- **The notebook's closing text is written into the code.** It says γ and δ both need cutting by about 10 to 20 times. The sweep shows δ needed 100 times and γ none.
- **Not run:**
  - δ between 0.001 and 0.005, or below 0.001;
  - other seeds or images;
  - the paper's own Gaussian setup.

### 11. Beyond the paper: Bayesian confidence, test 1 (ninth Colab run)

[`notebooks/colab/baysian approach/baysian_4_mem.ipynb`](notebooks/colab/baysian%20approach/baysian_4_mem.ipynb) gives every memory a second number next to its activation: a confidence $c_i \in [0, 1]$, starting at 0.5. It runs the four photos with normalised replay for 500 steps ($\gamma = 0.2$, $\delta = 0.1$, seed 42) twice: once as standard, once with confidence. Both draw one random number a step, so replay fires on the same steps in both.

- **Replay uses confidence:** $F(a, c) = \mathrm{softmax}\big(\beta\, \hat X^\top \hat X\, (a \odot (1 - w + w\,c))\big)$ with $w = 0.5$. The notebook's comments write $a \odot c$; the code blends, so $c = 0$ still leaves half the activation.
- **Update at each replay event:** Bayes' rule with the replay weight $r_i$ as the likelihood, $\tilde c_i = \dfrac{r_i c_i}{r_i c_i + (1 - r_i)(1 - c_i)}$, then $c_i \leftarrow c_i + \kappa(\tilde c_i - c_i)$ with $\kappa = 0.05$.
- **Every step:** $c_i \leftarrow c_i - \lambda h\, c_i$ with $\lambda = 0.01$, clipped to $[0.01, 0.99]$.
- **Decay rates** are `torch.linspace(0.5, 1.5, 4)`: 0.50, 0.83, 1.17, 1.50. §5 drew them at random, so the standard copy's numbers are not §5's.
- **Printed output:** [`results/bayesian_4_memories_output.txt`](results/bayesian_4_memories_output.txt), copied word for word.
- **Numbers:** [`results/bayesian_4_memories.json`](results/bayesian_4_memories.json).

![Standard against Bayesian, 4 memories](results/figures/colab/baysian/baysian%204%20mem.png)

| Memory | α | Standard | Bayesian | Difference | Confidence |
|---|---|---|---|---|---|
| beagle | 0.50 | 0.0956 | 0.0906 | −0.0049 | 0.0100 |
| cat | 0.83 | 0.0481 | 0.0486 | +0.0006 | 0.0100 |
| person | 1.17 | 0.0332 | 0.0343 | +0.0011 | 0.0100 |
| French bulldog | 1.50 | 0.0271 | 0.0277 | +0.0006 | 0.0100 |

- **Every confidence ends at the 0.01 floor.** All four memories stay above 0.001 in both copies, in the same order.
- **The update causes it, not the decay.**
  - $\lambda h = 0.0001$ a step keeps 95% over 500 steps.
  - In odds, Bayes' rule multiplies by $r/(1 - r)$, which is above 1 only for a memory that gets more than half of a replay. The weights add to 1, and with four memories each averages 1/4, so every replay lowers every memory's confidence.
  - In the figure the four curves fall together and reach the floor at about step 370.
- **Equal confidence only softens replay.**
  - With the same $c$ for every memory, the weight is one number $k$, and $\mathrm{softmax}(\beta \hat X^\top \hat X (k a)) = \mathrm{softmax}((k\beta) \hat X^\top \hat X a)$.
  - $k$ goes from 0.75 to 0.505, so the Bayesian copy runs with $\beta$ falling from 2.25 to about 1.5.
  - Flatter replay: the beagle, with the highest replay score, loses 0.0049 and the other three gain.
  - A standard run with $\beta = 1.5$ wasn't done.

### 12. Beyond the paper: Bayesian confidence, test 2 (tenth Colab run)

[`notebooks/colab/baysian approach/baysian_200_mem.ipynb`](notebooks/colab/baysian%20approach/baysian_200_mem.ipynb) runs the same rule on run C's 200 CIFAR-100 images for 3,000 steps, with $\gamma = 0.05$ and $\delta = 0.001$ (the §10 setting where all 200 stay). The notebook's notes read test 1's collapse as decay outrunning replay, so it changes two settings: $\kappa$ from 0.05 to 0.2, and $\lambda$ from 0.01 to 0.0001.

- **Printed output:** [`results/bayesian_200_output.txt`](results/bayesian_200_output.txt), copied word for word.
- **Numbers:** [`results/bayesian_200.json`](results/bayesian_200.json).

![Standard against Bayesian, 200 memories](results/figures/colab/baysian/baysian%20200%20mem.png)

| | Standard | Bayesian |
|---|---|---|
| Memories above 0.001 | 200 | 200 |
| Spearman ρ, decay against activation | 0.9869 | 0.9952 |
| Highest activation | 0.001182 | 0.001180 |
| Mean activation | 0.001109 | 0.001109 |
| Confidence: lowest, highest, mean | — | 0.0100, 0.0100, 0.0100 |

- **The standard copy is §10's γ = 0.05, δ = 0.001 cell** and prints the same numbers.
- **Confidence reaches the floor faster, within about 70 steps** (read off the figure).
  - With $r \approx 1/200$, the posterior from 0.5 is 0.005: one full Bayes step goes almost to 0.
  - $\kappa = 0.2$ keeps about 80% of a confidence per replay event, so at $r = 1/200$ it takes 18 events, about 60 steps, to reach 0.01.
  - The bigger step speeds the collapse. The slower decay keeps 99.7% over the run and changes nothing.
- **The confidence–decay correlation prints `nan`:** every confidence is the same.
- **Activations move by at most 0.000015, 1.3%.**
  - Gained most: lion (α 0.575), clock (0.897), chair (1.289), lion (0.832), chimpanzee (0.967).
  - Lost most: maple tree (1.013), mushroom (0.515), whale (1.374), pickup truck (1.249), mouse (0.982).
  - With every confidence at 0.01, this is §10's replay with $\beta \approx 1.5$. Softer replay takes from memories replayed more than average and gives to those replayed less.

### 13. Beyond the paper: Bayesian confidence, test 3, relative evidence (eleventh Colab run)

[`notebooks/colab/baysian approach/baysian 200 fixed.ipynb`](notebooks/colab/baysian%20approach/baysian%20200%20fixed.ipynb) keeps test 2's run and images and replaces the update.

- **Evidence:** $z_i = (r_i - \bar r)/\mathrm{sd}(r)$, then $e_i \leftarrow e_i + \kappa z_i$ with $\kappa = 0.01$, and $c_i = \sigma(e_i)$. $e$ starts at 0 and decays by $\lambda h\, e$ a step ($\lambda = 0.0001$, 99.7% kept over the run). Replay weight $w = 0.3$.
- **Both rules in log-odds.** Bayes' rule adds each observation's log-likelihood ratio. Tests 1 and 2 add $\log(r/(1 - r))$, below 0 for any memory with less than half of a replay. Test 3 adds $\kappa z$, and the $z$ values of all memories add up to 0: what some gain, others lose.
- **Printed output:** [`results/bayesian_200_fixed_output.txt`](results/bayesian_200_fixed_output.txt), copied word for word.
- **Numbers:** [`results/bayesian_200_fixed.json`](results/bayesian_200_fixed.json). The effective-strength ρ is printed only in the figure.

![Standard against relative evidence, 200 memories](results/figures/colab/baysian/baysian%20200%20fixed.png)

| | Standard | Relative evidence |
|---|---|---|
| Memories above 0.001 | 200 | 200 |
| Activation ρ, decay rank | 0.9869 | 0.9889 |
| Confidence ρ, decay rank | — | −0.0267 |
| Confidence: lowest, highest, mean | — | 0.0000, 1.0000, 0.5680 |
| Highest activation | 0.001182 | 0.001182 |
| Mean activation | 0.001109 | 0.001109 |

Most confident, all 1.0000: maple tree (α 1.013), whale (1.374), pickup truck (1.249), mushroom (0.515), mouse (0.982). Least confident, all 0.0000: clock (0.897), lion (0.575), chair (1.289), lion (0.832), clock (1.415).

- **Confidence spreads from 0 to 1, unrelated to decay rate** (ρ = −0.027), while activation follows decay (ρ = 0.9889).
- **0 and 1 are saturation.**
  - About 900 replay events (3,000 × 0.3). A memory steadily one standard deviation above average collects $e \approx 9$, and $\sigma(9) = 0.9999$.
  - $z$ is standardised, so a small but steady gap in replay is enough.
  - So 1.0000 means "replayed more than average, again and again", not a calibrated probability.
- **It ranks the same memories as test 2.** The five most confident are exactly test 2's five that lost most, and four of the five least confident are among its five that gained most. Both measure whether a memory gets more replay than average.
- **Probably similarity structure.** The normalised replay score is $\sum_j \cos(x_i, x_j)\, a_j$. Late in the run the activations are close together, so the score mostly reflects how similar a memory is to all the others. The notebook doesn't print each memory's summed similarity, so this isn't measured.
- **Effective strength $a \times c$** is computed after the run: ρ = 0.162 against decay (figure title).
  - Mushroom (α 0.515): activation 0.001181, confidence 1.0000.
  - Lion (α 0.575): activation 0.001163, confidence 0.0000.
  - Inside the run, confidence moves any activation by under about $3 \times 10^{-6}$ (figure).
- **Not run:**
  - other $\kappa$ or $w$;
  - other seeds;
  - any measure of accuracy: confidence here only counts replay.

### 14. Three more tests in one notebook (twelfth Colab run)

[`notebooks/colab/4,5,6/4,5,6.ipynb`](notebooks/colab/4,5,6/4,5,6.ipynb) runs three tests in one go. The notebook names them experiments 4, 5 and 6; here and on the website they are:

- **New memories, test 3 (§14.1):** δ/N with 100 + 100 CIFAR-100 images (notebook experiment 4).
- **Run C, test 3 (§14.2):** 1,000 memories (notebook experiment 5).
- **Run C, test 4 (§14.3):** Euler against RK45, and Euler at five step sizes (notebook experiment 6).

The notebook file was saved without its output, so the run's record is kept in `results/`:

- **Printed output:** [`results/experiments_4_5_6_output.txt`](results/experiments_4_5_6_output.txt), copied word for word from the Colab run.
- **Numbers:** [`results/experiments_4_5_6_results.json`](results/experiments_4_5_6_results.json), kept as the run wrote it. It contains a bare `NaN` (the ρ of §14.2's paper setting), which isn't valid JSON, so read it with a parser that accepts `NaN`, such as Python's `json`.
- **Figures:** the run's 13 figures in [`results/figures/colab/4,5,6/`](results/figures/colab/4,5,6/).
- **Settings:** neither file records them, so the settings below are read from the notebook's code.

**Data and approach.**

- **Data:** the first N images of the CIFAR-100 test set, in order (N = 200, 500 or 1,000). They are 32 × 32 photos from 100 classes, each enlarged to 224 × 224. The class labels aren't used. The first 200 are run C's images.
- **Embeddings:** each image goes once through I-JEPA ViT-H/14 (`facebook/ijepa_vith14_1k`). The 256 patch outputs are averaged into 1,280 numbers, then scaled to length 1.
- **No training.** I-JEPA is used as released and frozen (`model.eval()`, `torch.no_grad()`). The memory model has no learned weights: it is the paper's equation stepped forward in time, with its parameters set by hand or taken from §10's sweep.
- **Compute:** encoding ran on a Colab GPU (`Device: cuda`). It took 29.6 s for 200 images, 65.7 s for 500 and 130.8 s for 1,000.
- **Shared settings:** decay rates evenly spaced from 0.5 to 1.5; η = 0.8, β = 3, p = 0.3, seed 42; 3,000 Euler steps of h = 0.01; "alive" means above 0.001 at the last step.
- **ρ** is Spearman's, between decay rate and final activation. The notebook prints it negative (faster decay, lower activation); below it is given without the sign, as in §9 and §10.

Lines marked *worked out* come from the paper's equation summed over all memories (§9). They are not runs.

#### 14.1 New memories, test 3: δ/N with 100 + 100 images

§7 and §8 at run C's scale. The first 100 of run C's 200 images are stored at step 0 and the other 100 are added at step 1,000. The run then goes on to step 3,000, with γ = 0.05 and δ = 0.001 (§10's best setting). Four arms cross two choices:

- **Where the new memories start:** at 1, or at the old memories' mean at step 1,000.
- **Whether δ is scaled when they arrive.** In this notebook δ/N multiplies δ by N_old / N, so δ stays 0.001 until step 1,000 and is 0.0005 after it.

The seed is reset before each arm, so steps 0 to 999 are the same run in all four, and replay fires at the same steps throughout. "Old activation kept" is the old memories' summed activation at step 3,000 as a share of their sum at step 1,000, as the notebook computes it.

![The four arms](results/figures/colab/4,5,6/exp4a_forgetting_four_approaches.png)

| Arm (printed as) | Old activation kept | Old above 0.001 | New above 0.001 | Old mean at step 3,000 | New mean at step 3,000 |
|---|---|---|---|---|---|
| Start at 1 (`Original`) | 55.95% | 100 of 100 | 100 of 100 | 0.001109 | 0.001109 |
| Start at the mean (`Mean Init`) | 55.95% | 100 of 100 | 100 of 100 | 0.001109 | 0.001109 |
| δ/N (`δ/N Scaling`) | 60.96% | 100 of 100 | 100 of 100 | 0.001208 | 0.001208 |
| δ/N, start at the mean (`δ/N + Mean Init`) | 60.96% | 100 of 100 | 100 of 100 | 0.001208 | 0.001208 |

- **δ/N keeps 61.0% of the old activation, against 55.9% with fixed δ.** No memory, old or new, drops below 0.001 in any arm, and old and new end at the same mean.
- **Why, worked out.** With fixed δ, doubling N from 100 to 200 doubles δN from 0.1 to 0.2. δ/N keeps it at 0.1. The total settles near ηp / (mean α + δN), and both arms keep the same old sum at step 1,000. So the ratio of what they keep should be (1 + δN) / (1 + δN/2) = 1.2 / 1.1 = 1.0909. Measured: 60.96 / 55.95 = 1.0896.
- **The levels sit about 11% above that formula, as in §10:** 0.001109 against 0.001000 with fixed δ, and 0.001208 against 0.001091 with δ/N. The gain is their ratio, and that matches.
- **Where new memories start makes no difference 2,000 steps later.** The old mean at step 3,000 is the same in both fixed-δ arms to every digit the JSON saves. What they keep differs by 0.000006 percentage points (55.946630% against 55.946624%). §8 measured 250 steps after its injection, and there starting at the mean did matter (21.3% against 14.6%). The two tests use different images, N, δ and measuring times, so their percentages aren't comparable.
- **The same test at four sizes**, half old and half new, new memories starting at the mean:

  | N | Old + new | Kept, fixed δ | Kept, δ/N | Measured gain | Worked-out gain |
  |---|---|---|---|---|---|
  | 50 | 25 + 25 | 58.05% | 59.48% | 1.0248 | 1.0244 |
  | 100 | 50 + 50 | 57.35% | 60.08% | 1.0475 | 1.0476 |
  | 150 | 75 + 75 | 56.61% | 60.52% | 1.0691 | 1.0698 |
  | 200 | 100 + 100 | 55.95% | 60.96% | 1.0896 | 1.0909 |

  Fixed δ keeps less as N grows; δ/N keeps more. The measured gain matches (1 + δN) / (1 + δN/2) to within 0.12% at every size. Every old memory stays above 0.001.

![Old activation kept](results/figures/colab/4,5,6/exp4b_retention_comparison.png)

![Old memories before and after](results/figures/colab/4,5,6/exp4c_before_after_distribution.png)

![Kept against N](results/figures/colab/4,5,6/exp4d_delta_n_scaling_vs_N.png)

![Old and new levels against N](results/figures/colab/4,5,6/exp4e_old_new_equilibrium.png)

The notebook labels the means at step 3,000 "equilibria" in exp4e; they are the means at the last step.

- **Not shown:**
  - how much of the old memories' loss the new ones cause, since no arm leaves them out;
  - that δ/N keeps memories at larger N: at N = 1,000 it keeps none (§14.2);
  - that the counts are safe: the means sit 11% and 21% above the line, and §14.3 finds counts this close to it change with the solver's step;
  - anything statistical: one seed.

#### 14.2 Run C, test 3: 1,000 memories

The first 1,000 CIFAR-100 test images, encoded the same way as run C's 200 (which are the first 200 of them), with three settings:

| Setting | γ | δ | δN | Above 0.001 at step 3,000 | ρ | Highest activation (printed) |
|---|---|---|---|---|---|---|
| The paper's | 0.2 | 0.1 | 100 | 0 of 1,000 | not defined (`nan`) | 0.000000 |
| §10's best | 0.05 | 0.001 | 1 | 0 of 1,000 | 0.9744 | 0.000137 |
| δ/N from N = 200 | 0.05 | 0.001 × 200 / 1,000 = 0.0002 | 0.2 | 0 of 1,000 | 0.9744 | 0.000223 |

![1,000 memories, activation curves](results/figures/colab/4,5,6/exp5a_n1000_activation_curves.png)

- **None of the 1,000 stays above 0.001 with any setting.** With the paper's setting every memory ends at the same value (printed highest 0.000000), so ρ isn't defined and the notebook prints `nan`. With the other two, the order still follows decay rate.
- **The images are as alike as run C's.** The mean cosine similarity over all pairs of different images is 0.6812 for 200 images, 0.6862 for 500 and 0.6859 for 1,000.
- **Why, worked out.** Replay adds ηp = 0.24 to the total, and every memory shares it. The average per memory is ηp / (N (mean α + δN)):
  - At N = 1,000 that is 0.00024 each even with no inhibition (δ = 0), and 0.0002 with δ/N.
  - Setting it to 0.001 gives the most memories that fit on average: N (1 + δN) = 240. That is 44.2 with the paper's δ = 0.1, 200 with δ = 0.001, 200 with δN held at 0.2, and 240 with δ = 0.
  - For 1,000 memories to average 0.001, ηp would have to be about 101 with δ = 0.1, 2.0 with δ = 0.001, 1.2 with δN = 0.2, and 1.0 with δ = 0.
  - δ/N keeps inhibition per memory where it was at N = 200, but the replay budget doesn't grow with N.

![Survivors and ρ against N](results/figures/colab/4,5,6/exp5b_n_scaling_survivors_rho.png)

![Final activations at N = 1,000](results/figures/colab/4,5,6/exp5c_n1000_final_distribution.png)

![Cosine similarity and survival against N](results/figures/colab/4,5,6/exp5d_cosine_survival_vs_N.png)

exp5d also shows §10's setting at N = 500: 0% survive. That count is in this figure only; the JSON doesn't record it.

- **Not run:** a larger η or p at N = 1,000; any N between 500 and 1,000, or between 200 and 500; other seeds.

#### 14.3 Run C, test 4: Euler against RK45, and the step size

§10's best run (200 images, γ = 0.05, δ = 0.001) over the same 30 units of time, solved two ways:

- **Euler,** as in every other run in this repository (all their JSON files record h = 0.01), and also at h = 0.1, 0.05, 0.005 and 0.001. Each runs 30 / h steps with the floor at 0.
- **RK45,** SciPy's adaptive `solve_ivp` (rtol 1e-6, atol 1e-9, max_step 0.1), 111,422 function evaluations. Replay is drawn from NumPy's `RandomState(42 + int(t / 0.01))` and held for each 0.01 slot. That is a different random stream from Euler's `torch.rand`, so the two runs don't replay at the same moments.

| Solver | Steps | Above 0.001 | ρ | Highest activation (printed) |
|---|---|---|---|---|
| Euler, h = 0.1 | 300 | 200 | 0.9975 | 0.001446 |
| Euler, h = 0.05 | 600 | 200 | 0.9934 | 0.001304 |
| Euler, h = 0.01 | 3,000 | 200 | 0.9869 | 0.001182 |
| Euler, h = 0.005 | 6,000 | 200 | 0.9803 | 0.001170 |
| Euler, h = 0.001 | 30,000 | 79 | 0.9928 | 0.001055 |
| RK45, adaptive | 111,422 evaluations | 0 | 0.9925 | 0.000886 |

![Euler against RK45](results/figures/colab/4,5,6/exp6a_euler_vs_rk45_curves.png)

![Final activations, Euler against RK45](results/figures/colab/4,5,6/exp6b_euler_rk45_final_comparison.png)

![Difference over time](results/figures/colab/4,5,6/exp6c_trajectory_difference_over_time.png)

![Step-size sensitivity](results/figures/colab/4,5,6/exp6d_dt_sensitivity.png)

- **Euler at h = 0.01 repeats §10's cell exactly:** 200 of 200, ρ 0.9869, highest 0.001182.
- **The count depends on the solver:** 79 of 200 at h = 0.001, and 0 with RK45. The two solvers' final activations differ by 0.000278 (root mean square), at most 0.000298, about the same for every memory.
- **The order doesn't:** ρ is between 0.980 and 0.997 in every run.
- **Why:** §10 worked out that at δ = 0.001 the average memory sits right on the 0.001 line, 0.24 / (1 + 0.2) / 200 = 0.001. Euler's highest at h = 0.01 is 0.001182, so a shift of about 0.0003, the gap between the solvers, moves all 200 across the line together. Which count is right isn't settled, since the two solvers also drew replay differently.
- **Not run:** RK45 with Euler's replay draws; other seeds.

## Comparison with the paper

The paper's experiments (section 5.1) and this run share every parameter except the embeddings.

| | Paper, section 5 | This project |
|---|---|---|
| Embeddings | Random draws from a standard Gaussian | I-JEPA ViT-H/14 features of real photos, mean-pooled over patches |
| Dimension $d$ | 64 | 1,280 |
| Memories $N$ | 200 | 4 |
| Run length and seeds | 3,000 steps, averaged over 10 seeds | 500 steps, one seed (42) |
| Parameters | $\gamma = 0.2$, $\delta = 0.1$, $\beta = 3$, $h = 0.01$, $\alpha \sim U[0.5, 1.5]$, $S_t \sim \mathrm{Bernoulli}(p)$ | Same |
| Similarity graph | Cosine between independent random vectors: centred on 0, spread about $1/\sqrt{64} \approx 0.13$, so roughly half the edges are clipped to 0 | Cosine between image features, measured: every pair between 0.30 and 0.47, so no edge is zero (Results §4) |
| Regimes | Collapse, balanced and runaway (Figures 1 and 3) | The same three (Results §3) |
| Energy | Falls steadily with replay off (Figure 4) | With replay on, falls from about 3.13 to 0.015, then wobbles |

The paper names this gap itself, in section 6.6:

> "The experiments presented in this work focus on synthetic memory patterns. Applying the framework to realistic embeddings derived from language models or multimodal agents would provide a more direct evaluation of its practical relevance."

This run is a small first step at that: one image model, four photos, one seed.

**Boundedness check (paper section 3.2).**

- The proof shows a trajectory never leaves $\|a\| \le \max(\|a(0)\|,\ \eta/\lambda_{\min}(R))$, with $R = A + \gamma L + \delta\mathbf{1}\mathbf{1}^\top$.
- $L$ and $\mathbf{1}\mathbf{1}^\top$ are positive semidefinite, so $\lambda_{\min}(R) \ge \min_i \alpha_i = 0.875$. That gives a bound from the recorded decay rates alone, without knowing the graph.

| Regime | η | Bound on ‖a‖ | Largest ‖a‖ in the figure |
|---|---|---|---|
| Collapse | 0.05 | 2.00 | ≈ 2.0, at the start |
| Balanced | 2 | 2.29 | ≈ 2.0, at the start |
| Runaway | 10 | 11.43 | ≈ 6.1 |

Every run stays inside its bound. "Runaway" is replay-dominated but bounded, which is what section 3.2 says must happen whatever replay does.

## Observations and caveats

- **Winner-take-all at moderate replay.** In the single run (η·p = 0.24), three of four memories went to exactly 0, and the replay-tracking run shows replay's weight went entirely to the survivor (Results §4).
  - It is unknown whether the Balanced regime keeps several memories alive or just one, because the notebook did not print per-memory activations for the sweeps.
- **Retrieval reflects survival, not similarity.** Weighting by activation means a collapsed memory cannot be retrieved even by an exact-match query (see Results §2).
- **Why the person's replay score is the highest is still open.**
  - The replay-tracking run shows it had the highest pre-softmax score at every replay event.
  - Cosine similarity alone doesn't explain that: the French bulldog has the largest total similarity to the others (1.27, against the person's 1.22).
  - The score $s = X X^\top a$ uses raw, unnormalised embeddings, so it also depends on each embedding's length, and the lengths weren't printed.
- **$E$ only descends while replay is weak.** It plateaus in the single run and rises in the Runaway regime. That is expected, since replay is not part of $E$.
- **Small sample.** These are qualitative demonstrations of the regimes, not measurements: four images (ten in §6), one query, one seed.
- **The first attempt failed.** Notebook cell 0 used Wikimedia URLs without a User-Agent header. Every download failed, and the run stopped with `RuntimeError: stack expects a non-empty TensorList`. Cell 2 switched to Unsplash URLs and a browser User-Agent.
- **Cell 4 shows a stale figure.**
  - It ran at execution 9, before the successful run at execution 12. The `three_regimes.png` it re-displays came from an earlier failed run and has empty axes.
  - That image is left out of `results/`.

## Architecture

```text
+-- 1. ENCODE ------------------------------- memory_dynamics/encoder.py --+
|                                                                          |
| image URL --(requests)--> bytes --(Pillow)--> RGB image                  |
|                                                   |                      |
|    transformers: AutoProcessor + I-JEPA ViT-H/14  |                      |
|                                                   v                      |
|                                 1280-d embedding (mean over patches)     |
|                                                                          |
+---------------------------------------------------+----------------------+
                                                    |
    outputs/embeddings.pt <--(torch.save)-----------+
    (--embeddings loads it back and                 |
     skips the 2.5 GB model) ......................>|
                                                    v
+-- 2. MEMORY DYNAMICS ----------------------- memory_dynamics/memory.py --+
|                                                                          |
| store()          one memory per image: a_i = 1, decay rate alpha_i       |
|    |                                                                     |
|    v                                                                     |
| step() x 500     da/dt = - decay - diffusion - inhibition + replay       |
|    |                                                                     |
|    +--> retrieve()    score_i = cos(query, x_i) * a_i                    |
|    +--> energy()      E(a)                                               |
|                                                                          |
| randomness: NumPy RandomState(seed) -> decay rates, replay coin flip     |
|                                                                          |
+---------------------------------------------------+----------------------+
                                                    |
                                                    v
+-- 3. OUTPUTS ------------------------- plotting.py, run_experiments.py --+
|                                                                          |
| figures (matplotlib)                     metrics.json                    |
|                                                                          |
+--------------------------------------------------------------------------+
```

| Part | File | Libraries | Job |
|---|---|---|---|
| Encoder | [`memory_dynamics/encoder.py`](memory_dynamics/encoder.py) | requests, Pillow, transformers, torch | Image URL → 1280-d I-JEPA embedding |
| Memory | [`memory_dynamics/memory.py`](memory_dynamics/memory.py) | torch, NumPy | Stores embeddings; runs the equation, retrieval and energy |
| Plotting | [`memory_dynamics/plotting.py`](memory_dynamics/plotting.py) | matplotlib | Trajectory, energy, activation and regime figures |
| Runner | [`run_experiments.py`](run_experiments.py) | argparse, json + the above | Runs single run → sweep A → sweep B and writes `outputs/` |

## Repository layout

```
├── README.md
├── requirements.txt
├── run_experiments.py         # runs every experiment, writes outputs/
├── memory_dynamics/
│   ├── memory.py              # DynamicalMemory: the equation above
│   ├── encoder.py             # I-JEPA image -> 1280-d embedding
│   └── plotting.py            # figures
├── notebooks/
│   ├── metacognition.ipynb    # original Colab notebook, outputs intact
│   └── colab/                 # every later Colab run, as executed
│       ├── unnormalised/
│       │   └── metacognition_4_memories.ipynb   # run A again + replay tracking
│       ├── normalised/
│       │   ├── normalised_metacognition.ipynb   # raw vs normalised, 4 memories
│       │   ├── metacognition_10_mem.ipynb       # raw vs normalised, 10 memories
│       │   └── beyond_paper/
│       │       ├── 5_5_forgetting_test.ipynb    # 5 memories + 5 added at step 250
│       │       └── 5_5forgetting_test_fix.ipynb # the same, three ways to add them
│       ├── paper/
│       │   ├── paper_scale_real_jepa.ipynb      # run C, test 1: N = 200, T = 3,000
│       │   └── paper_scale_tuned.ipynb          # run C, test 2: γ and δ sweep
│       ├── baysian approach/
│       │   ├── baysian_4_mem.ipynb              # confidence, test 1: Bayes' rule, 4 photos
│       │   ├── baysian_200_mem.ipynb            # confidence, test 2: Bayes' rule, 200 images
│       │   └── baysian 200 fixed.ipynb          # confidence, test 3: relative evidence
│       ├── 4,5,6/
│       │   └── 4,5,6.ipynb                      # δ/N with 100 + 100, N = 1,000, Euler vs RK45 (saved without output)
│       ├── _facebook_ijepa_vith14_1k.ipynb      # I-JEPA encoder check
│       └── facebook_vjepa2_vitl_fpc64_256.ipynb # V-JEPA 2 trial, not used
├── results/                   # recorded output of every run used
│   ├── figures/                # laid out like notebooks/
│   │   ├── metacognition/        # from notebooks/metacognition.ipynb
│   │   │   ├── dynamics_demo.png
│   │   │   ├── three_regimes_sweep_a.png
│   │   │   └── three_regimes_sweep_b.png
│   │   └── colab/
│   │       ├── unnormalised/
│   │       │   └── softmax_results.png          # replay tracking
│   │       ├── normalised/
│   │       │   ├── normalised.png               # raw vs normalised, 4 memories
│   │       │   ├── normalised_10_memories.png   # raw vs normalised, 10 memories
│   │       │   └── beyond_paper/
│   │       │       ├── forgetting_5_plus_5.png  # forgetting test
│   │       │       └── forgetting_fixes.png     # the same, three ways
│   │       ├── paper/
│   │       │   ├── paper_scale.png              # run C, test 1
│   │       │   ├── paper_tuned_sweep.png        # run C, test 2
│   │       │   └── paper_tuned_comparison.png   # run C, test 2
│   │       ├── baysian/
│   │       │   ├── baysian 4 mem.png            # confidence, test 1
│   │       │   ├── baysian 200 mem.png          # confidence, test 2
│   │       │   └── baysian 200 fixed.png        # confidence, test 3
│   │       └── 4,5,6/                           # 13 figures: exp4a–e (δ/N), exp5a–d (N = 1,000), exp6a–d (RK45)
│   ├── metrics.json
│   ├── notebook_output.txt    # printed output, verbatim
│   ├── replay_tracking.json   # numbers from the replay-tracking run
│   ├── replay_tracking_output.txt  # its printed output, verbatim
│   ├── normalised_replay.json # numbers from the 4-memory raw vs normalised run
│   ├── normalised_output.txt  # its printed output, verbatim
│   ├── normalised_10_memories.json         # numbers from the 10-memory run
│   ├── normalised_10_memories_output.txt   # its printed output, verbatim
│   ├── forgetting_5_plus_5.json            # numbers from the forgetting test
│   ├── forgetting_5_plus_5_output.txt      # its printed output, verbatim
│   ├── forgetting_fixes.json               # numbers from the three-way test
│   ├── forgetting_fixes_output.txt         # its printed output, verbatim
│   ├── paper_scale.json                    # numbers from run C
│   ├── paper_scale_output.txt              # its printed output, verbatim
│   ├── paper_tuned.json                    # numbers from run C's sweep
│   ├── paper_tuned_output.txt              # its printed output, verbatim
│   ├── bayesian_4_memories.json            # numbers from confidence, test 1
│   ├── bayesian_4_memories_output.txt      # its printed output, verbatim
│   ├── bayesian_200.json                   # numbers from confidence, test 2
│   ├── bayesian_200_output.txt             # its printed output, verbatim
│   ├── bayesian_200_fixed.json             # numbers from confidence, test 3
│   ├── bayesian_200_fixed_output.txt       # its printed output, verbatim
│   ├── experiments_4_5_6_results.json      # numbers from the 4,5,6 notebook (contains NaN)
│   └── experiments_4_5_6_output.txt        # its printed output, verbatim
├── web/                       # website: Vite + React + TypeScript
│   ├── src/                   # pages, components, styles
│   └── public/memories/       # thumbnails of the photos
└── vercel.json                # tells Vercel to build web/
```

## Colab notebooks

Every run was executed in Google Colab. The notebooks are kept with their code and outputs exactly as they ran, so GitHub shows each one with its printed output and figures. The one exception is `4,5,6.ipynb`, which was saved without its output; its printed output and figures are in `results/` (§14).

| Notebook | What it runs | Used in |
|---|---|---|
| [`notebooks/metacognition.ipynb`](notebooks/metacognition.ipynb) | The original run: single run, retrieval, regime sweeps | Results §1–3 |
| [`notebooks/colab/unnormalised/metacognition_4_memories.ipynb`](notebooks/colab/unnormalised/metacognition_4_memories.ipynb) | The original runs again, then replay tracking (cell headed `TRUE RUN 1 REPRODUCTION WITH F(a) TRACKING`). Two exploratory cells before it use other settings and aren't used | Results §4 |
| [`notebooks/colab/normalised/normalised_metacognition.ipynb`](notebooks/colab/normalised/normalised_metacognition.ipynb) | Raw vs normalised replay, 4 memories | Results §5 |
| [`notebooks/colab/normalised/metacognition_10_mem.ipynb`](notebooks/colab/normalised/metacognition_10_mem.ipynb) | Raw vs normalised replay, 10 memories | Results §6 |
| [`notebooks/colab/normalised/beyond_paper/5_5_forgetting_test.ipynb`](notebooks/colab/normalised/beyond_paper/5_5_forgetting_test.ipynb) | Beyond the paper: five memories at step 0, five more added at step 250, normalised replay | Results §7 |
| [`notebooks/colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb`](notebooks/colab/normalised/beyond_paper/5_5forgetting_test_fix.ipynb) | Beyond the paper: the same test run three ways (new memories start at 1, at the mean, or warm up) | Results §8 |
| [`notebooks/colab/paper/paper_scale_real_jepa.ipynb`](notebooks/colab/paper/paper_scale_real_jepa.ipynb) | Run C: the paper's N = 200 and T = 3,000 with normalised replay, on 200 CIFAR-100 images | Results §9 |
| [`notebooks/colab/paper/paper_scale_tuned.ipynb`](notebooks/colab/paper/paper_scale_tuned.ipynb) | Run C, test 2: the same run over five values of γ and five of δ | Results §10 |
| [`notebooks/colab/baysian approach/baysian_4_mem.ipynb`](notebooks/colab/baysian%20approach/baysian_4_mem.ipynb) | Bayesian confidence, test 1: the four photos, standard against a confidence per memory updated by Bayes' rule | Results §11 |
| [`notebooks/colab/baysian approach/baysian_200_mem.ipynb`](notebooks/colab/baysian%20approach/baysian_200_mem.ipynb) | Bayesian confidence, test 2: the same rule on run C's 200 images, γ = 0.05, δ = 0.001 | Results §12 |
| [`notebooks/colab/baysian approach/baysian 200 fixed.ipynb`](notebooks/colab/baysian%20approach/baysian%20200%20fixed.ipynb) | Bayesian confidence, test 3: confidence from evidence relative to the average replay | Results §13 |
| [`notebooks/colab/4,5,6/4,5,6.ipynb`](notebooks/colab/4,5,6/4,5,6.ipynb) | Three tests: δ/N with 100 + 100 CIFAR-100 images, 1,000 memories, and Euler against RK45 with five step sizes. Saved without its output | Results §14 |
| [`notebooks/colab/_facebook_ijepa_vith14_1k.ipynb`](notebooks/colab/_facebook_ijepa_vith14_1k.ipynb) | Encoder check: cosine similarity of a dog photo with a cat (0.3244) and with another dog (0.3804) | Not used |
| [`notebooks/colab/facebook_vjepa2_vitl_fpc64_256.ipynb`](notebooks/colab/facebook_vjepa2_vitl_fpc64_256.ipynb) | V-JEPA 2 video trial: gets an embedding of shape [1, 8192, 1024], then the classification step stops with `OSError` because the model id `facebook/vjepa2-vitl-fpc64-256-ssv2` isn't on Hugging Face | Not used |

## Reproducing

```bash
pip install -r requirements.txt
python run_experiments.py
```

The first run downloads the I-JEPA ViT-H/14 checkpoint (about 2.5 GB) and the four images. It saves the embeddings to `outputs/embeddings.pt`. To re-run only the dynamics without loading the model:

```bash
python run_experiments.py --embeddings outputs/embeddings.pt
```

Other flags:

- `--seed`: default 42
- `--steps`: default 500
- `--out`: default `outputs/`

**What the script reproduces.**

- It runs the notebook's cells 2 → 3 → 5 in that order, on one random stream seeded with 42. That is also the order the notebook ran them (executions 12, 13 and 14).
- The dynamics code matches the notebook's class exactly. This was checked by running both on the same embeddings and comparing every final activation, energy, retrieval score and sweep result.
- Given the same embeddings, the script reproduces the single run and both plotted sweeps.

**What it does not reproduce.**

- Sweep B's printed numbers came from the notebook's extra re-run, so they will not match.
- Embeddings computed on other hardware or library versions can differ in the last few digits. Winner-take-all dynamics can amplify that.

## Website

[`web/`](web/) is the website for everything above. The overview page shows what stays the same in every run: the model, the memories, the architecture and the paper's setup. A research-journey section tells the runs as eleven steps (what was tried, what happened, why) in a pinned scroll, with a summary table after it. Its hero is titled *13 Experiments That Break (and Fix) a Memory Dynamics Model*, after the 13 tests the site shows. Under the title it quotes the two of the paper's four limitations (§6.6) that these runs take up: synthetic patterns, addressed for one image model, and a static similarity structure, partly addressed because the graph grows when new memories arrive. Then come the findings in brief (three failures, two fixes, what goes beyond the paper and what is still open, each linking to its run) and, under the heading *Experiment Log*, five cards. The first section after the hero, *Data and approach*, lists every image set (the Unsplash photos and the first 200, 500 and 1,000 CIFAR-100 test images) with the runs that use it, and how every run works: a frozen I-JEPA, no training, Euler steps, seed 42. The five cards are: unnormalised replay, normalised replay, the paper's scale (which opens four test cards), new memories added mid-run (which opens three), and Bayesian confidence (which opens three), and each opens a page with that run's explanation and every recorded result. The pages for §14's tests also say what data was used and how: CIFAR-100 test images, a frozen I-JEPA, and no training. Numbers worked out from the equation rather than run are labelled as such. The normalised-replay page has two experiment cards: 4 memories and 10 memories. Every page links the Colab notebook its numbers come from.

- **No copied numbers.** It imports the JSON files, printed output and Colab figures straight from `results/`, so the pages always show the recorded runs. Settings the files don't record are read from the notebooks' code.
- **Built with** Vite, React and TypeScript. The charts are hand-written SVG and the maths uses KaTeX. There are no other runtime dependencies.

Run it locally:

```bash
cd web
npm install
npm run dev        # http://localhost:5173
npm run build      # type-checks, then writes web/dist
```

Deploy it on Vercel:

1. Import this repository at vercel.com/new.
2. Keep the defaults. The root `vercel.json` already sets the install command, the build command and the `web/dist` output.

## References

- Ghosh, Jaiswal, Gupta. *The Dynamics of Memory: Replay, Diffusion, and Attractor Formation.* MetaCognition Labs.
- Assran et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.* CVPR 2023. Model: [`facebook/ijepa_vith14_1k`](https://huggingface.co/facebook/ijepa_vith14_1k).
