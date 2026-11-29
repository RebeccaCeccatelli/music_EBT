# Publication plan

_Written 2026-11-24, after Alexi Gladstone (EBT paper author) asked about measuring
generalization. Deadlines are **typical windows from past years**. Check each
2027 call for papers before relying on them. Decide after the call with Alexi
(Wednesday 2026-12-02)._

## Where the work stands
**Strengths:**
- First EBT for symbolic music.
- Fair comparison with the autoregressive (AR) baselines (same recipe, step-matched).
- λ tuned on separate prompts.
- Paired tests with Holm correction.
- Quality metrics paired with control accuracy.
- Explains why steering fails: off the trained path, narrow λ window, flattening.
- Listening study (n=66), public demo, released GigaMIDI Anticipation pipeline.

**Weaknesses reviewers will raise:**
- No clear win: REMI ties PPLM at ~6× compute; Anticipation behind; unguided quality slightly lowest.
- 10–36× training cost.
- One size, one seed, System 1 recipe only.
- Composition not really tested (energies never summed on the same tokens).
- Survey recruited by convenience.

**Framing that works:** "the first EBT for music, a fair comparison, and why
energy-based steering behaves as it does". Not "EBTs beat AR models".

## Venues
| Field | Top tier | Also good |
|---|---|---|
| Music AI / MIR | **ISMIR** (deadline ~early–mid Apr, decision ~Jun/Jul) | TISMIR (journal, rolling), SMC (~Feb–Mar), AIMC (~spring) |
| Machine learning | **NeurIPS** (~mid May, decision ~late Sep), **ICML** (~late Jan), **ICLR** (~late Sep/Oct) | TMLR (rolling; judges correctness, not state-of-the-art), workshops |
| Audio | ICASSP (~Sep; 2027 passed) | WASPAA |
| General AI / multimedia | AAAI, IJCAI, ACM MM | |

- **Workshops** (ICLR ~Feb, ICML ~May, NeurIPS ~late Aug): short (often 4 pages), lighter review, usually **non-archival**, meaning not a formal publication, so the work can still go to a conference later. Archival workshops count as publications and block resubmission of the same paper. Each call says which kind it is. List workshop papers separately on a CV.
- **arXiv** is allowed at any time by almost all venues.
- **Dual submission:** the same or a substantially similar paper can't be under review at two archival venues at once. ISMIR (Apr → Jul) and NeurIPS (May → Sep) overlap, so one paper can't go to both in the same year.

## Options
**A: two different papers (preferred if generalization works).**

| | Paper 1: ISMIR 2027 | Paper 2: ML venue (NeurIPS 2027 or ICLR 2028) |
|---|---|---|
| Question | Can energy-based steering control music, and at what cost? | Do EBTs generalize better to unfamiliar music, and does thinking longer help there? |
| Content | Steering vs PPLM / tilt / best-of-N, quality, listening study, failure analysis | Context-matched loss + K-steps / self-verification on unfamiliar data, EBT vs AR models; optionally a System 2 Tonic |
| Status | Results exist (thesis); mostly rewriting and shortening | Needs the generalization experiment |

Shared setup is described briefly in Paper 2, which cites Paper 1. The two papers need different main results.

**B: one paper, submitted in turn.**
- Either ISMIR (Apr), then if rejected ICLR (~Sep/Oct) or TMLR.
- Or NeurIPS (May), then if rejected the next ISMIR or TISMIR.

**C: workshop + full paper.** A short non-archival workshop version (+ arXiv), then the full paper at ISMIR or an ML venue.

**If generalization doesn't pan out:** B (ISMIR first, then TMLR or ICLR).

## Material density (assessed 2026-11-24)
- **Paper 1 is on the high end:** a thesis's worth of material for ~6 ISMIR pages. The challenge is selection.
  - **Core:** REMI single-attribute control vs baselines, quality cost, failure analysis, listening study.
  - **Shorten or move to supplementary:** Anticipation results, combined control, corpus statistics.
  - **Move to Paper 2:** thinking longer / self-verification.
- **Paper 2 is on the low end:** today it has only the in-distribution thinking-longer null result. What fills it:
  1. Several unfamiliar test sets with graded shift (GigaMIDI no-drums / drums-only, Lakh, a piano set, a pop set), to test the EBT paper's roughly linear trend.
  2. Thinking longer + self-verification, moved over from Paper 1, as the in-distribution baseline.
  3. Steering accuracy and quality vs corpus density.
  4. A memorization check.
  5. A System 2 Tonic: the expensive part, and what brings it to main-track density.

  With items 1–4 (evaluation only), Paper 2 is a workshop or TMLR paper, or borderline main track. Item 5 makes it main-track.

## From the thesis alone (no new experiments)
The thesis gives **one full paper plus one small companion**, not two full papers.
- **Considered split: "Tonic as a music model" (modeling) vs "energy-based steering" (control).** The modeling half is weak alone:
  - REMI ≈ AR models, Anticipation behind;
  - 10–36× training cost;
  - thinking longer doesn't help.

  Reviewers would see no contribution. The steering paper also has to describe the model anyway, so the two would overlap heavily.
- **Considered: the Anticipation GigaMIDI pipeline as a resource paper.** Too small; MIDI-LLM already uses AMT tokens on GigaMIDI.
- **Feasible companions:**
  - **Negative-results workshop:** NeurIPS "I Can't Believe It's Not Better" (ICBINB) or similar, with modeling + thinking-longer nulls + why System 1 EBTs don't benefit. This paper needs to differ clearly from Paper 1's main result; workshops are usually non-archival.
  - **ISMIR Late-Breaking/Demo:** Tonic demo + showcase + survey site.

## The generalization experiment
Evaluation only, on existing checkpoints:
1. **Unfamiliar test sets:** GigaMIDI's unused `no-drums` / `drums-only` parts, or Lakh with songs that overlap GigaMIDI removed.
2. **Metrics:** context-matched loss for Tonic vs Llama / GPT-2 (same recipe); K-steps and self-verification sweep on the same data. Does the EBT lose less, and does thinking longer start to help? (The EBT paper's gains grow roughly linearly with distribution shift: Fig. 7, §4.1.3.)
3. **Optional:** a memorization check (Yin et al. 2022 originality report, SSIMuse) against the training set.
4. **Optional:** steering accuracy and quality vs corpus density at each target.
5. **Check:** whether GigaMIDI has duplicates across train/val/test (a Lakh de-duplication paper, arXiv 2509.16662, shows these inflate cross-entropy).

Related literature: see diary 2026-11-24.

## Beyond music: does energy-based steering matter elsewhere? (2026-11-28)
For a Discussion paragraph or for positioning Paper 2. No new experiments. Citations are from memory: check them before use.

**Images: mostly solved.** Gradient guidance during iterative refinement *is* the main control method in diffusion: classifier guidance (Dhariwal & Nichol 2021), classifier-free guidance (Ho & Salimans 2022), Universal Guidance (Bansal et al. 2023). Sliders exist: GAN latent directions (InterFaceGAN, GANSpace), Concept Sliders (Gandikota et al. 2023). A new steering method for images would hardly stand out.

**Text: cheaper methods win for style attributes.** For formality, sentiment, tone:
- prompting a strong LLM works fairly well (not precisely);
- activation steering gives a cheap knob (ActAdd, RepE, CAA; SAE feature clamping);
- fine-tuning / attribute conditioning covers the rest (SteerLM, LoRA scaling, Rewarded Soups).

Gradient decoding (PPLM, FUDGE) is mostly abandoned: slow, hurts fluency. Our own result agrees: a tie with PPLM at ~6× compute.

**Where it is still interesting:**
1. **Iterative generators over discrete data.** Diffusion LMs (LLaDA, Mercury, Gemini Diffusion) are growing, and guiding them is open. EBTs are in the same family. Our findings carry over: soft-input probes (≈ noise-conditioned classifiers in diffusion), flattening toward uniform (≈ high-guidance-scale artifacts), the narrow λ window.
2. **Hitting a measurable target, not just a strength.** Most knobs (α, guidance scale) mean "push harder", not "reach value X". Tonic regresses to a target. This matters where the attribute can be computed from the output: molecules/proteins (active field), code (tests), exact text length or reading level.
3. **Combining constraints**, especially conflicting ones (see below).
4. **Energy as a built-in verifier:** the same energy that steers can rank outputs and flag implausible regions (links to test-time compute / verifier work).

**The most portable contribution is the failure analysis** (off the trained path, narrow window, flattening). It also suggests a cheap check for other domains: does a "control" gain just move the attribute toward its random / high-entropy value?

### Existing techniques for combining constraints
**Hard constraints are largely solved:** grammar/format-constrained decoding (JSON, regex), constrained beam search and NeuroLogic decoding (Lu et al. 2021) for required words.

**Soft constraints (attributes):**
- **Sum of energies / scores (product of experts):**
  - images: Composable Diffusion (Liu et al. 2022; AND and NOT by adding and subtracting scores), compositional EBMs (Du et al. 2020);
  - text: COLD decoding (Qin et al. 2022; Langevin on soft logits with summed fluency + keyword + coherence energies, the closest to Tonic), Mix and Match (Mireshghallah et al. 2022; summed expert energies, MCMC over a masked LM).
- **Naive score summation is not the product distribution.** Du et al. 2023 ("Reduce, Reuse, Recycle") show composed diffusion needs MCMC correction steps. Tonic already samples with MCMC, so it is the principled case.
- **Learned weights instead of hand-tuned λ:** MuCoCO / MuCoLa (Kumar et al. 2021, 2022) treat each constraint as a threshold with a Lagrange multiplier, so weights adapt per sample. A plausible fix for our narrow-λ problem (future work only).
- **Target distributions, not samples:** GDC (Khalifa et al. 2021) fits an energy-based model whose *expected* attribute matches a target (e.g. 50% of outputs with property X). This is the calibrated-target idea at the level of the whole output distribution.
- **Multi-attribute conditioning / multi-objective RL:** SteerLM, Rewarded Soups (interpolate per-reward models), multi-objective DPO.
- **Activation steering vectors combine poorly:** adding several vectors interferes, and strengths need retuning per combination.

**What's still open:** conflicting constraints on the same tokens, reliable weights without per-combination tuning, and checking how close the result gets to each target. Our combined-control result (joint ≈ product of single accuracies, best-of-N much worse) fits the product-of-experts story, but we never summed conflicting energies on the same tokens. That would be the real test.

## Notes
- Review is double-blind, so ETH/MIT affiliation doesn't help acceptance. In ML groups, big-three papers are what count most.
- Which route to take depends on the career goal: an ML PhD favours trying Paper 2 at a big-three venue; for music AI, ISMIR alone is a very good outcome.
- Alexi as a coauthor would strengthen Paper 2 most.
