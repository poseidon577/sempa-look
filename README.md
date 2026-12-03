# sempa-look: reproducing SemPA-Look, and making it work on real channels

**Semester project, Autumn 2026.** An independent, test-backed reproduction of the IEEE Transactions on Communications paper *Low-Complexity Semantic Packet Aggregation for Token Communication via Lookahead Search* (Lee, Park, Choi, Park, 2026), a review of where its claims are weaker than stated, and a new channel-aware method (**CASA**) for channels whose packet losses come in bursts.

## TL;DR

We rebuilt the paper from its text alone (no code was released), with the paper's encoder (`all-mpnet-base-v2`), exact ATS over all 2^N loss patterns and the paper's BPSK/AWGN channel. **Most of about 70 compared numbers land within 1–2 % of the paper** (for example Table V: 0.6316 / 0.8778 / 0.9705 against the paper's 0.6206 / 0.8716 / 0.9696). **Three results do not reproduce**, and they are the ones behind the paper's largest headline gains: with our baseline, SemPA-Look's gain over Random PA at 6 dB is +5.8 %, not +14.3 %. The paper assumes every packet is lost independently. On bursty and fading channels at the same average loss rate, **SemPA-Look keeps as little as 1 % of the attainable gain. Our method CASA keeps 85–92 % on every channel tested** and beats SemPA-Look by up to +0.040 ATS (+8.1 %), with every 95 % confidence interval above zero. A workshop paper draft on CASA is written ([PR #12](https://github.com/poseidon577/sempa-look/pull/12), in review).

## Contents

1. [The problem and the paper](#1-the-problem-and-the-paper)
2. [Semester timeline](#2-semester-timeline)
3. [Reproduction: our numbers against the paper's](#3-reproduction-our-numbers-against-the-papers)
4. [Where the paper's claims are weaker than stated](#4-where-the-papers-claims-are-weaker-than-stated)
5. [New work: CASA, channel-aware aggregation](#5-new-work-casa-channel-aware-aggregation)
6. [How we kept it honest](#6-how-we-kept-it-honest)
7. [How to reproduce](#7-how-to-reproduce)
8. [Next steps](#8-next-steps)
9. [Repository map and further reading](#9-repository-map-and-further-reading)

---

## 1. The problem and the paper

**Token communication** sends a message as tokens (words or subwords) instead of bits, and the receiver rebuilds the meaning from whatever tokens arrive. Tokens are grouped into packets, and packets get lost. So the question is:

> How should a message's tokens be grouped into packets so that the meaning survives best when some packets are lost?

A message of K tokens is cut into N = K/M groups of M tokens, one group per packet. Quality is measured by **ATS** (average token similarity): the expected cosine similarity, under a sentence encoder, between the original message and what survives, averaged over every loss pattern. Trying every grouping (Full Search) is exact but explodes combinatorially.

**The paper's answer, SemPA-Look**, builds the groups one at a time, scores candidates with a cheap surrogate (residual semantic score, RSS) and looks k steps ahead. The paper reports near-Full-Search quality at a small fraction of the cost, and large gains over random grouping (Random PA): +14.3 % ATS in Fig. 6a and +18.5 % in Table II.

**What this project set out to do**, in order: reproduce the paper faithfully, find where it breaks, then extend it.

---

## 2. Semester timeline

| When (2026) | Stage | What it delivered | Where |
|---|---|---|---|
| Sep 13–14 | **Stages 0–1: foundation** | Package layout, data structures, partition enumeration, packet reconstruction, cached and batched sentence encoder, ATS and WTS metrics | `src/sempalab/` |
| Sep 14–18 | **Stage 2: algorithms** | Full Search, Random PA, no packetization, greedy TSS / RSS, SemPA-Look, genetic algorithm | `src/sempalab/algorithms/` |
| Oct 22 | **Stage 2 acceptance gate** | 100 COCO captions, K=8, M=4: SemPA-Look within **0.24 / 0.65 / 0.98 %** of Full Search at p = 0.1 / 0.3 / 0.5 (target 3 %), with 20 encoder calls against 140 | PRs #1, #4, #5 |
| Oct 22 | **Stage 3: communication system** | BPSK, AWGN, hard decisions, packet-error model checked against Monte-Carlo simulation, batch aggregation, YAML experiment runner | PR #2 |
| Oct 22 | **Stage 4: paper reproduction** | MS-COCO and WikiHow, MPNet, Figs. 6–13 and Tables II, III, V; first CI workflow | PR #6 |
| Oct 22–23 | **Limitations review** + subword reproduction | Where the paper's claims are weaker than stated, ranked novelty directions | PR #7, [docs/limitations.md](docs/limitations.md) |
| Oct 23 | **Extension: CASA** | Channel-aware aggregation for bursty and fading channels | PR #8, [docs/channel_aware.md](docs/channel_aware.md) |
| Nov 13–14 | **Stronger baselines** | SemPA-GBeam and MCTS-UCT; interleaver-seeded swap search; interleaver depth sweep with delay accounting; WikiHow K = 48 and 60 | PRs #9, #10 |
| Nov 20 | **Repository cleanup** | Summary, Makefile, related-work map, documentation consistency tests | PR #11 |
| Nov 21 | **Workshop paper (in review)** | Novelty check, estimated channel law, BERTScore, 60 messages at K = 48 and 60, 11-page draft | [PR #12](https://github.com/poseidon577/sempa-look/pull/12) |

---

## 3. Reproduction: our numbers against the paper's

Every number here uses the paper's encoder (`all-mpnet-base-v2`), exact ATS over all 2^N erasure patterns, the paper's WTS, and uncoded BPSK/AWGN with 300-bit packets. The 100-message COCO and WikiHow evaluation sets are frozen in `results/stage4/eval_sets/`. All about 70 compared numbers: [docs/reproduction_table.md](docs/reproduction_table.md).

### What matches (within about 1–2 %)

| Result | Paper | Ours |
| --- | --- | --- |
| Fig. 7a: SemPA-Look ATS vs M = 1, 2, 3, 4, 6, 12 (K=12, 7 dB) | 0.879, 0.886, 0.885, 0.883, 0.871, 0.793 | 0.880, 0.885, 0.885, 0.881, 0.871, 0.793 |
| Fig. 6a: SemPA-Look vs Full Search (K=8, M=4, 6 dB) | −1.79 % | −2.03 % |
| Fig. 6a: SemPA-Look vs no packetization (6 dB) | +24.0 % | +22.2 % |
| Fig. 6a: SemPA-GBeam vs Full Search (6 dB) | −0.15 % (derived) | −0.15 % |
| Fig. 10a: SemPA-Look ATS, lookahead k = 0 → 5 (K=24, M=4, 7 dB) | 0.8649 → 0.8777 | 0.8658 → 0.8766 |
| Fig. 11a: ATS at P=130, SemPA-Look / GA | 0.8814 / 0.8863 | 0.8828 / 0.8871 |
| Table V: SemPA-Look ATS at 6 / 7 / 8 dB (K=24, M=6) | 0.6206 / 0.8716 / 0.9696 | 0.6316 / 0.8778 / 0.9705 |
| Table III: GA encoder calls | 3,200 | 3,200 |
| Fig. 11a (subword): ATS at P=130, SemPA-Look / GA | 0.8772 / 0.8830 | 0.8772 / 0.8828 |

Solid lines are ours; dashed lines with hollow markers are read off the paper's figures.

![Fig. 6: ATS vs SNR and WTS vs lost subpackets, ours against the paper](results/stage4/figures/fig6_ats_wts.png)

![Fig. 8: ATS vs M](results/stage4/figures/fig8_ats_vs_M.png)

![Fig. 11: ATS vs population size P](results/stage4/figures/fig11_P.png)

### What does not match, stated plainly

Three results stay unexplained after the checks in [docs/reproduction.md](docs/reproduction.md#gaps-we-could-not-close):

1. **Random PA at 6 dB.** The paper's Random PA is much weaker than ours at 6 dB only (Table II: paper 0.5417, ours 0.619); at 4, 7 and 8 dB it matches. Full Search, GA and SemPA-Look all match at 6 dB, so the gap sits in the baseline. It alone explains the headline gains: +14.3 % (Fig. 6a) and +18.5 % (Table II) in the paper, +5.8 % and +2.4 % for us. For N = 2 the paper's own 6 dB and 8 dB Random PA points are algebraically inconsistent with each other, while its SemPA-Look points are consistent.
2. **Fig. 3, TSS vs RSS greedy.** The paper separates the two greedy variants and Random PA. Ours overlap within 0.005 ATS. The paper does not give K or M for this figure.
3. **Fig. 13, fixed N.** The paper has N=2 above N=4 at large K. Ours has N=4 at or above N=2 from K=20 on, which is also what the paper's own subword Fig. 13b shows.

Two smaller differences: SemPA-Look's gain over MCTS (Table II) matches only in sign (+0.27 %, CI includes 0, against +2.93 %), and SemPA-Look's encoder count in Table III is 190 measured against the paper's 250 closed form.

**Not attempted:** the DeepSC / UTF-8 / Huffman baselines (Table IV), the Fig. 4 sampling ablations, image-generation metrics (Figs. 14, 15), LLM post-correction and channel coding (Fig. 18). See [docs/assumptions.md](docs/assumptions.md#not-reproduced), which also lists every interpretation we had to make where the paper is silent.

---

## 4. Where the paper's claims are weaker than stated

A structured review of the paper ([docs/limitations.md](docs/limitations.md)) found five classes of limitation. The three that shaped the rest of the semester:

* **The gains are real but small, and concentrated at one SNR.** With paired 95 % CIs on our reproduction (COCO K=8, M=4), SemPA-Look beats Random PA by **+5.81 %** at 6 dB, **+2.55 %** at 7 dB and **+0.72 %** at 8 dB, against the paper's headline +14.3 %.
* **The channel is memoryless.** The objective assumes every packet is lost independently with the same probability. Spreading important tokens across packets helps only because packets fail independently; under bursts or fading, a message's packets fail together. **This became the novelty direction.**
* **Optimised and graded by the same encoder.** The same MPNet drives the search and scores the result, so the gains are partly circular. We therefore re-score every new result with other metrics (section 5).

It also lists internal contradictions in the paper (for example Table IV and Table V report 0.9802 and 0.9696 for the same setting) and speed-up claims that range from "up to 40×" to "five orders of magnitude" for the same comparison.

---

## 5. New work: CASA, channel-aware aggregation

### The idea

On a channel with memory (Gilbert–Elliott bursts, or correlated Rayleigh fading), two things change. Which tokens share a packet still matters, but now **which packet each group rides in** matters too, because neighbouring packets tend to fail together. CASA:

1. fits a cheap pairwise surrogate of semantic similarity on token subsets drawn from **the channel's own loss law**;
2. turns expected similarity under that law into a closed-form quadratic assignment problem over groups and packet slots;
3. searches it with swaps and checks the best few candidates exactly.

All channels are compared at the **same average packet error rate p**, so any difference is due to memory alone.

### Headline result (COCO K=12, MPNet, 100 messages)

| Method | Share of the best achievable gain over Random PA (p = 0.2–0.6) |
|---|---|
| SemPA-Look (the paper) | 1–47 %, falling as channel memory grows |
| Full Search assuming independent losses | 32–100 % |
| Swap local search + channel-aware slot order | 59–76 % |
| Interleaver-seeded swap search + slot order | 59–76 % |
| **CASA (ours)** | **85–92 % on every channel** |

At N = 6 on a Gilbert–Elliott channel with correlation ρ = 0.6, SemPA-Look keeps 8 % of the attainable gain, against 36 % under independent losses. CASA beats SemPA-Look by up to **+0.040 ATS (+8.1 %)**, every 95 % CI above zero. Source: [docs/channel_aware.md](docs/channel_aware.md), tables in [docs/channel_aware_tables.md](docs/channel_aware_tables.md).

![CASA vs baselines: ATS gain over Random PA, three channels](results/channel/figures/coco_k12_N6_gain_vs_p.png)

The black dashed line is the exhaustive channel-aware oracle; CASA (orange) tracks it on all three channels, while SemPA-Look (blue) collapses as soon as the channel has memory.

### Robustness checks

| Check | Result | Status |
|---|---|---|
| **Different encoder** (scores re-computed with MiniLM and BGE-small) | CASA's gain over SemPA-Look stays positive with CIs above zero: +0.0388 (MPNet), +0.0264 (MiniLM), +0.0148 (BGE-small) at N=6, ρ=0.6, p=0.5 | Merged (PR #8) |
| **Longer messages** (WikiHow K = 24, 48, 60) | At K = 48 and 60, CASA beats SemPA-Look by +0.06 to +0.08 ATS at p = 0.5 and needs 2.4–3.3× fewer encoder calls than swap search | Merged (PR #10) |
| **Stronger blind baseline** (swap search seeded from an interleaver) | Within 0.002 ATS of random-start swap search; does not close the gap | Merged (PR #10) |
| **Packet interleaving** (the classical fix, costs delay) | SemPA-Look needs a 1.5–2.3× deeper interleaver to match CASA; the best blind search with slot order needs 1.1–1.45× | Merged (PR #10) |
| **Estimated channel law** (CASA designed from observed packets, not the true law) | A Gilbert model fitted to 100 packets stays within 0.001 ATS of the true-law design on Gilbert channels; on slow fading it has a flat bias (84–87 % vs 92 %), removed by an empirical law from about 1,000 packets | PR #12 |
| **Different kind of metric** (BERTScore F1) | Gains over SemPA-Look and swap search hold at full size (up to +0.050); **but** the exhaustive independent-loss partition is ahead of CASA by up to 0.016 under BERTScore | PR #12 |
| **More messages at K = 48 and 60** (60 each, was 30 and 20) | Conclusions unchanged, CIs tighter | PR #12 |

![Interleaver depth vs ATS](results/channel/figures/coco_k12_stride_p0.3.png)

### Honest limits of CASA

* With a deep enough packet interleaver (if the delay budget allows one), every method improves and CASA's lead shrinks.
* At low loss (p ≈ 0.1), CASA only ties a strong swap-search baseline, and at K ≥ 48 under independent losses it is slightly behind (−0.004).
* Its edge over the exhaustively searched channel-blind partition depends on the metric: it holds under three sentence encoders and reverses under BERTScore.

### Novelty check and workshop paper (PR #12, in review)

A literature search ([related-work verdict](https://github.com/poseidon577/sempa-look/blob/claude/project-thread-ec30ux/docs/related_work.md#verdict-for-casa)) found no paper that chooses token grouping or packet order by optimising a semantic objective against the joint loss law of a channel with memory. "Burst-aware token packetisation" by random or round-robin interleaving already exists, so the claim is narrowed to that. The 11-page IEEEtran draft is [docs/paper/casa.pdf](https://github.com/poseidon577/sempa-look/blob/claude/project-thread-ec30ux/docs/paper/casa.pdf) on the PR branch.

---

## 6. How we kept it honest

* **One encoder for every reported number.** MPNet, as in the paper; a test checks that every committed result config uses it. MiniLM was only used for quick development runs.
* **Results are files, not screenshots.** Every number in this README traces to a CSV or JSON under `results/`, and the paper-vs-ours table is generated by a script.
* **Frozen evaluation sets** and fixed seeds; paired comparisons with bootstrap 95 % CIs.
* **Tests for every step** (about 40 test files), run in CI on every PR, plus documentation consistency checks.
* **Assumptions written down** where the paper is silent: [docs/assumptions.md](docs/assumptions.md).
* **Unexplained gaps reported as unexplained**, not tuned away.

---

## 7. How to reproduce

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
pip install -e . pytest
make test           # full test suite
make check-docs     # fast README / docs consistency checks, no model download
make figures        # every figure and the paper comparison table from committed results
make repro          # rerun every paper experiment (MPNet, about 5 h on 4 CPUs)
make channel        # rerun the CASA experiments (many hours)
```

COCO captions: `bash scripts/get_coco_captions.sh`. WikiHow: put `wikihowAll.csv` into `data/wikihow/`. Full instructions: [docs/technical_overview.md](docs/technical_overview.md#installation) and [docs/channel_aware.md](docs/channel_aware.md#7-rerun).

---

## 8. Next steps

1. **Review and merge the workshop paper** ([PR #12](https://github.com/poseidon577/sempa-look/pull/12)), then pick a venue and submit.
2. **Recovery-aware receiver** (direction 1 in [docs/limitations.md](docs/limitations.md)): let the receiver predict lost tokens, and optimise grouping for what it cannot predict. It fits CASA's framework as another survival law.
3. **Channels that drift over time**, and estimating the law from delayed ACK/NACK feedback (untested so far).
4. **Larger samples at K = 48 and 60** for the encoder re-scores and the interleaver-seeded baseline, which still use the first 30 and 20 messages.
5. **Optional:** the unattempted paper experiments (Table IV baselines, channel coding in Fig. 18).

---

## 9. Repository map and further reading

| Document | What it holds |
|---|---|
| [docs/reproduction.md](docs/reproduction.md) | Full reproduction report, including the gaps and the checks we ran |
| [docs/reproduction_table.md](docs/reproduction_table.md) | Every compared number, paper vs ours (generated) |
| [docs/assumptions.md](docs/assumptions.md) | Every interpretation made where the paper is silent |
| [docs/limitations.md](docs/limitations.md) | Limitations review and ranked novelty directions |
| [docs/channel_aware.md](docs/channel_aware.md) | CASA: model, method, results, limits, rerun commands |
| [docs/channel_aware_tables.md](docs/channel_aware_tables.md) | All CASA tables |
| [docs/related_work.md](docs/related_work.md) | Map of related work |
| [docs/technical_overview.md](docs/technical_overview.md) | Problem formulation, algorithms, metrics, API, configuration, stage acceptance details, results layout |

Code lives in `src/sempalab/` (algorithms in `algorithms/`, channels in `channel/`), experiment configs in `configs/`, results in `results/`, figure and table scripts in `scripts/`, and tests in `tests/`.

### Citation

The paper being reproduced:

```bibtex
@article{lee2026sempalook,
  author  = {Lee, Seunghun and Park, Jihong and Choi, Jinho and Park, Hyuncheol},
  title   = {Low-Complexity Semantic Packet Aggregation for Token Communication via Lookahead Search},
  journal = {IEEE Transactions on Communications},
  year    = {2026}
}
```

This repository is an independent research implementation for research and educational use. The paper, datasets, pretrained models and third-party dependencies remain under their own licenses.
