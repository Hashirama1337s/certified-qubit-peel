# How close does a published qubit-building search get to the best answer?

**Re-running a published qubit-building search with its authors' own notebook: against proven best splits it scores 2 to 3.4 times the best on the four largest splits, finds the best on the six smaller ones, and its headline result holds.**

<p align="center"><a href="https://hashirama1337s.github.io/projects/certified-qubit-peel/"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/plate-dark.svg"><img src="brand/plate-light.svg" width="100%" alt="A blue landscape of tall arches and sharp valleys. A red ball rests in the third valley from the right, and yellow discs lie at or below the valley floors; the largest is buried deep under the sixth valley"></picture></a></p>

<p align="center"><b>Is this the deepest valley?</b> The picture is drawn from this project's own numbers or equations. <a href="https://hashirama1337s.github.io/projects/certified-qubit-peel/">Open it and move it yourself</a>.</p>

[![DOI 10.5281/zenodo.23293218](brand/doi.svg)](https://doi.org/10.5281/zenodo.23293218) ![Licence: text and data CC BY 4.0, code MIT](brand/licence.svg) [![Moki & Julio lab map](brand/lab.svg)](https://github.com/Hashirama1337s)

Moki & Julio · 2026 · version 1.0.1

**Read** [NOTE.md](NOTE.md) · **PDF** [paper.pdf](paper.pdf) · **Re-run** `python ../theory/d8_verify_note.py` (from `probe/`) · **Environment** [ENV.txt](ENV.txt)

## In plain words

**The question.** Can you build a set of qubits out of nothing but a random list of energies? Cao, Friedrich, Girard, Loizeau and Singh showed a way: at each step, a fast search splits off the qubit that interacts least with everything else. How close does that search get to the best possible split?

**The analogy.** Picture a school dance where students must pair up at a fixed height difference, and the score measures how far off the pairs are. There are far too many pairings to try. But any group with an odd number of students must send someone outside for a partner, and facts like that add up to a floor no pairing can go below.

**The surprise.** At the first split, the best energy gaps sit within 1 percent of values that also describe how a round drumhead ripples. The original authors predicted this with a convincing argument, and our certified results confirm where the values fall.

**What nobody knew.** How far the search lands from the best. A local search cannot tell, and its authors never claimed to have found the best.

**Where we are.** On their own matrix, their search scores 2 to 3.4 times the best on the four largest splits (lower is better), and finds the best on the six smaller ones. Their headline result, a leftover interaction of about 2.9 percent, holds either way. Not yet reviewed by a human expert.

**Why it matters.** A certificate turns "our search found this" into "nothing better exists".

**Magic-trick line.** A simple fact about odd-sized groups puts a floor under every possible pairing at once.

**Ceiling line.** We tested one selection rule for one kind of qubit, and we measured their search, not their physics.

<details>
<summary><b>The longer story: credits, exact numbers and every miss</b></summary>

**The question.** Can you build a lattice of qubits, the basic units of quantum information, out of nothing but a random list of energies? Cao, Friedrich, Girard, Loizeau and Singh (arXiv:2606.10004) showed a way: at each step, a fast search splits off the qubit that interacts least with everything else. We asked: how close does that search get to the best split under its own rule?

**The analogy.** A school dance. With the qubit's energy fixed, a split pairs up the energy levels like students paired by a fixed height gap, and the score measures how far the pairs' gaps stray from that gap. There are far too many pairings to try them all, so we prove which is best. The key fact is Edmonds' (1965): any group with an odd number of students must send someone outside the group for a partner. Facts like that add up to a guaranteed floor under the score, a **certificate**; when our pairing reaches the floor, nothing better exists. Where the picture breaks: the students are energy levels, and the gap itself must be chosen too, with the same certified care.

**The surprise.** At the first split, the best gaps sit within 1 % of values set by the zeros of a Bessel function, numbers that also describe how a round drumhead ripples. The reason: a large random list of energies piles up in a semicircle, and a semicircle, broken into waves, gives that function. Location and reason are Cao et al.'s (Eqs. 41-43 and 47), derived heuristically (by a convincing argument, not a proof); our certified optima confirm the location.

**What nobody knew.** How far their search lands from the best. It is a local method, **they never claimed a global optimum**, and a local search cannot tell how far it is from the best. The drumhead location is still unproved, and which peak is best for a given size is not known (open according to Cao et al.).

**Where we are.** On the matrix behind their paper, their unchanged notebook scores about twice the certified best on the first split, 2 to 3.4 times on the next three, and finds the best on the six smaller ones. Their headline result, a leftover interaction of about 2.9 %, holds either way. Our line-for-line copy of their search, run on other energy lists of the same kind, missed the best at every first split tested. Our certified solver was checked against an exact pairing solver and against a separate whole-number implementation written blind from the specification; at 16 levels it was checked against every possible pairing, but at 32 levels only against a restricted set, and at 2,048 levels the solvers agree with each other, which is agreement, not a full check. Predictions were written in our lab notebook before each run; those notes are not part of this release. Not peer reviewed; we measured their search, not their physics.

**Why it matters.** A certificate turns "our search found this" into "nothing better exists".

**Magic-trick line.** A rule about odd-sized groups at a school dance, added up the right way, puts a floor under every possible pairing at once, and the published search turns out to sit 2 to 3.4 times above it on the four largest splits.

**Ceiling line.** One selection rule, for the kind of qubit their code builds; their wave-packet, geometry and Pauli-field results were not tested, and the drumhead location is confirmed, not proved.

</details>

If you want to build on this, the short script under "Reproduce and reuse" finds the certified best split of the 256-level spectrum their notebook peeled at step 4 in about half a minute; swap in your own even-length list.

![Bar chart: for each of ten splits, the published search's ratio divided by the certified optimum; 2.01, 3.37, 2.48 and 2.15 for the four largest, 1.00 for the rest](figures/gap_per_split.svg)

*The published qubit-building search (the authors' notebook, unchanged, on the matrix behind their paper) against the certified optimum of its own selection rule (for the kind of qubit their code builds), for each of its ten splits. Each bar is their selection ratio divided by the certified best for the same input, so 1 means they found the best. On the four largest splits (2,048 down to 256 levels) their split is 2.01, 3.37, 2.48 and 2.15 times the optimum; from 128 levels down it matches the optimum to within 0.01 %. Their search is a local method (a grid of trial energies, then local optimisation), and they never claimed a global optimum; their headline result, a leftover interaction of about 2.9 %, holds either way (2.88 % with their notebook, 2.90 % with the exact optimum at each step).*

## At a glance

*The exact claims, for specialists. Terms are explained in "How it works" and "Words you will meet".*

- **Formulation.** With the qubit frozen, the optimum of their sorted-level loss is a minimum-weight perfect matching of
  the levels; their selection ratio over matchings is n - B²/A. We report the ratio as Tr(H_int²) over the full space
  divided by the 2 x 2 trace of their H_q (= E_q²/2); the notebook's stored score is this divided by d, which does not
  change which split is best.
- **Certification.** LP-dual certificate over Edmonds' matching polytope (odd-set inequalities, full pricing, certified
  bound); branch-and-bound over delta for the hull vertices; Dinkelbach for the optimum. Validated against an exact
  blossom solver and against an independent integer-arithmetic implementation written blind from the specification.
- **Their notebook on their matrix** (randH_complex(2^11, seed = 3), commit 4e354a71, unmodified; 10.7 hours, all ten splits): first split 0.012477
  against 0.0062026 (+101 %), E_q 0.6179 against 0.3196, 18 % above the certified best on its own peak. d = 1024, 512
  and 256: +237 %, +148 %, +115 %; at 1024 and 512 their split sits on the certified peak (E_q within 1 %). d = 128 to 4:
  within 0.01 %.
- **A line-for-line port at a reduced grid**, other spectra of their ensemble: misses the optimum at every first split
  tested (d = 512: 5/5, +35 % to +111 %; d = 2048: 3/3, +63 % to +148 %).
- **Code observations, measured.** The returned gradient omits a chain-rule term (mismatch with finite differences
  85-108 % at 25/25 points). A fine-window index wraps when the best coarse point sits in the lowest scan width of the grid;
  at their full grid this never fires on their matrix (0/10 splits).
- **What survives.** The leftover interaction of their product construction is about 2-3 % (their matrix: 2.88 % with
  their notebook, 2.90 % exact per step).

The full note, with method, certification, results and fairness section: [NOTE.md](NOTE.md).

Full technical record: [TECHNICAL.md](TECHNICAL.md).

## What we do not claim

- They never claimed a global optimum; they describe their search as a local method preferring "certain minima". We measured how far their search is from the optimum of their own selection rule,
  for the kind of qubit their code builds; we did not judge their physical conclusions.
- Their wave-packet, MDS-geometry and Pauli-field results were not tested.
- The exact per-step optimum does not consistently lower the final leftover interaction; their Sec. 4 already separates
  the per-step ratio from a global loss on the full split.
- The independent solver was checked by brute force over all pairings at d = 16, but at d = 32 only over the non-nesting
  pairings (a restricted check). At d = 2048 the two solvers agree with each other; that is agreement, not enumeration.
- The reduced-grid comparisons use our line-for-line port, not their notebook; the full-grid results use their notebook.
- Predictions were recorded in our lab notebook before each run; those internal notes are not part of this release.

## How it works

### The idea

Start with 2048 energy levels. Each step splits off one qubit and leaves half as many levels for the next step, so ten
steps take 2048 levels down to 2.

```mermaid
flowchart LR
  A[2048 energy levels] --> B[Split off the qubit that<br/>interacts least with the rest]
  B --> C[1024 levels left]
  C --> D[Repeat: 512, 256, ...]
  D --> E[Ten splits in all]
```

With the qubit's energy fixed, a split is a way of **pairing up** the levels: each pair sends one level to each of the
qubit's two states. The number of pairings explodes. Sixteen levels can already be paired in 2,027,025 ways, and at
2048 levels trying them all is out of the question. That is why a certificate matters: it proves a pairing is best
without trying the others.

### A worked example

**The score.** For a pairing with gaps g_1, g_2, ... (upper level minus lower level in each pair), write A for the sum of
the squared gaps and B for the sum of the gaps. The best qubit energy for that pairing is E_q = A/B, and the selection
ratio the method minimises is n - B²/A, with n the number of pairs. Smaller is better.

**The certificate.** Finding the best pairing is a classic problem (minimum-weight perfect matching). Edmonds (1965) found
the extra "odd-set" inequalities that turn it into a linear programme: one for each group of an odd number of levels,
saying that such a group can never be paired up entirely among itself. A linear programme comes with a "dual" problem
whose value is a guaranteed lower bound. When the pairing found and the lower bound agree, that is the certificate: no
pairing can do better. A certified search over the qubit energy then picks the overall optimum.

**The worked example: their first split** (their notebook, their matrix, their full grid of 15,001 fits):

| | qubit energy E_q | selection ratio |
|---|---|---|
| their notebook | 0.6179 | 0.012477 |
| certified optimum | 0.3196 | 0.0062026 |

The certified ratio is about half of theirs, so theirs is +101 %. Their split also sits on a different peak: the good
qubit energies come in separate peaks, and on its own peak their split is 18 % above the certified best.

**Where the peaks are.** The certified first-split optima sit within 1 % of E_q = 2π/x_i, where x_1, x_2, ... are the
zeros of the Bessel function J1 (a standard function of mathematical physics). That matches a condition in the paper
itself, the "first-pole condition" of their Eq. (43) (a pole is a point where a formula becomes infinite); their printed
Eq. (47) states a gap twice as large.

![Log-log plot of selection ratio against qubit energy for the first split: their 15,001 fits as a grey curve with dips, the certified best in each dip as blue dots, their pick as an orange diamond](figures/first_split_peaks.svg)

*The first split (2,048 levels), seen as a landscape. Grey: the selection ratio of each of the 15,001 fits their notebook made, one per trial qubit energy E_q. Blue: the certified best split inside each of the first ten dips, whose centres lie at 2 pi divided by the zeros of the Bessel function J1 (dotted lines; the README calls the dips "peaks"). Their final pick (orange, ratio 0.012477 at E_q 0.6179) is in the third dip and 18 % above the best in that dip; the certified best of the whole first split, 0.0062026 at E_q 0.3196, is in the sixth dip, where their fits stay far higher. Both axes are logarithmic; lower is better. Their search is a local method and they never claimed a global optimum; this measures distance from the optimum of their own selection rule, not their physical conclusions.*

**All ten splits** (their notebook against the certified optimum on the same input):

| levels d | 2048 | 1024 | 512 | 256 | 128 down to 4 |
|---|---|---|---|---|---|
| their ratio above the certified best | +101 % | +237 % | +148 % | +115 % | within 0.01 % |

## Reproduce and reuse

Questions this lets you answer:

- Do the headline numbers of the note follow from the shipped result files?
- For my own list of energies, what is the best one-qubit split under this selection rule, with a certificate?
- How far is a heuristic qubit search from the certified optimum on the same input?

**Re-run** (Python 3.11 with numpy, scipy, networkx and torch; CPU is enough). Run every command from `probe/`:

```
git clone https://github.com/Hashirama1337s/certified-qubit-peel
cd certified-qubit-peel/probe
python ../theory/d8_verify_note.py      # every headline number, from the shipped results, in seconds
python ../theory/d8_exact.py VALIDATE   # the certified solver against an exact blossom solver, a few minutes
```

`d8_verify_note.py` prints one PASS line per number and ends with `ALL PASS`; `VALIDATE` ends with a line starting
`VALIDATE: PASS`. The longer runs (exact peel of their matrix, about 1.5 hours; their notebook, about 11 hours) are in the
Reproduce table of [TECHNICAL.md](TECHNICAL.md).

**Reuse: the certified split of your own spectrum.** Save this as `probe/my_split.py` and run `python my_split.py` from
`probe/`. It loads the 256-level spectrum that their notebook peeled at step 4 (about half a minute):

```python
import sys, numpy as np
sys.path.insert(0, '../theory')
import d8_exact as D

lam = np.load('../theory/results/d8/nbrun/level4_input_d256.npy')   # the 256-level spectrum their notebook peeled at step 4
ex, pairs, rest, _ = D.exact_cao_split(lam)
print(len(lam), round(ex['E_q'], 6), round(ex['ratio'], 6))         # certified qubit energy and selection ratio
```

It prints `256 0.082802 0.278845`, the certified optimum stored for that level in
`theory/results/d8/nbrun/exact_onnb.json`. Replace `lam` with any list of an even number of energies. `pairs` is the
optimal pairing and `rest` the spectrum handed to the next step.

## Words you will meet

- **Qubit** - a quantum system with two states, the basic unit of quantum information.
- **Spectrum** - the list of energy levels of a quantum system.
- **Split (peel)** - writing the system as one qubit times "the rest"; repeated, it builds a lattice of qubits.
- **Interaction** - the part of the energy that couples the qubit to the rest; the method wants it small.
- **Perfect matching** - a pairing of all the levels into pairs.
- **Linear programme; dual** - an optimisation problem with straight-line constraints; its dual gives a guaranteed bound.
- **Certificate** - a short proof, checkable without trusting the solver, that nothing better exists.
- **Grid search; local optimisation** - try many starting values, then improve each one by small steps.
- **Bessel function J1** - a standard function of mathematical physics; its zeros are fixed, known numbers.

## Open doors

Questions this note leaves open, with pointers to the files that help someone start.

- **One score for the whole stack of qubits.** The method picks the best qubit one step at a time. We found that the
  certified best choice at each step does not consistently leave less interaction at the end, so the best step-by-step
  path and the best overall split can differ. Cao and co-authors name a "global loss function" that judges the whole
  decomposition at once as an open point. *Status:* open according to Cao et al. 2026 (arXiv:2606.10004v1, Section 4,
  "Loss function"; no later answer found in our search of 1 January 2027). *Start here:* `exact_cao_split` in
  `theory/d8_exact.py`, which returns the certified pairing and the
  spectrum handed to the next step, and the per-level results in `theory/results/d8/nbrun/`. *Ceiling:* a certified best
  decomposition of one spectrum into qubits under a whole-stack score, to compare with the step-by-step answer.
- **Why the best qubit energies sit at Bessel zeros.** Every certified first-split optimum we computed (8 spectra plus the
  authors' matrix) lies within 1 % of 2 pi / x_i, where x_i are the zeros of the Bessel function J1. The location is the
  authors' own: their pole-cancellation argument derives it heuristically and checks it numerically (Section 3, Eqs. 43
  and 47); our certified optima confirm it. Nobody has proved it, and which peak is best for a given size is not known.
  *Status:* open according to Cao et al. 2026 (arXiv:2606.10004v1, Section 3: location derived heuristically there; a
  proof, the peak-selection rule and the scaling with size are open; no later answer found in our search of 1 January
  2027). *Start here:* the per-peak certified table
  `theory/results/d9/npy_seed3_d2048.json` and `theory/d9_spikes.py`, and Section 3.4 of [NOTE.md](NOTE.md). *Ceiling:* a
  proof of where the best single qubit sits in a large random spectrum, and how its quality changes with size.
- **How many nearly independent qubits can one spectrum give.** Loizeau and Sels ask "Is it possible to partition a system
  forever?" and argue that a spectrum whose density is not exactly Gaussian gives only a finite number of elementary parts.
  The certified split lets anyone follow one spectrum step by step and see where the leftover interaction stops being small,
  with a proof at each step that no better split exists under the rule. *Status:* open according to Loizeau and Sels 2024
  (arXiv:2409.01391v2, Section 5, where it is posed as a question and answered by an argument, not a proof; no later
  count found in our search of 1 January 2027). *Start here:*
  `theory/d8_exact_on.py PEEL` (the certified peel of the authors' matrix, about 1.5 h) and the reuse example above, which
  returns the spectrum for the next step. *Ceiling:* a certified count of clean qubits for a given spectrum under this rule,
  a concrete number to set against their argument.

## How to cite

```
Moki & Julio (2026). Certified optimisation of the minimum-interaction qubit peel of "Wave packets from the spectrum". Version 1.0.1. Zenodo. https://doi.org/10.5281/zenodo.23293218
```

The DOI always resolves to the newest archived version. Version 1.0 is 10.5281/zenodo.23293219. Machine-readable: [CITATION.cff](CITATION.cff).
Text and data: CC BY 4.0 ([LICENSE](LICENSE)). Code: MIT ([LICENSE-CODE](LICENSE-CODE)).

Release note - v1.0.1: adds Open doors and figures; no change to the certified results.

## Related projects

- [moment-map-local-maxima](https://github.com/Hashirama1337s/moment-map-local-maxima): an exact test for the stable ways of splitting a quantum system into parts
- [time-blind-twin](https://github.com/Hashirama1337s/time-blind-twin): why time-blind data cannot tell a split of a quantum system into parts from its mirror image
- All projects: [the Moki & Julio lab map](https://github.com/Hashirama1337s)

---

*Prepared with AI assistance; what was checked, and by what, is stated above.*
