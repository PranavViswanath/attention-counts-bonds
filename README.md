# Attention Counts Bonds

**PET, an interatomic transformer, counts bonds the way language models count characters, and rediscovered the octet rule to decide when an atom is full.**

Explainer: https://claude.ai/artifact/USKGqxDyVNKcG3qYxYd2xP

PET-MAD is trained only to predict energies from atom positions. This repository traces how it decides whether an atom
can take another bond.

Each atom keeps part of its attention on its own token and gives the rest to its neighbours. The share it gives away
grows with every bond, so it counts bonds. An untrained PET has this counter too. Training adds a bond line that
decides which neighbours count, and a stopping point at the octet capacity, which holds on all 14 elements of rows 2
and 3.

Setting the count by hand moves that limit. With nitrogen's count turned down by one, ammonia holds a fourth hydrogen at 6.45 eV,
almost as tightly as a real N–H bond. Claude 3.5 Haiku counts characters the same way, with the newline as the sink
([Gurnee et al. 2026](https://arxiv.org/abs/2601.04480)).

## Results

PET-MAD-S v1.6.0 unless noted. Every number is in `results/`.

| | Result | Control |
|---|---|---|
| PET's attention draws the bond line | balanced accuracy 0.999 at its own line b* = 0.085 (303,658 atom pairs, 353 molecular structures); AUC 1.000 where distance alone is ambiguous (1.6–2.6 Å) | untrained PET, AUC 0.58–0.59 |
| The counter comes free | the share leaving each atom rises with every added bond on 14/14 elements | the same in every untrained seed |
| Reading it is learned | binding turns over within half a bond of the octet capacity on 14/14 elements (correlation 0.99); PET-MAD-XS 12/14 | untrained 0–4/14, at a signal 35× weaker |
| The count is causal | one bond fewer and the first forbidden bond binds, closing 0.91 of the octet step; one more and the last allowed bond lets go, 0.66 of the step; PET-MAD-XS 0.95 and 0.75 | the same push off the count curve, 0.21 and 0.11 |
| One counter for all elements | a single count curve shared by all 14 elements keeps 0.91 of every octet boundary | |
| The route | 16 pieces carry the count through the atom's existing bonds, mostly in block 1; restoring them undoes 0.92 of the edit, injecting them alone reproduces 0.87 of it, and the same 16 pieces undo 0.84 of the opposite edit | |
| The octet staircase is real chemistry | matched-convention DFT shows the step at capacity on 14/14 elements, and PET agrees with it to 0.16 eV on average over the allowed bonds | |

Nitrogen's bond-by-bond staircase, as trained and with the count turned down by one (eV):

| H | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| PET | 6.44 | 6.75 | 6.81 | 1.26 | 0.62 |
| count turned down by one | 3.62 | 6.55 | 6.96 | **6.45** | 0.47 |

## Reproduce

```bash
pip install torch ase scipy scikit-learn metatrain metatomic-torch upet
# checkpoints/pet-mad-s-v1.6.0.ckpt, checkpoints/pet-mad-xs-v1.6.0.ckpt  (Hugging Face lab-cosmo/upet)
# data/mad-test-mad-settings.xyz                                          (Hugging Face lab-cosmo/pet-mad, benchmarks/)
bash run_all.sh
```

A few hours on one GPU. `ENVIRONMENT.md` has the versions and checkpoint hashes.

## Files

```
acb/            PET-MAD rewritten with hooks on every attention map and MLP
  pet.py          the forward pass, matches official metatrain to 1.4e-6 per atom on every checkpoint used
  core.py         hydride frames, element constants, the forward with hooks
  steer.py        reading the count off attention and setting it
  route.py        restoring and injecting single pieces of the network
experiments/
  00_verify_replica.py   the rewrite against official metatrain (trained and untrained checkpoints)
  01_bond_line.py        the bond line attention draws on natural molecules
  02_turnover.py         the free counter, and where binding turns over
  03_steering.py         moving the count by one bond
  04_route.py            the pieces that carry the count to the decision
  05_dft.py              PET's staircase against matched-convention DFT
  make_untrained.py      PET-MAD-S's architecture at its starting initialisation
dft/            the DFT staircase (r2SCAN, def2-TZVP, PET-MAD's own convention) and the scripts that made it
results/        every number above
```

## Credits

PET-MAD and its checkpoints are by the COSMO lab ([Mazitov et al. 2025](https://arxiv.org/abs/2503.14118)). The octet
rule is from G. N. Lewis, [The Atom and the Molecule](https://doi.org/10.1021/ja02261a002) (1916).
