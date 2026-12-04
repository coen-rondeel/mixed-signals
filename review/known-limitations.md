# Documented limitations

Biases and approximations that the documents already state. For each one its session checks that the number is reproducible and that a user meets the statement where it matters, and gives an opinion on whether the limitation is acceptable. A wrong or missing statement goes to the findings register.

Locations are those that the survey reported at commit `7884c10`; each session confirms them. "Design" means `DESIGN.md`, "page" means `docs/validation.md`, "roadmap" means `ROADMAP.md`.

| Limitation | Stated at | Session | Checked | Opinion and decision |
|---|---|---|---|---|
| On wide spheres the width falls below 1/√κ | Page 1051; docstring of `spherical_width` | R2 | Checked 2026-12-04: 0.830 and 0.961 of 1/√κ at κ = 1 and 2 on the page, 0.831 and 0.965 in the rerun with the review seed, 0.829 and 0.962 exactly; visible on the page | Acceptable: the width sets the scale of a sphere, and chordal rows warn above 0.2 rad |
| Pooled whitening shrinks a shift | Design 664 | R3 | open | |
| Far-tail log densities of the kernel estimate read low | Design 201 | R5 | open | |
| The reflected kernel estimate reads high at a bound | Page 1251 | R5 | open | |
| The weighted width ratio was 2.8 standard errors off at 200 samples | Roadmap 230 | R7 | open | |
| KS keeps a small positive bias, hence its wider tolerance | Page 357 | R8 | open | |
| Rows from kernel estimates use the factor √(1+f²) | Design 605 | R8 | open | |
| Chordal metrics read shifts low on wide circles and spheres | Design 593, 297 | R9, R11 | open | |
| The kNN KL estimate reads low from four dimensions | Design 599, 245 | R10 | open | |
| The kNN Hellinger estimate falls below zero under the null | Page 1107 | R10 | open | |
| Sliced and Sinkhorn maps are exact only for shifts of the Euclidean block | Design 609-611 | R11 | open | |
| The Sinkhorn divergence can turn negative at large ε | Design 702 | R11 | open | |
| S_ε reads low at small ε | Page 650, 710 | R11 | open | |
| The Gaussian sliced W2 carries a bias of 3/N | Page 826 | R11 | open | |
| The ¼ factor of the self-term correction of sliced W2 is not exact | Design 907 | R11 | open | |
| The split-chain KS p-value is approximate for coupled walkers | Design 561 | R12 | open | |
| The null of thinned chains rejects slightly too often at strong correlation | Page 116, 158 | R12 | open | |
| The half-sample error reads 21 to 30% low | Design 591 | R13 | open | |
| The tail fit reads low far out | Design 628, 288 | R13 | open | |
| The surrogate null carries the finite-N bias of the kNN and KSG estimates | Design 633 | R14 | open | |
| Linear statistics drift on circles wider than 1 rad | Design 275, 523 | R14 | open | |
| Mixture modes misread bananas and railed posteriors | Design 276 | R15 | open | |
| Mixture fits end 2.6 to 2.8 nats below the optimum | Design 513 | R15 | open | |
| The Kish size misstates the variance after reweighting; the error of ln Z is calibrated up to k̂ of about 0.5 | Design 310, 527 | R16 | open | |
| The data-space map holds at linear order | Design 613, 617 | R19 | open | |
| ICRS to ecliptic differs from astropy by the frame bias of 23 mas | Design 433 | R20 | open | |
| The spin frame of stellar-origin binaries is unchecked | Design 905 | R20 | open | |
| The stated map of the classifier test is a lower bound | Design 612 | R21 | open | |
