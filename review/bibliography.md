# Bibliography look-up

Session R0 looked up all 161 entries of `docs/references.bib` (commit `7884c10`) in public indexes on 2026-12-03: Crossref, arXiv, publisher and journal pages, Open Library, PyPI and CRAN. Four subagents compared authors, year, title, venue, volume, pages and identifier of each entry with the record that they found.

Changes since the look-up (housekeeping session, 2026-12-04): the file holds 162 entries. `owen2013monte` is new; session R1 opened the source and read its Sections 2.7 and 9.2. `estelles2023peconfigurator` became `estelles2026peconfigurator` with the year of its cited version, and the note of `hall2026ks` states that its year is that of access. The tables below keep the keys of the look-up.

Session R3 (2026-12-04) added `katz2026eryn`, a software entry for the eryn branch `feat-jaxpriors`, which defines the sampling coordinates and the transforms of the priors (finding F-041). Author, title and version come from the metadata of the installed package (eryn 1.2.6), the branch and the commit `aae1549` from `uv.lock`; the developers, who develop eryn, confirmed the entry. It was not looked up in a public index. The file then holds 163 entries.

## Result

| Verdict | Entries | Meaning |
|---|---|---|
| MATCH | 134 | Every field of the entry agrees with the record. |
| MINOR | 19 | Only differences of form: online year against print year, a title variant of the index, punctuation. |
| NOT VERIFIED | 8 | A record exists, but at least one field could not be confirmed from an index. |
| MISMATCH | 0 | A field is wrong. |
| NOT FOUND | 0 | No record of the work. |

No entry is wrong or missing, so the look-up found no invented citation. Every identifier of an entry dated 2026 resolves to a work with the entry's title and authors.

The look-up confirms that a work exists as cited. It does not confirm that the work supports the claim that cites it; that is check 3 of each review session.

## Entries that are not a plain match

The reviewer went through all 27 entries below. "Reviewer's recall" marks a field that agrees with what the reviewer knows of the work but that no index confirmed in this session.

| Key | Verdict | Difference | Assessment |
|---|---|---|---|
| `mardia2000directional` | MINOR | Online edition dated 1999, print 2000 | No change: the print year is cited. |
| `salmon2011parallel` | MINOR | The index drops the subtitle | No change: the entry carries the full title. |
| `vousden2016dynamic` | MINOR | Online 2015, print 2016 | No change. |
| `rasmussen2006gaussian` | MINOR | Online 2005, book 2006 | No change. |
| `piessens1983quadpack` | MINOR | The index omits the subtitle and the series volume | No change. |
| `jeffreys1946invariant` | MINOR | Punctuation of the journal name | No change. |
| `wang2009divergence` | MINOR | The index spells Verdú without its accent | No change: the entry is right. |
| `smith1992bayesian` | MINOR | The index gives only the first page | No change. |
| `glass1981meta` | MINOR | One book review cites 1982 | No change: 1981 by the catalogue and by the reviewer's recall. |
| `nakagawa2015meta` | MINOR | Online 2014, print 2015 | No change. |
| `rabin2011transportation` | MINOR | The preprint differs in title and author order | No change: the entry cites the journal version. |
| `johnson1995continuous` | MINOR | One catalogue dates the ISBN to 1994 | Reviewer's recall: volume 2 of the second edition appeared in 1995, volume 1 in 1994. Session R9 confirms the volume when it opens the source for the mean of the noncentral chi distribution. |
| `peyre2019computational` | MINOR | Title variant of the index | No change. |
| `mallasto2022entropy` | MINOR | Online 2021, print 2022 | No change. |
| `bonneel2015sliced` | MINOR | Online 2014, print 2015 | No change. |
| `pearson1907mathematical` | MINOR | An archive record names another publisher | Reviewer's recall: Dulau and Co. published this memoir. Session R14 checks the equation number of the entry's note when it opens the source. |
| `estelles2023peconfigurator` | MINOR | The year 2023 is the first release; the cited version 1.0.5 dates from 2026 | Finding: software entries follow different year conventions (see the register). |
| `pickands1975statistical` | MINOR | The index stores the suffix as the family name | No change. |
| `ade2016planck` | MINOR | The index lists the collaboration first | No change. |
| `bhattacharyya1943measure` | NOT VERIFIED | Not in Crossref | Volume, pages and year agree with the reviewer's recall and with secondary sources. |
| `foremanmackey2017autocorrelation` | NOT VERIFIED | The documentation page shows no date | The year stays unconfirmed; the page and its title agree. |
| `mahalanobis1936generalised` | NOT VERIFIED | Only the 2018 reprint was reached | Volume, number and pages agree with the reviewer's recall. |
| `sokal1997monte` | NOT VERIFIED | Editors and series volume are not in the index | They agree with the reviewer's recall. |
| `hall2026ks` | NOT VERIFIED | The page shows no release year | The year of the entry is the year of access. Finding: software entries follow different year conventions (see the register). |
| `arthur2007kmeans` | NOT VERIFIED | Publisher and address not confirmed | They agree with the reviewer's recall. |
| `lopezpaz2017classifier` | NOT VERIFIED | The preprint names no venue | The venue agrees with the reviewer's recall. |
| `baghi2026lisa` | NOT VERIFIED | The report number could not be read from the preprint | Session R20 reads it from the copy of the document that the developers hold. |

Caveats inside matching rows: the documentation pages `jax2019prng`, `jax2022api`, `jax2022gaussian` and `dataapis2021python` show no year; the edition of `good2005permutation`, the page range of `spearman1904proof` and the ordinal of the conference of `tran2026minimax` are not in the indexes; `renyi1961measures` was confirmed through secondary records only.

## All entries

| Key | Type | Verdict | Record found | Differences |
|---|---|---|---|---|
| `mardia2000directional` | book | MINOR | doi:10.1002/9780470316979 (Crossref); Open Library | Crossref dates the online edition 1999; Open Library gives first print 2000 (reprint 2008). Authors, title, series and publisher agree. |
| `schuster1985incorporating` | article | MATCH | doi:10.1080/03610928508828965 | Crossref journal name uses a hyphen ("Communications in Statistics - Theory and Methods"); formatting only. |
| `jones1993simple` | article | MATCH | doi:10.1007/BF00147776 | none |
| `karnesis2023eryn` | article | MATCH | doi:10.1093/mnras/stad2939; arXiv:2303.02164 | arXiv title reads "Eryn : A multi-purpose sampler"; the journal title (Crossref) matches the entry. arXiv id resolves to the same title and 5 authors. |
| `salmon2011parallel` | inproceedings | MINOR | doi:10.1145/2063384.2063405 | Crossref title is "Parallel random numbers" without the subtitle "as easy as 1, 2, 3"; booktitle in Crossref lacks "the". Authors, pages, year agree. |
| `claessen2013splittable` | inproceedings | MATCH | doi:10.1145/2503778.2503784 | none |
| `jax2019prng` | misc | MATCH | https://docs.jax.dev/en/latest/jep/263-prng.html (HTTP 200) | Page title "JAX PRNG Design"; the page text fetched did not show an author or year, so 2019 was not confirmed from the page. |
| `jax2022api` | misc | MATCH | https://docs.jax.dev/en/latest/api_compatibility.html (HTTP 200) | Page title "API compatibility"; year 2022 not shown on the page. |
| `nist2015secure` | techreport | MATCH | doi:10.6028/NIST.FIPS.180-4; csrc.nist.gov/pubs/fips/180-4/upd1/final | Published 2015-08-04. Crossref author "National Institute of Standards and Technology (US)". |
| `phipson2010permutation` | article | MATCH | doi:10.2202/1544-6115.1585 | Crossref gives no page; entry's 39 is the article number. Title case differs (formatting). |
| `cowan2011asymptotic` | article | MATCH | doi:10.1140/epjc/s10052-011-1554-0 | Crossref gives no page; entry's 1554 is the article number. |
| `politis1999subsampling` | book | MATCH | doi:10.1007/978-1-4612-1554-7 | none |
| `kish1965survey` | book | MATCH | Open Library: Kish, Survey sampling, J. Wiley, 1965 | No DOI in entry; place of publication not checked. |
| `ieee2019ieee` | techreport | MATCH | doi:10.1109/IEEESTD.2019.8766229; standards.ieee.org/ieee/754/6210/ | Title "IEEE Standard for Floating-Point Arithmetic"; IEEE 754-2019, dated 2019-06-13. |
| `dataapis2021python` | misc | MATCH | https://data-apis.org/array-api/latest/design_topics/data_interchange.html (HTTP 200) | Page title "Data interchange mechanisms - Python array API standard 2025.12"; consistent with the entry's version note. Year 2021 not shown on the page. |
| `vousden2016dynamic` | article | MINOR | doi:10.1093/mnras/stv2422 | Online 2015-11-19, print 2016-01-11 (vol 455 issue 2); entry uses the print year. |
| `foremanmackey2013emcee` | article | MATCH | doi:10.1086/670067 | none |
| `kullback1951information` | article | MATCH | doi:10.1214/aoms/1177729694 (Crossref search; Project Euclid page HTTP 200) | none; vol 22, issue 1, pp 79-86, 1951-03. |
| `rasmussen2006gaussian` | book | MINOR | doi:10.7551/mitpress/3206.001.0001 | Crossref issued 2005-11-23 online; the printed MIT Press book is dated 2006. |
| `dowson1982frechet` | article | MATCH | doi:10.1016/0047-259X(82)90077-X | none |
| `givens1984class` | article | MATCH | doi:10.1307/mmj/1029003026 | none |
| `hellinger1909neue` | article | MATCH | doi:10.1515/crll.1909.136.210 | Crossref lists volume as 1909, issue 136; the journal's volume number 136 matches the entry. |
| `bhattacharyya1943measure` | article | NOT VERIFIED | none in Crossref | No Crossref or primary record. Secondary sources (Wikipedia, MathWorld via web search) give Bull. Calcutta Math. Soc. 35, pp 99-109, 1943, consistent with the entry (first page 99). Primary scan not opened. |
| `fukunaga1990introduction` | book | MATCH | doi:10.1016/C2009-0-27872-X; Open Library (ISBN 9780080478654) | Crossref book record lists no author, but chapter records of the same book name Keinosuke Fukunaga, 1990. Edition 2 not shown by Crossref. |
| `smirnov1948table` | article | MATCH | doi:10.1214/aoms/1177730256 | none |
| `vallender1974calculation` | article | MATCH | doi:10.1137/1118101 | none |
| `leone1961folded` | article | MATCH | doi:10.1080/00401706.1961.10489974 | none |
| `lin1991divergence` | article | MATCH | doi:10.1109/18.61115 | none |
| `pettitt1976two` | article | MATCH | doi:10.1093/biomet/63.1.161 | none (Crossref author in capitals) |
| `scholz1987k` | article | MATCH | doi:10.1080/01621459.1987.10478517 | none |
| `piessens1983quadpack` | book | MINOR | doi:10.1007/978-3-642-61786-7 | Crossref title is "Quadpack" without the subtitle; Crossref gives no series volume. Authors, series, year agree. |
| `virtanen2020scipy` | article | MATCH | doi:10.1038/s41592-019-0686-2 | none (112 authors in Crossref; entry abbreviates with "others") |
| `haario1999adaptive` | article | MATCH | doi:10.1007/s001800050022 | none |
| `sejdinovic2014kernel` | inproceedings | MATCH | https://proceedings.mlr.press/v32/sejdinovic14.html | 5 authors in order, pp 1665-1673, 2014, ICML 31. Volume 32 follows from the URL; "number 2" not shown on the page. |
| `cover2006elements` | book | MATCH | doi:10.1002/047174882X | Crossref online 2005-04-07, print 2005-09-16 (second edition printed as 2006). Edition not shown by Crossref. |
| `barr1999mean` | article | MATCH | doi:10.1080/00031305.1999.10474490 | none |
| `schilling2002human` | article | MATCH | doi:10.1198/00031300265 | none |
| `fisher1953dispersion` | article | MATCH | doi:10.1098/rspa.1953.0064 | none |
| `fisher1987statistical` | book | MATCH | doi:10.1017/CBO9780511623059 | none |
| `devroye1986non` | book | MATCH | doi:10.1007/978-1-4613-8643-8 | none |
| `thompson2010comparison` | techreport | MATCH | arXiv:1011.0175 (report number: University of Toronto Statistics Department Technical Report 1007) | none |
| `foremanmackey2017autocorrelation` | misc | NOT VERIFIED | https://emcee.readthedocs.io/en/stable/tutorials/autocorr/ | title, owner and URL agree; the page shows only "Copyright 2012-2021, Dan Foreman-Mackey & contributors", no 2017 date |
| `davis1984methods` | book | MATCH | doi:10.1016/C2013-0-10566-1 (Crossref: edited-book, 1984); SIAM Review 28:128 reviews the "Second Edition" | Crossref lists no authors for the DOI |
| `mahalanobis1936generalised` | article | NOT VERIFIED | Sankhya A 80:1-7 (2018) reprint, doi:10.1007/s13171-019-00164-5 (title and year 1936 confirmed) | volume 2, number 1, pages 49-55 of the Proceedings of the National Institute of Sciences of India not confirmed; no online record of the original reached |
| `johnson2007applied` | book | MATCH | Open Library OL7338366M, ISBN 9780131877153, 6th ed., Prentice Hall, 23 March 2007 | none |
| `kessy2018optimal` | article | MATCH | doi:10.1080/00031305.2016.1277159; arXiv:1512.00809 | none |
| `vallisneri2008use` | article | MATCH | doi:10.1103/PhysRevD.77.042001; arXiv:gr-qc/0703086 | none (Crossref gives no page; 042001 is the article number, arXiv journal ref Phys.Rev.D77:042001) |
| `jeffreys1946invariant` | article | MINOR | doi:10.1098/rspa.1946.0056 | journal title punctuation: "Series A. Mathematical and Physical Sciences" in Crossref against "Series A, Mathematical and Physical Sciences" in the entry |
| `vandersluis1969condition` | article | MATCH | doi:10.1007/BF02165096 | none |
| `chan1983algorithms` | article | MATCH | doi:10.1080/00031305.1983.10483115 | none |
| `harris2020array` | article | MATCH | doi:10.1038/s41586-020-2649-2 (26 authors, same order as entry) | none |
| `papamakarios2021normalizing` | article | MATCH | https://jmlr.org/papers/v22/19-1028.html (22(57):1-64, 2021); arXiv:1912.02762 | none |
| `sokal1997monte` | incollection | NOT VERIFIED | doi:10.1007/978-1-4899-0319-8_6 (Crossref: book-chapter, 1997, pp. 131-192, Springer US, container "Functional Integration", series "NATO ASI Series") | author, title, year, pages, publisher, DOI agree; editors (DeWitt-Morette, Cartier, Folacci) and series volume 361 are not in Crossref and not confirmed |
| `goodman2010ensemble` | article | MATCH | doi:10.2140/camcos.2010.5.65 | none |
| `geyer1992practical` | article | MATCH | doi:10.1214/ss/1177011137 | none |
| `gelman1992inference` | article | MATCH | doi:10.1214/ss/1177011136 | none |
| `vehtari2021rank` | article | MATCH | doi:10.1214/20-BA1221; arXiv:1903.08008 (5 authors, same order) | none |
| `brooks2003nonparametric` | article | MATCH | doi:10.1198/1061860031347 | none |
| `hall2026ks` | misc | NOT VERIFIED | https://www.rdocumentation.org/packages/LaplacesDemon/versions/16.1.8/topics/KS.Diagnostic | title, package, version 16.1.8, URL and authors (Byron Hall, Martina Hall, Statisticat LLC) agree; year 2026 not shown on the page |
| `blom1958statistical` | book | MATCH | Open Library: Gunnar Blom, Wiley, first published 1958 | place of publication (New York) not shown by the catalogue |
| `madras1988pivot` | article | MATCH | doi:10.1007/BF01022990 | none |
| `wolff2004monte` | article | MATCH | doi:10.1016/S0010-4655(03)00467-3; arXiv:hep-lat/0306017 (journal ref lists Erratum 176:383, 2007) | none |
| `silverman1986density` | book | MATCH | doi:10.1201/9781315140919 (Routledge, 2018 reissue); Open Library: Chapman and Hall, London, first published 1986 | none (entry note on the 2018 reprint is correct) |
| `jones1996simple` | article | MATCH | https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n414/j6n414.htm (Statistica Sinica 6(4), 1005-1013) | none |
| `hu2018evmix` | article | MATCH | doi:10.18637/jss.v084.i05 | none |
| `jax2022gaussian` | misc | MATCH | https://docs.jax.dev/en/latest/_autosummary/jax.scipy.stats.gaussian_kde.html; JAX changelog: "Added jax.scipy.gaussian_kde" in jax 0.3.15 (22 July 2022) | none |
| `loftsgaarden1965nonparametric` | article | MATCH | doi:10.1214/aoms/1177700079 | none |
| `kozachenko1987sample` | article | MATCH | https://www.mathnet.ru/eng/ppi797 (Problems Inform. Transmission 23:2 (1987), 95-101; Russian original pp. 9-16) | none |
| `kraskov2004mutual` | article | MATCH | doi:10.1103/PhysRevE.69.066138 | none |
| `wang2009divergence` | article | MINOR | doi:10.1109/TIT.2009.2016060 | Crossref spells "Verdu" without the accent; entry has "Verd{\'u}" |
| `smith1992bayesian` | article | MINOR | doi:10.2307/2684170 | Crossref gives page "84" only; entry gives 84--88 (page range not contradicted, end page not confirmed) |
| `dempster1977maximum` | article | MATCH | doi:10.1111/j.2517-6161.1977.tb01600.x | Crossref journal name is the current "Journal of the Royal Statistical Society Series B: Statistical Methodology" |
| `mclachlan2000finite` | book | MATCH | doi:10.1002/0471721182 | none |
| `schwarz1978dimension` | article | MATCH | doi:10.1214/aos/1176344136 | none |
| `arthur2007kmeans` | inproceedings | NOT VERIFIED | OpenAlex: Arthur and Vassilvitskii, 2007, Symposium on Discrete Algorithms, pp. 1027-1035 | the ACM URL returned 403, doi 10.5555/1283383.1283494 is not in Crossref (404); publisher SIAM, Philadelphia and the proceedings title not confirmed |
| `pedregosa2011scikitlearn` | article | MATCH | https://jmlr.org/papers/v12/pedregosa11a.html (12(85):2825-2830, 2011) | none |
| `efron1993introduction` | book | MATCH | doi:10.1007/978-1-4899-4541-9; Open Library ISBN 0412042312 / 9780412042317, Chapman & Hall, New York | none |
| `sugiyama2012density` | book | MATCH | doi:10.1017/CBO9781139035613 | none |
| `lopezpaz2017classifier` | inproceedings | NOT VERIFIED | arXiv:1610.06545 (title, both authors agree) | arXiv gives no journal reference; ICLR 2017 not confirmed from a source reached |
| `glass1981meta` | book | MINOR | Open Library: Sage, Beverly Hills, first published 1981; a Knowledge review (doi:10.1177/107554708400500310) cites the book as "Sage, 1982" | year: 1981 (catalogue) against 1982 (review); only first author listed by Open Library, co-authors confirmed by the review title |
| `cohen1988statistical` | book | MATCH | Open Library, ISBN 0805802835 (Cohen, Jacob; L. Erlbaum Associates; Hillsdale, N.J.; 1988) | none |
| `nakagawa2015meta` | article | MINOR | doi:10.1111/2041-210X.12309 | Crossref issued 2014 (online) and print 2015; vol 6(2) 143-152 agree; 7 authors agree; title uses a Unicode hyphen |
| `kuiper1960tests` | article | MATCH | doi:10.1016/S1385-7258(60)50006-0 | none |
| `maag1968vnm` | article | MATCH | doi:10.1214/aoms/1177698324 | none |
| `linden2026weighted` | misc | MATCH | arXiv:2607.21782 (Ariel Linden, submitted 2026-07-23) | title and author agree |
| `rabin2011transportation` | article | MINOR | doi:10.1007/s10851-011-0284-0; arXiv:0906.5499 | DOI record matches fully. The arXiv eprint has the longer title "Transportation Distances on the Circle and Applications" and lists authors as Delon, Rabin, Gousseau (journal order: Rabin, Delon, Gousseau) |
| `romeroshaw2020bayesian` | article | MATCH | doi:10.1093/mnras/staa2850; arXiv:2006.00714 | none (59 authors, "others" used) |
| `hoy2021pesummary` | article | MATCH | doi:10.1016/j.softx.2021.100765; arXiv:2006.06639 | none |
| `poczos2011estimation` | inproceedings | MATCH | proceedings.mlr.press/v15/poczos11a.html | none (PMLR 15, AISTATS 14, pp 609-617) |
| `renyi1961measures` | inproceedings | MATCH | Project Euclid euclid.bsmsp/1200512181 | Euclid page blocked (bot wall); vol 1, pp 547-561, 4th Berkeley Symposium confirmed through a web search of the Euclid PDF and secondary citations |
| `gretton2012kernel` | article | MATCH | jmlr.org/papers/v13/gretton12a.html | none (JMLR 13(25) 723-773) |
| `garreau2017large` | misc | MATCH | arXiv:1707.07269 | none |
| `baringhaus2004new` | article | MATCH | doi:10.1016/S0047-259X(03)00079-4 | none |
| `szekely2013energy` | article | MATCH | doi:10.1016/j.jspi.2013.03.018 | none |
| `sejdinovic2013equivalence` | article | MATCH | doi:10.1214/13-AOS1140 | none |
| `lyons2013distance` | article | MATCH | doi:10.1214/12-AOP803; arXiv:1106.5758 | none |
| `lyons2020strong` | article | MATCH | doi:10.2140/pjm.2020.307.383 | none |
| `feragen2015geodesic` | inproceedings | MATCH | doi:10.1109/CVPR.2015.7298922; arXiv:1411.0296 | booktitle in Crossref is "2015 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)" |
| `johnson1995continuous` | book | MINOR | Open Library, ISBN 0471584940 (Johnson, Kotz, Balakrishnan; Wiley; New York) | Open Library dates this edition 1994; the entry has 1995 (the commonly cited year of the 2nd edition, vol 2). Year not confirmed from a publisher page |
| `lueckmann2021simulation` | inproceedings | MATCH | proceedings.mlr.press/v130/lueckmann21a.html | none |
| `hartung2024kldest` | misc | MATCH | cran.r-project.org/package=kldest | title, author, version 1.0.0, published 2024-04-09 agree |
| `cuturi2013sinkhorn` | inproceedings | MATCH | proceedings.neurips.cc 2013 af21d0c9... | none (NeurIPS 26) |
| `genevay2018learning` | inproceedings | MATCH | proceedings.mlr.press/v84/genevay18a.html | none |
| `feydy2019interpolating` | inproceedings | MATCH | proceedings.mlr.press/v89/feydy19a.html | none |
| `cuturi2022optimal` | misc | MATCH | arXiv:2201.12324 | none (6 authors, same order) |
| `peyre2019computational` | article | MINOR | doi:10.1561/2200000073 | Crossref title "Computational Optimal Transport with Applications to Data Sciences" (Crossref wording); entry has "Computational optimal transport: With applications to data science". Vol 11, no 5-6, 355-607, 2019 agree |
| `janati2020entropic` | inproceedings | MATCH | proceedings.neurips.cc 2020 766e428d... | none |
| `mallasto2022entropy` | article | MINOR | doi:10.1007/s41884-021-00052-8 | online-first 2021, print 2022 (vol 5(1)); both legitimate |
| `rabin2012wasserstein` | inproceedings | MATCH | doi:10.1007/978-3-642-24785-9_37 | none |
| `bonneel2015sliced` | article | MINOR | doi:10.1007/s10851-014-0506-3 | online-first 2014, print 2015 (vol 51(1) 22-45) |
| `nadjahi2020statistical` | inproceedings | MATCH | proceedings.neurips.cc 2020 eefc9e10... | none |
| `cramer1936some` | article | MATCH | doi:10.1112/jlms/s1-11.4.290 | none |
| `muller1959note` | article | MATCH | doi:10.1145/377939.377946 | none |
| `tran2026minimax` | inproceedings | MATCH | proceedings.mlr.press/v300/tran26c.html (2026-08-30) | page gives the venue as "International Conference on Artificial Intelligence and Statistics"; the ordinal "29th" was not stated on the page |
| `joanes1998comparing` | article | MATCH | doi:10.1111/1467-9884.00122 | none |
| `anderson1954test` | article | MATCH | doi:10.1080/01621459.1954.10501232 | none |
| `stephens1974edf` | article | MATCH | doi:10.1080/01621459.1974.10480196 | none |
| `mardia1970measures` | article | MATCH | doi:10.1093/biomet/57.3.519 | none |
| `spearman1904proof` | article | MATCH | doi:10.2307/1412159 | Crossref lists page "72" only (start page); the range 72-101 was not confirmed by Crossref |
| `pearson1907mathematical` | book | MINOR | archive.org/details/galtonlab025 | title, author, 1907 and series agree; the archive record names Cambridge University Press as publisher (digitisation record) while the entry has Dulau and Co., London; "number IV" and Equation (xviii) page 12 not checked |
| `moran1948rank` | article | MATCH | doi:10.1093/biomet/35.1-2.203 |  |
| `szekely2007measuring` | article | MATCH | doi:10.1214/009053607000000505 |  |
| `kass1995bayes` | article | MATCH | doi:10.1080/01621459.1995.10476572 |  |
| `fraley2002model` | article | MATCH | doi:10.1198/016214502760047131 |  |
| `jones2011bayesian` | article | MATCH | doi:10.1002/sim.4323 | online 2011-07, print 2011-11, same volume and pages |
| `silverman1981using` | article | MATCH | doi:10.1111/j.2517-6161.1981.tb01155.x | Crossref gives the renamed journal title (Series B: Statistical Methodology) |
| `hennig2010methods` | article | MATCH | doi:10.1007/s11634-010-0058-3 |  |
| `fisher1993statistical` | book | MATCH | doi:10.1017/CBO9780511564345; Open Library: N. I. Fisher, Cambridge University Press, 1993 |  |
| `estelles2023peconfigurator` | misc | MINOR | https://pypi.org/project/pe-configurator/ (PyPI JSON) | Authors (Estelles, Ossokine, Williams) and title match. Year 2023 is the first release (0.1.0, 2023-04-14); version 1.0.5 was uploaded 2026-03-25. |
| `carreiraperpinan2000mode` | article | MATCH | doi:10.1109/34.888716 |  |
| `rimoldini2014weighted` | article | MATCH | doi:10.1016/j.ascom.2014.02.001 |  |
| `zhang2009new` | article | MATCH | doi:10.1198/tech.2009.08017 |  |
| `pickands1975statistical` | article | MINOR | doi:10.1214/aos/1176343003 | Crossref stores the author as given name James, family name III (suffix of Pickands III); entry 'Pickands, III, James' is the correct BibTeX form. Volume, pages, year agree. |
| `knijnenburg2009fewer` | article | MATCH | doi:10.1093/bioinformatics/btp211 |  |
| `peschel2026permapprox` | misc | MATCH | arXiv:2602.22975v1 | 4 authors in the same order, title and year 2026 agree |
| `good2005permutation` | book | MATCH | Open Library: P. I. Good, Springer, first published 2005 (3rd edition) | Edition number not confirmed from the catalogue record, only year, publisher and title. |
| `vehtari2024pareto` | article | MATCH | https://jmlr.org/papers/v25/19-556.html | JMLR 25(72), 1-58, 2024, five authors agree |
| `abbott2021gwtc` | article | MATCH | doi:10.1103/PhysRevX.11.021053 | Crossref lists 1353 authors, first Abbott; entry abbreviates with 'and others' |
| `rowland2019orthogonal` | inproceedings | MATCH | https://proceedings.mlr.press/v89/rowland19a.html | PMLR v89, pp. 186-195, six authors agree |
| `mezzadri2007random` | article | MATCH | arXiv:math-ph/0609050 (arXiv search; journal_ref Notices of the AMS 54 (2007) 592-604) | Issue 5 not shown by the arXiv record; volume, pages, year agree |
| `gelbrich1990formula` | article | MATCH | doi:10.1002/mana.19901470121 |  |
| `payne2019higher` | article | MATCH | doi:10.1103/physrevd.100.123017 | Crossref: PRD 100(12), 123017, 2019-12-17; found by title search, entry has no DOI |
| `thrane2019introduction` | article | MATCH | doi:10.1017/pasa.2019.2 | PASA 36, e010; found by title search |
| `dax2023neural` | article | MATCH | doi:10.1103/physrevlett.130.171403 | eight authors agree; found by title search |
| `vehtari2026loo` | misc | MATCH | https://cran.r-project.org/web/packages/loo/index.html; https://mc-stan.org/loo/ (HTTP 200) | CRAN: version 2.10.1, published 2026-07-24, same seven main authors in the same order |
| `burkner2026posterior` | misc | MATCH | https://cran.r-project.org/web/packages/posterior/ ; crandb version 1.8.0; https://mc-stan.org/posterior/ (HTTP 200) | Version 1.8.0 dated 2026-11-17; CRAN now shows 1.8.1 (2026-11-26); four authors agree |
| `ashton2019bilby` | article | MATCH | doi:10.3847/1538-4365/ab06fc |  |
| `shao1989general` | article | MATCH | doi:10.1214/aos/1176347263 |  |
| `mcmurry2012subsampling` | article | MATCH | doi:10.1111/j.1751-5823.2012.00177.x |  |
| `finn1992detection` | article | MATCH | doi:10.1103/PhysRevD.46.5236 |  |
| `cutler1994gravitational` | article | MATCH | doi:10.1103/PhysRevD.49.2658 |  |
| `lindblom2008model` | article | MATCH | doi:10.1103/PhysRevD.78.124020 |  |
| `rife1974single` | article | MATCH | doi:10.1109/TIT.1974.1055282 | Crossref title 'Single tone' without hyphen |
| `hyndman1996computing` | article | MATCH | doi:10.1080/00031305.1996.10474359 |  |
| `santini2026cantuccio` | misc | MATCH | https://github.com/asantini29/cantuccio; PyPI cantuccio 0.5.0 (2026-07-29) | Repository owner Alessandro Santini (GitHub profile name); repo created 2026-05-14 |
| `baghi2026lisa` | techreport | NOT VERIFIED | arXiv:2603.22377v2 | arXiv: title 'LISA science ground segment conventions', 26 authors, first three Baghi, Babak, Barack, submitted 2026-03-23, all agree. Report number LISA-DDPC-SEG-TN-007, issue 01, revision 20 could not be confirmed (PDF text layer compressed, no text extraction tool). |
| `peters1964gravitational` | article | MATCH | doi:10.1103/PhysRev.136.B1224 |  |
| `astropy2022astropy` | article | MATCH | doi:10.3847/1538-4357/ac7c74; arXiv:2206.14220 | DOI and eprint resolve to the same title |
| `ade2016planck` | article | MINOR | doi:10.1051/0004-6361/201525830; arXiv:1502.01589 | Title, A&A 594 A13, 2016 and eprint agree. Crossref lists 'Planck Collaboration' first, then Ade; entry puts Ade first and notes the collaboration. |
| `bayle2026lisa` | misc | MATCH | https://zenodo.org/records/18267404 | Zenodo: 'LISA Constants', Bayle, Le Jeune, Hees, version 2.0.2, 2026-01-16 |
| `bayle2026jaxgb` | misc | MATCH | https://pypi.org/project/jaxgb/ | PyPI: jaxgb 0.2.2 (2026-07-23), BSD-3-Clause, authors Bayle, Le Jeune, Menu; summary matches the title |
