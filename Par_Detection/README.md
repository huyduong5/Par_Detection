# CD-PAR manuscript scaffold

Working title: **CD-PAR: Mamba-Based Pedestrian Attribute Recognition with
Multiscale Visual Tokens**.

The English-language Elsevier CAS scaffold introduces CD-PAR through the
implemented C3_MS token and attribute-query path. It presents standard PAR
benchmarks first and reserves a separate MSP60K Resolution Degradation Test
Suite for the reference, ×2, ×4, and ×8 views of the same test images.
The C3/C3_MS comparison tests architecture. The two C3_MS checkpoints in the
resolution table compare training policies. P1 gating and paired consistency
are marked as pilot ablations in the LaTeX comments. Revisit the title if the
confirmed method changes.

The title and evaluation order draw on the title and public abstract of
[PhysMamba-CD](https://ssrn.com/abstract=7153990), which reports standard
benchmarks and an additional image-scale experiment. The full-text PDF
was unavailable during the review.

## Build locally

From this directory, with TeX Live (including the CAS class dependencies), run:

```sh
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error main.tex
```

Open `build/main.pdf`. Use `main.tex` as the root document in a LaTeX editor.
The preview can defer wide figures and tables to float pages while the
sections contain headings only.
For a minimal TeX Live installation, CAS needs packages such as `balance`,
`makecell`, `stfloats`, `xstring`, `footmisc`, `moreverb`, `wrapfig`,
`natbib`, and the other dependencies listed in `cas-dc.cls`. The manuscript
uses numeric citations and the supplied `model1-num-names.bst`. After adding
verified entries to `references.bib` and citations to the text, uncomment
the two bibliography lines in `main.tex`.

## Writing map

| Edit | Purpose | Evidence to consult when writing |
|---|---|---|
| [frontmatter.tex](frontmatter.tex) | Title, authors, affiliations, abstract, keywords and highlights | Confirm authors; use final results for abstract and highlights |
| [Introduction](sections/01_introduction.tex) | Single-crop PAR, global and local cues, CD-PAR, and the reference/×2/×4/×8 motivation figure | [AQ model](../aq_visibility/model/climp_par.py), paired use cases |
| [Related work](sections/02_related_work.tex) | PAR features, Mamba/queries and image degradation | [Literature matrix](../experiments/par_robustness_paper/literature_matrix.csv), [reference PDFs](../paper/) |
| [Method](sections/03_method.tex) | CD-PAR architecture, C3/C3_MS token construction, objective and single-image inference | [AQ model](../aq_visibility/model/climp_par.py), [multiscale tokenizer](../aq_visibility/model/multiscale.py), main token/query paths in the [architecture slides](../output/pptx/CD-PAR_Architecture_v2.pptx) |
| [Protocol](sections/04_experimental_protocol.tex) | Standard benchmarks, matched MSP60K resolution views, metrics and checkpoint selection | [Bicubic operator](../experiments/par_resolution/core.py), dataset manifests, [protocol and claims](../experiments/par_robustness_paper/claims_evidence.md) |
| [Results](sections/05_results.tex) | Standard results, resolution tests, pilot ablations, attribute and use-case analysis, efficiency | [Standard benchmarks](../server_snapshots/par_clean_20261118/results/REPORT_CLEAN_BENCHMARK.md), [MSP60K evidence](../experiments/par_robustness_paper/EVIDENCE.md), [gate code](../experiments/par_robustness_paper/model.py), [use cases](../experiments/par_publication_report/outputs/v1/REPORT_USECASES.md) |
| [Discussion](sections/06_discussion.tex) and [Conclusion](sections/07_conclusion.tex) | Interpretation, limits and final answers | Confirmatory artifacts and locked analysis |
| [Supplement](appendix/supplementary.tex) | Operator details, blur/noise and held-out tests, seeds, duplicates, cases and reproducibility | Run manifests, predictions and checksums |

The outline follows [HDFL](../paper/1-s2.0-S0893608025003429-main.pdf) for
separating modules and objective, [AAR](../paper/1-s2.0-S0925231225009087-main.pdf)
for grouping ablation, analysis and efficiency, and
[SequencePAR](../paper/2312.01640v2.pdf) for sequencing formulation,
training, inference and evaluation.

Replace each `\FigureSlot` at its existing label with an
`\includegraphics[width=\linewidth]{figures/<filename>}` call. For a wide
panel, keep the enclosing `figure*`. Fill the relevant `tables/*.tex` files
from verified CSVs. The template demonstration is archived in
`template-example/` for reference. Its original bibliography configuration
requires the separate `cas-model2-names.bst` style if you choose to compile it.
Root `thumbnails/` contains icons referenced by the CAS package for future
author metadata.
