# fastEmbedR manuscript and supplementary material rules

Use these rules when editing the manuscript, the supplement, or their
benchmark replication materials in fastEmbed-extra.

## Journal of Statistical Software requirements

### Scope and submission

- Explain the statistical methods, software design, implementation, and
  workflow for statistically literate readers. Include a nontrivial worked
  example. Compare with software of similar scope, including implementations
  in other languages, and discuss strengths and limitations with empirical
  evidence where appropriate. Keep the contribution centered on the
  software. [JSS mission](https://www.jstatsoft.org/mission)
- Submit an English-language manuscript PDF built from editable LaTeX or Rnw
  using the official JSS style files and pdfLaTeX. Supply the software source
  and replication materials for every manuscript result. JSS sets no page
  limit and notes that manuscripts over 30 pages usually take longer to review.
  [Author instructions](https://www.jstatsoft.org/authors)
- Provide readable, commented ASCII source under GPL-2, GPL-3, or a
  GPL-compatible license. Supply an installable R package with formatted
  help and appropriate methods for returned objects. JSS encourages
  distribution through a standard repository where possible and recommends
  developing a package vignette from the article.
  [Software preparation](https://www.jstatsoft.org/authors#software-preparation)
- For files over the 50 MB upload limit, explain the size and supply a
  download link with instructions accessible to reviewers. Match the online
  title, abstract, and author list to the PDF. Include a point-by-point reply
  with each revision and give revised files clear version names.
  [Submission guide](https://www.jstatsoft.org/guides/submission)

### Typesetting

- Use the official JSS article template. Set the article title and BibTeX
  titles in title case. Set section headings, captions, and table headings
  in sentence case. Put figure and table captions below their items, end
  them with a period, and use plain caption text. Explain table symbols
  in the caption instead of placing separate notes inside the table.
- Use `\label` and `\ref` for figures, tables, and equations. Use
  `\proglang{}`, `\pkg{}`, and `\code{}` for languages, packages, and code.
  Cite software through its recommended citation and keep references in
  BibTeX. Use the template's code environments and check that examples,
  output, and figure labels are legible at the final page width.
  [JSS style guide and templates](https://www.jstatsoft.org/style)

### Replication for review

- Enable full and exact reproduction of reported figures, tables, and
  other results on at least one documented platform. Record seeds, package versions, dependencies,
  and platform requirements. JSS prefers a commented standalone replication
  script. For R, provide `code.R` ending in `sessionInfo()` and include the
  captured `code.html` from `knitr::spin("code.R")` as JSS recommends.
- JSS gives roughly one hour on a regular PC as a practical guideline. When
  full replication requires specialist hardware or a long run, provide the
  full scripts and a smaller CPU example that reproduces comparable results.
  For fastEmbedR, the CPU example must exercise the public workflow. The
  full scripts must cover the reported hardware benchmarks, including the
  billion-row runs. Describe figure replay from saved results separately
  from recomputing the fits.
  [JSS reproducibility instructions](https://www.jstatsoft.org/authors#manuscript-preparation)

## Order and placement

- Organize the manuscript around the scientific argument. Introduce each
  figure or table in the paragraph that explains the question or reports the
  result it supports. Place it there or as close as the journal layout permits.
  Keep the main evidence in the article and supporting methods, checks, and
  expanded results in the supplement.
- Number main-text figures and tables in separate sequences according to their
  first substantive citations in the article. Each item must have a text callout
  and a unique caption. Repeated citations keep the assigned number.
- Cite every supplementary item in the main article. Use separate sequences
  labelled **Supplementary Figure S1, S2, …** and **Supplementary Table S1, S2, …**.
  Use the item type as well as the number whenever there is a risk of ambiguity.
  Arrange supplementary items and their local discussion in the combined order
  of first citation in the article. For example, if the article first cites
  Table S1, then Figure S1, then Table S2, keep that interleaving in the supplement.
- Use cross-references tied to stable labels in editable source. After moving
  an item, update its caption, text callouts, links, and replication map
  together. Cite panel letters when a sentence describes a particular panel.

## Scientific descriptions and benchmark evidence

- Give each caption the information needed to interpret the item, including
  the data set and row count, configuration, units, summary statistic, and
  what marks or uncertainty represent. Describe the main pattern in the text.
- Specify the timed operation for each series or table column. Identify
  whether search, graph construction, preprocessing, initialization, fitting,
  and output are included. Distinguish whole-workflow time from fit time.
  State the process or device scope of any RAM, VRAM, or storage measurement.
  Compare like-for-like scopes or identify the differing scopes where the
  results are shown.
- Record the actual backend, hardware, worker or GPU count, software revisions
  and precision, graph and initialization identity, and repeat or seed policy
  in the benchmark record. A new software revision starts a new cohort.
  Attribute every historical result to its recorded revision and route.
- State which quality measure was used, what observations and reference
  define it, and whether it covers all rows or a sample. Distinguish the
  requested recall target from observed recall. Show timeouts, guard failures,
  unmeasured cells, and provisional timings as such. Treat code-path support,
  small numerical fixtures, and completed full-scale analyses as distinct
  levels of evidence.
- Retain enough precision to recover displayed values from their sources.
  Preserve outcome counts and explain changes to eligibility or summary rules.
  Keep benchmark comparisons and scientific claims within the scope of the
  verified results.

## Replication in fastEmbed-extra

- Create one replication-map entry per manuscript and supplementary figure or
  table. Record the article section and first callout, current display label,
  caption or title, stable experiment identifier, runner and rendering command,
  input selection, source lock, outcome or validation receipt, and output
  path. For reused data or scripts, point to the shared record.
- Keep experiment identifiers and runner paths stable when manuscript
  numbering changes. Use the map to connect display labels to existing
  evidence. Preserve the verified inputs, workspaces, and older cohort
  receipts needed to understand differences between results.
- Store versioned code and compact audit records with the publication
  artifacts. Give the dataset access procedure or persistent source and its
  verification checksum. Keep private inputs and credentials outside the
  replication materials. Link directly to the evidence for each result.

## Before sharing a revision

1. Read the final article in sequence and list the first substantive callout
   of every figure and table. Compare the main sequences and the interleaved
   supplementary sequence with the rendered captions.
2. Verify that every callout resolves, every caption has an introduction in
   the article, and every label in the replication map matches the PDFs.
3. Reconcile displayed values, units, counts, and statuses against their
   receipts. Replay the affected tables and figures where the locked inputs
   are available. Record any unresolved result with its actual evidence status.
4. Inspect the rendered pages for caption and table breaks, clipping,
   legibility, and link targets. Record the authoritative source revision and
   PDF checksums. If a PDF was edited directly because the matching editable
   source was unavailable, keep the base PDF and revision script with it and
   document that limitation. Before submitting to JSS, build the final
   PDFs from editable source and reconcile them with the checked results.

Apply the repository guidance to new runs and editorial work. [fastEmbed-extra
coordination instructions](../../AGENTS.md) · [Scientific writing
guidance](https://github.com/tkcaccia/agent-guide/blob/3063c74ceb7fcc9f472f4727ff30acf406310b26/11-scientific-writing/AGENTS.md)
