# Data behind scripts/multiaux/VLMLOOP.md

Copied from PACE on 2026-11-15 (the runs themselves, gene files, run directories
with curves and frames stay under `/storage/ice1/5/8/nsani3/multiaux` and
`xqc-baseline/runs/llmge`).

- `<run>_gene_log.csv`, `<run>_archive_log.csv`: the controller's logs of
  `vl_gen0` (first starting population), `vl_pop0` (starting population drawn
  from the team's genes), `vl_text_m1` and `vl_vlm_m1` (the matched runs).
  A row with `valid` 0 and a gene id of an earlier generation is an unmutated
  copy of that gene, not a new evaluation.
- `pop0_sample.json`: the 10 genes drawn for `vl_pop0`.
- `onestep_*` and `onestep_pop0_*`: the two one-step tests (children, which
  gene was trained for each child, children that hit the time limit).
- `mutation_requests.csv`: every mutation request the sidecar answered for the
  tests and runs: parent, child, focus, whether evidence was attached, number
  of images, and the model's stated reason.
