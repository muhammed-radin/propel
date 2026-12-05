# Manifests

Each data or training run writes a JSON manifest here.

- `snake_dataset_manifest.json` — M2 oracle dataset run. Records the git SHA,
  exact command, seeds, config, input-file hashes, output-file SHA-256 and
  byte sizes, split/family assignment, label distributions, prompt statistics,
  automated checks, and open questions.
- `m3_overfit.json` — M3 500-sample overfit run. Records the git SHA, command,
  seed, model/tokenizer hashes, parameter count, loss/accuracy metrics,
  checkpoint SHA-256, and pass/fail against the 99% all-fields threshold.
  `number_head` and `number_loss` record the integer-bin head and the
  Gaussian/Huber fallback used for the run.
- `m3_overfit_100.json` — earlier 100-sample diagnostic with pure Gaussian
  regression. It is kept as evidence of the off-by-one failure that motivated
  the 64-bin integer classifier; it is superseded by `m3_overfit.json`.
- `model_manifest.json` — generated in M5 after calibration and export. It
  will contain the model SHA-256, parameter count, calibration temperatures,
  model version, tokenizer hash, and export backend.

Run manifests are append-only evidence. Do not hand-edit a manifest to make a
metric look better; regenerate it or add a new one.
