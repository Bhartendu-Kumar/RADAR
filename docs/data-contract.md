# Data Contract

RADAR accepts UTF-8 CSV and, with the `parquet` extra, Parquet.

## Columns

| Logical field | Default | Type | Constraint |
|---|---|---|---|
| Prompt identity | `prompt_id` | string | Nonempty; siblings share one value |
| Answer identity | `answer_id` | string | Optional, nonempty, globally unique per table |
| Base confidence | `score` | float | Finite and in `[0, 1]` |
| Outcome | `label` | float | Finite and in `[0, 1]` |
| Probe prediction | `probe` | float | Finite and in `[0, 1]` |
| Audit/probe features | configured list | float | Finite numeric matrix |

Extra columns are ignored and are never copied to artifacts.
The outcome column is required by the adoption and audit roles and cannot also
be configured as a feature. At least one feature is required for the residual
audit.

`radar collect` writes this answer-level shape directly. Its scalar `score` is
the configured token-probability or verbalized-confidence signal; numeric
signal columns are suitable as probe/audit features. The optional `response`
column is ignored by the statistical pipeline. Add bounded labels through an
independent labeling process, then split prompts—not rows—across RADAR roles.

## Population weighting

Prompts, not answers, are the independent units. For prompt `j` with `K_j`
answers, each row receives weight `1 / (J K_j)`. Therefore every prompt has
total weight `1 / J`, even when sibling counts differ.

## Required separation

The full pipeline rejects any prompt identity shared by `probe_train`,
`repair`, `adoption`, optional `policy`, or `audit`. Keep all siblings in one
role. Policy labels are read only after the calibrator and threshold family are
fixed. The optional reference table is descriptive and is not part of this
independence check.

## Features

The built-in probe and audit consume finite numeric features. Encode categories
before ingestion and record the encoding procedure. A fixed feature map should
be chosen without examining audit outcomes. Scaling is not performed
automatically because changing feature geometry changes the kernel being
tested.

## Labels

Binary labels produce Brier risk. Graded labels in `[0, 1]` produce
mean-squared error for expected grade; they are not probabilities of full
correctness unless the labeling process gives them that meaning.
