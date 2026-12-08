# H2 Protocol: Signed vs Unsigned Gap Breakdown

Status: ready_after_h1  
Type: diagnostic + baseline justification  
Priority: P0  
Created: 2026-07-06

## Hypothesis

AntiSD's signed reversal assumes a stable semantic relation between PMI sign and shortcut/deliberation. PGTM's unsigned importance weighting should be more domain-robust because it does not assume high-gap tokens are bad.

## Prediction

On math, AntiSD and PGTM may identify overlapping regions. On code or non-math data, signed reversal will mark useful tokens such as API calls, variable names, and boundary conditions as tokens to repel, while unsigned PGTM will treat them as important.

## Minimal Experiment

Reuse H1 diagnostic outputs for math. Add a small code subset only if math is inconclusive.

Implemented post-processor:

```text
scripts/diagnostics/summarize_h2_signed_gap.py
```

This is called automatically by:

```text
scripts/diagnostics/run_h1_gap_diagnostic.sh
```

Metrics:

- token types for positive signed gap;
- token types for negative signed gap;
- overlap between AntiSD top tokens and PGTM top tokens;
- examples of tokens AntiSD would repel.

Expected output:

```text
to_human/pgtm_gap_h2_signed_unsigned.md
```

## Decision Rule

If signed reversal clearly penalizes useful tokens, use this as the central empirical support for PGTM's unsigned design. If not, run the same breakdown on code before making a generality claim.
