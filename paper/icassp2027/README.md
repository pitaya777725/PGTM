# ICASSP 2027 working draft

This directory is a separate, non-destructive ICASSP short-paper track.  It uses
the official ICASSP 2027 `spconf` template downloaded into `template/` on
2026-09-17.  The source manuscript is `main.tex`; the prior COLING-oriented
Chinese draft remains unchanged one directory up.

## Current framing

The paper presents PGTM as a general token-level supervision-allocation method
for on-policy self-distillation. It does **not** claim that the current six
math-reasoning evaluations establish an audio, speech, or other signal
processing application. The intended regular-paper topic is
`ML-DLR-METH` (Deep Learning Training Methods); see `SCOPE_GATE.md`.

## Submission-critical open items

1. Replace the working author block with the exact author names, affiliations,
   emails, and ORCID identifiers before submission.  ICASSP 2027 requires an
   ORCID for every listed author.
2. Confirm the six benchmark names, versions, splits, and citations.  The
   current short draft reports the aggregate only to avoid unsupported dataset
   metadata.
3. Confirm the topic selection in the submission system: use `ML-DLR-METH`;
   do not represent the present math-only evaluation as an audio, speech, or
   other signal-processing application.
4. Recheck the final PDF after author-block changes. The workspace already
   includes Tectonic 0.17.0 under `tools/tectonic`; the current build is
   `build/main.pdf`.

## Useful commands

Run from the repository root:

```powershell
tools\tectonic\tectonic.exe -X compile --keep-logs --outdir paper\icassp2027\build paper\icassp2027\main.tex
```

The submission PDF must remain at most four technical pages plus an optional
fifth page that contains only references, acknowledgements, and a compliance
statement.
