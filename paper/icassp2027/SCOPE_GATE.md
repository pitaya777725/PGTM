# ICASSP scope gate: PGTM

## Immediate submission route

The regular-paper submission system assigns papers to technical topics; it is
not a collection of separate, domain-exclusive conference tracks.  The current
paper can be submitted without a new domain experiment under the regular
Machine Learning for Signal Processing topic
`ML-DLR-METH` (Deep learning training methods).  ICASSP's call explicitly
includes ``Machine Learning and Generative AI.''  This is the most accurate
reviewer-match for a token-level LLM training method.

Do not market the existing math-reasoning study as a speech, audio, biomedical,
communications, or generic signal-processing application.  Those topic choices
would create a stronger reviewer-fit risk than `ML-DLR-METH`.

## Minimum credible strengthening path

Before submission, add one controlled experiment in a recognizably
signal-processing task where a verified target can be supplied as privileged
context and withheld from the student at inference.  The experiment must use
the same dense-OPSD baseline, model family, training budget, and evaluation
protocol as PGTM.  Report both task quality and any failure/format rate.

Possible task families, to choose only after dataset and compute are confirmed:

| Candidate | Why it fits ICASSP | What must be established |
|---|---|---|
| Audio/speech reasoning or QA | Direct audio/speech relevance | Public data licence, a reproducible answer metric, and a privileged reference format |
| Biomedical or sensor time-series reasoning | Direct signal-processing relevance | A public benchmark with verified target explanations or labels and an appropriate metric |
| Communications/DSP problem solving | Strong theoretical signal-processing fit | A documented generator or benchmark, held-out instances, and a non-leaking reference channel |

## Decision rule

For the imminent deadline, submit the four-page methods paper through the ML
topic if its claims, citations, and author metadata are ready.  Treat a
signal-processing-domain evaluation as a high-value strengthening experiment,
not a prerequisite.  Do not make a domain claim unless that experiment is
actually completed and checked.

## Provisional submission metadata

- Primary topic: `ML-DLR-METH` — Deep learning training methods.
- Secondary topic: `ML-DLR-GENM` — Deep generative models, if the submission
  form requires a secondary topic.  Otherwise leave the secondary field unset.
- Review mode: ICASSP is single-anonymous.  The final PDF must include authors.
