# H6 Paper Note

To assess whether the 200-step PGTM weighted gain is a benchmark-composition artifact, we performed a low-cost bootstrap over the six aggregate benchmark results. PGTM weighted improves macro accuracy by +1.65 pp over Baseline JSD. Benchmark-level resampling yields a 95% CI of [0.217, 3.067] pp, while an aggregate-binomial bootstrap over benchmark sample counts yields a 95% CI of [-0.043, 3.371] pp. The empty-response reduction is more robust: -464 observed empty responses, with bootstrap 95% CI [-602, -325].

These results support treating PGTM weighted as a real short-horizon signal, especially for reducing empty responses, but they do not establish training stability. A true multi-seed 200-step replication remains necessary before making a strong claim.
