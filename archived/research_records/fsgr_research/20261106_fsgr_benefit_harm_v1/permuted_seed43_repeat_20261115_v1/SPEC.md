# User-requested seed43 execution repeat
Two full fits: t04 seed43 permuted C00 and C11. Same original frozen prefix,
source, teacher, training schedule, objective and policy. New output directories.
Keep all original results regardless of repeat direction. This is one execution
repeat, not a new seed or a replacement selected for quality. Train1001..29999,
save before separate-process original evaluator. Original evaluator reports all
metrics. Compare DreamSim C11-C00 and each arm against its original result.
At most2 A6000 GPUs, 24h each (48 GPU-hour allocation ceiling). No extra repeats
or scientific phases released. Failure recovery must preserve original attempts.
