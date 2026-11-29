Validation mean and sample SD across seeds 42, 123, and 2026. Standardized validation losses in nats; missing entries are not applicable.

| kind | system | Alpha CE | Q0 CE | Joint NLL |
| --- | --- | --- | --- | --- |
| joint_system | CLIP joint | 1.3463 ± 0.0168 | 1.3367 ± 0.0239 | 2.6830 ± 0.0294 |
| joint_system | SigLIP joint | 1.3452 ± 0.0220 | 1.3394 ± 0.0432 | 2.6846 ± 0.0613 |
| joint_system | CLIP α + CLIP Q0 | 1.3116 ± 0.0425 | 1.3397 ± 0.0672 | 2.6512 ± 0.1025 |
| joint_system | CLIP α + SigLIP Q0 | 1.3116 ± 0.0425 | 1.3600 ± 0.1152 | 2.6716 ± 0.1158 |
| joint_system | SigLIP α + CLIP Q0 | 1.4081 ± 0.2455 | 1.3397 ± 0.0672 | 2.7477 ± 0.2426 |
| joint_system | SigLIP α + SigLIP Q0 | 1.4081 ± 0.2455 | 1.3600 ± 0.1152 | 2.7681 ± 0.2185 |
| specialist | clip_alpha | 1.3116 ± 0.0425 | — | — |
| specialist | clip_q0 | — | 1.3397 ± 0.0672 | — |
| specialist | siglip_alpha | 1.4081 ± 0.2455 | — | — |
| specialist | siglip_q0 | — | 1.3600 ± 0.1152 | — |
