Validation mean and sample SD across seeds 42, 123, and 2026. Original selected-epoch objective, not a common cross-model loss.

| role | objective | Training loss | Validation loss | Selected epoch | Completed epochs |
| --- | --- | --- | --- | --- | --- |
| clip_joint | CE + PhysMAE (0.5) | 2.5932 ± 0.1863 | 2.8990 ± 0.0417 | 66.0 ± 12.3 | 80 ± 0 |
| siglip_joint | CE + Ord (0.5) | 2.7483 ± 0.0850 | 2.8047 ± 0.0665 | 54.0 ± 27.2 | 80 ± 0 |
| clip_alpha | CE + PhysMAE (1) | 1.4152 ± 0.0551 | 1.4804 ± 0.0469 | 48.7 ± 17.2 | 200 ± 0 |
| siglip_alpha | CE + Ord (0.1) | 1.2872 ± 0.0472 | 1.4180 ± 0.2481 | 15.7 ± 6.5 | 200 ± 0 |
| clip_q0 | CE + PhysMAE (1) | 1.4780 ± 0.0256 | 1.6020 ± 0.0780 | 130.3 ± 45.2 | 200 ± 0 |
| siglip_q0 | CE + Ord (0.1) | 1.2925 ± 0.0570 | 1.3750 ± 0.1172 | 123.7 ± 81.9 | 200 ± 0 |
