Validation mean and sample SD across seeds 42, 123, and 2026. Original selected-epoch objectives; values from different loss formulations are not directly comparable.

| model | task | strategy | E | objective | Train objective | Val. objective | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clip | alpha_only | S4 | 3 | CE + PhysMAE (0.1) | 1.2419 ± 0.0506 | 1.3222 ± 0.0361 | 59.3 ± 16.5 |
| clip | alpha_only | S4 | 3 | CE + PhysMAE (0.5) | 1.3230 ± 0.0586 | 1.3852 ± 0.0481 | 100.7 ± 76.4 |
| clip | alpha_only | S4 | 3 | CE + PhysMAE (1) | 1.4152 ± 0.0551 | 1.4804 ± 0.0469 | 48.7 ± 17.2 |
| clip | alpha_only | S4 | 3 | CE + Ord (0.1) | 1.2631 ± 0.0632 | 1.2999 ± 0.0549 | 84.7 ± 82.6 |
| clip | alpha_only | S4 | 3 | CE + Ord (0.5) | 1.2914 ± 0.0520 | 1.3389 ± 0.0424 | 62.3 ± 28.9 |
| clip | alpha_only | S4 | 3 | CE + Ord (1) | 1.3102 ± 0.0703 | 1.3940 ± 0.0394 | 56.3 ± 20.6 |
| clip | alpha_only | S4 | 3 | PhysMAE | 0.2859 ± 0.0000 | 0.2857 ± 0.0000 | 1.0 ± 0.0 |
| clip | alpha_only | S4 | 3 | CE | 1.2858 ± 0.0886 | 1.3136 ± 0.0553 | 85.7 ± 97.5 |
| clip | q0_only | S4 | 4 | CE + PhysMAE (0.1) | 1.2335 ± 0.0414 | 1.3452 ± 0.0256 | 146.0 ± 54.8 |
| clip | q0_only | S4 | 4 | CE + PhysMAE (0.5) | 1.3380 ± 0.0731 | 1.4631 ± 0.0606 | 126.7 ± 51.3 |
| clip | q0_only | S4 | 4 | CE + PhysMAE (1) | 1.4780 ± 0.0256 | 1.6020 ± 0.0780 | 130.3 ± 45.2 |
| clip | q0_only | S4 | 4 | CE + Ord (0.1) | 1.2545 ± 0.0440 | 1.3035 ± 0.0608 | 130.3 ± 50.7 |
| clip | q0_only | S4 | 4 | CE + Ord (0.5) | 1.2686 ± 0.0558 | 1.3980 ± 0.0422 | 138.3 ± 48.3 |
| clip | q0_only | S4 | 4 | CE + Ord (1) | 1.3293 ± 0.0365 | 1.4637 ± 0.0324 | 150.7 ± 57.3 |
| clip | q0_only | S4 | 4 | PhysMAE | 0.3002 ± 0.0001 | 0.3000 ± 0.0000 | 1.0 ± 0.0 |
| clip | q0_only | S4 | 4 | CE | 1.2146 ± 0.0351 | 1.3034 ± 0.0195 | 152.3 ± 44.5 |
| siglip | alpha_only | S3 | 2 | CE + PhysMAE (0.1) | 0.9616 ± 0.8510 | 5.7419 ± 7.4550 | 68.7 ± 100.8 |
| siglip | alpha_only | S3 | 2 | CE + PhysMAE (0.5) | 0.5534 ± 0.6920 | 7.6557 ± 8.1613 | 57.3 ± 63.9 |
| siglip | alpha_only | S3 | 2 | CE + PhysMAE (1) | 0.9435 ± 0.7253 | 3.3606 ± 3.0603 | 18.7 ± 4.9 |
| siglip | alpha_only | S3 | 2 | CE + Ord (0.1) | 1.2872 ± 0.0472 | 1.4180 ± 0.2481 | 15.7 ± 6.5 |
| siglip | alpha_only | S3 | 2 | CE + Ord (0.5) | 1.2089 ± 0.2410 | 1.7827 ± 0.6457 | 16.3 ± 9.7 |
| siglip | alpha_only | S3 | 2 | CE + Ord (1) | 1.1979 ± 0.1089 | 1.6639 ± 0.2799 | 12.7 ± 3.5 |
| siglip | alpha_only | S3 | 2 | PhysMAE | 0.2326 ± 0.0943 | 0.2342 ± 0.0891 | 37.3 ± 62.9 |
| siglip | alpha_only | S3 | 2 | CE | 0.8263 ± 0.4996 | 2.5397 ± 0.9531 | 17.3 ± 6.5 |
| siglip | q0_only | S4 | 4 | CE + PhysMAE (0.1) | 1.3930 ± 0.1570 | 1.5454 ± 0.1632 | 81.0 ± 80.2 |
| siglip | q0_only | S4 | 4 | CE + PhysMAE (0.5) | 1.4546 ± 0.0705 | 1.5203 ± 0.1523 | 100.0 ± 73.0 |
| siglip | q0_only | S4 | 4 | CE + PhysMAE (1) | 1.5445 ± 0.0607 | 1.6885 ± 0.2233 | 137.7 ± 95.0 |
| siglip | q0_only | S4 | 4 | CE + Ord (0.1) | 1.2925 ± 0.0570 | 1.3750 ± 0.1172 | 123.7 ± 81.9 |
| siglip | q0_only | S4 | 4 | CE + Ord (0.5) | 1.3762 ± 0.0904 | 1.4864 ± 0.1640 | 87.7 ± 51.7 |
| siglip | q0_only | S4 | 4 | CE + Ord (1) | 1.4432 ± 0.0585 | 1.5895 ± 0.1980 | 141.7 ± 97.6 |
| siglip | q0_only | S4 | 4 | PhysMAE | 0.3001 ± 0.0000 | 0.3000 ± 0.0000 | 1.0 ± 0.0 |
| siglip | q0_only | S4 | 4 | CE | 1.3403 ± 0.1460 | 1.4992 ± 0.1804 | 130.3 ± 85.2 |
