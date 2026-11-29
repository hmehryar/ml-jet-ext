Validation mean and sample SD across seeds 42, 123, and 2026. Historical selected-epoch classification performance. Joint F1 was not logged historically.

| model | task | strategy | E | objective | Acc. (%) | F1 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| clip | alpha_only | S4 | 3 | CE + PhysMAE (0.1) | 43.55 ± 1.84 | 42.49 ± 2.05 |
| clip | alpha_only | S4 | 3 | CE + PhysMAE (0.5) | 43.05 ± 1.34 | 42.50 ± 1.78 |
| clip | alpha_only | S4 | 3 | CE + PhysMAE (1) | 44.05 ± 2.07 | 43.18 ± 2.22 |
| clip | alpha_only | S4 | 3 | CE + Ord (0.1) | 43.76 ± 1.70 | 42.78 ± 2.20 |
| clip | alpha_only | S4 | 3 | CE + Ord (0.5) | 44.17 ± 2.13 | 42.98 ± 2.19 |
| clip | alpha_only | S4 | 3 | CE + Ord (1) | 43.43 ± 1.45 | 42.42 ± 1.80 |
| clip | alpha_only | S4 | 3 | PhysMAE | 14.29 ± 0.00 | 3.57 ± 0.00 |
| clip | alpha_only | S4 | 3 | CE | 43.10 ± 1.88 | 42.40 ± 1.82 |
| clip | q0_only | S4 | 4 | CE + PhysMAE (0.1) | 40.81 ± 0.86 | 40.19 ± 0.83 |
| clip | q0_only | S4 | 4 | CE + PhysMAE (0.5) | 41.50 ± 2.06 | 41.20 ± 1.82 |
| clip | q0_only | S4 | 4 | CE + PhysMAE (1) | 41.45 ± 2.39 | 41.21 ± 2.31 |
| clip | q0_only | S4 | 4 | CE + Ord (0.1) | 41.86 ± 2.33 | 41.12 ± 2.46 |
| clip | q0_only | S4 | 4 | CE + Ord (0.5) | 40.24 ± 1.49 | 39.82 ± 1.05 |
| clip | q0_only | S4 | 4 | CE + Ord (1) | 40.83 ± 1.66 | 40.37 ± 1.28 |
| clip | q0_only | S4 | 4 | PhysMAE | 20.00 ± 0.00 | 6.67 ± 0.00 |
| clip | q0_only | S4 | 4 | CE | 41.24 ± 1.61 | 40.27 ± 1.52 |
| siglip | alpha_only | S3 | 2 | CE + PhysMAE (0.1) | 37.29 ± 5.78 | 36.95 ± 6.14 |
| siglip | alpha_only | S3 | 2 | CE + PhysMAE (0.5) | 37.74 ± 5.79 | 37.85 ± 4.91 |
| siglip | alpha_only | S3 | 2 | CE + PhysMAE (1) | 39.45 ± 2.61 | 40.08 ± 2.58 |
| siglip | alpha_only | S3 | 2 | CE + Ord (0.1) | 41.29 ± 6.88 | 40.33 ± 6.38 |
| siglip | alpha_only | S3 | 2 | CE + Ord (0.5) | 37.81 ± 7.90 | 37.72 ± 7.85 |
| siglip | alpha_only | S3 | 2 | CE + Ord (1) | 40.02 ± 5.03 | 39.63 ± 4.49 |
| siglip | alpha_only | S3 | 2 | PhysMAE | 22.43 ± 14.10 | 14.35 ± 18.68 |
| siglip | alpha_only | S3 | 2 | CE | 36.88 ± 6.12 | 36.32 ± 5.91 |
| siglip | q0_only | S4 | 4 | CE + PhysMAE (0.1) | 34.07 ± 5.13 | 32.66 ± 4.80 |
| siglip | q0_only | S4 | 4 | CE + PhysMAE (0.5) | 38.76 ± 5.62 | 38.36 ± 5.56 |
| siglip | q0_only | S4 | 4 | CE + PhysMAE (1) | 38.33 ± 6.27 | 37.89 ± 6.03 |
| siglip | q0_only | S4 | 4 | CE + Ord (0.1) | 39.36 ± 4.30 | 38.50 ± 3.96 |
| siglip | q0_only | S4 | 4 | CE + Ord (0.5) | 37.48 ± 4.71 | 36.48 ± 4.36 |
| siglip | q0_only | S4 | 4 | CE + Ord (1) | 37.12 ± 4.91 | 35.85 ± 4.15 |
| siglip | q0_only | S4 | 4 | PhysMAE | 20.00 ± 0.00 | 6.67 ± 0.00 |
| siglip | q0_only | S4 | 4 | CE | 35.57 ± 5.32 | 34.56 ± 5.10 |
