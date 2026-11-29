# T05-01 publication refinement (Phase 3D)

Run `python -m tools.t05_01.refine_publication --input results/t05_01/phase3c --output results/t05_01/phase3d` from the repository root. Requires the accepted Phase 3C reporting manifest and all 109 hashed artifacts; the manifest hash is pinned to the audited production input. No training, inference, or input mutation occurs. The output directory must not exist.

The script generates nine refined PDF/PNG pairs from the Phase 3C CSVs, copies six original loss-curve pairs without modification, generates twenty full-width LaTeX tables and the two-column supplementary extension, and records a publication manifest. Copy the generated `sec/` and `figures/` trees into the Overleaf project. Keep `\input{sec/X_suppl_t05_01_extended}` at the end of `sec/X_suppl.tex` after the original supplementary content. Do not change main-manuscript sources. Rendering bytes of regenerated plots may depend on Matplotlib, fonts and PDF timestamps; the six copied curves retain exact hashes. The pinned manifest is intentional for this accepted release, not a generic new-run reporting interface.

Run `python -m pytest tests/test_t05_01_publication.py` with the established HPC pytest startup workaround if needed. The manuscript extension assumes the original CVPR project, including its existing labels and packages. Review float placement after compilation.
