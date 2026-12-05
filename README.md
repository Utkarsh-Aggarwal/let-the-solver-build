# Let the Solver Build

Code for **"Let the Solver Build: A Hybrid Pipeline That Removes the Scaling Cliff on JigShape"** by Utkarsh Aggarwal, accepted to the GSR-VLM Workshop at AAAI-27.

Paper: arXiv link coming soon.

[JigShape](https://arxiv.org/abs/2607.27670) is a benchmark of interlocking jigsaw puzzles. Fine-tuned vision-language models solve 90.8% of 4x4 puzzles exactly but none of 12x12 or 16x16. This repository contains a hybrid solver that reads every piece and its tab/blank edges from the layout image, scores candidate seams with the Mahalanobis gradient compatibility (MGC) under hard shape constraints, and assembles the grid with beam search, CP-SAT and local repair. It runs on a CPU and has no learned parameters.

## Results

Exact match (%) on JigShape's official evaluation set (250 puzzles per grid) and on our locked holdout of unseen photos (214 per grid):

| Solver | Set | 4x4 | 8x8 | 12x12 | 16x16 |
|---|---|---|---|---|---|
| Best fine-tuned VLM (JigShape paper) | eval | 90.8 | 0.4 | 0.0 | 0.0 |
| Base solver | eval | 99.2 | 97.6 | 95.2 | 91.2 |
| Portfolio solver | eval | 99.2 | 98.0 | 95.2 | 93.6 |
| Base solver | holdout | 100.0 | 98.6 | 96.7 | 92.1 |
| Portfolio solver | holdout | 100.0 | 98.6 | 97.7 | 95.3 |

The portfolio solver averages 21 s per 16x16 puzzle on a Kaggle CPU. Full metrics with confidence intervals are in [`paper_results/MILESTONE_TEST.md`](paper_results/MILESTONE_TEST.md).

## Setup

Python 3.11 was used.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # solver, evaluation, ablation, stress test
pip install -r requirements-vlm.txt      # optional: seam network and VLM experiments (GPU recommended)
pytest                                   # quick checks; some tests need the dev split
```

## Data

Puzzles are downloaded from the JigShape release on Hugging Face ([ShawnLi02/JigShape-Train](https://huggingface.co/datasets/ShawnLi02/JigShape-Train)) into `data/jigshape/`. This repository ships only the split definitions:

- `data/splits.json` lists the photo IDs of every split: `dev` and `dev2` (design decisions), `model_train` and `cnn_extra` (anything learned), `vlm_A` and `vlm_B` (VLM prompt development and measurement), and `test` (JigShape's official evaluation set).
- `data/holdouts.json` holds the locked holdout `test2`. It was drawn by hashing photo IDs before any experiment on that pool.

All splits are disjoint by photo, and `fetch_data.py` checks this on every call.

```bash
python fetch_data.py --split dev            # 100 photos x 4 grid sizes
python fetch_data.py --split test           # official evaluation set
python fetch_data.py --split test2          # locked holdout
python fetch_data.py --split dev --grids 4 8 --limit 5   # small sample
python fetch_kodak.py                       # Kodak photos for the stress test
```

## Reproducing the paper

Scripts write to `results/`. The numbers reported in the paper are kept separately in `paper_results/`, so rerunning a script never overwrites them.

| Paper | Command |
|---|---|
| Table 1, base solver | `python run_jigshape.py --split test` (and `--split test2`) |
| Table 1, portfolio solver | `python run_jigshape.py --split test --search v2` (and `--split test2`) |
| Table 2, component ablation | `python ablate.py` (dev). Portfolio rows: `python run_jigshape.py --split dev --tag auto`, then `python try2.py` |
| Failure analysis (search vs. scoring) | `python diagnose.py --run results/jigshape/dev_auto --split dev` |
| Table 3a, pair-fit probe (Qwen2.5-VL-3B) | `python pair_probe.py --split vlm_B --grids 4 8 --n 30 --prompts v2 --w 0.001 --out results/pair_probe/B` |
| Table 3b, reading printed IDs | `python vlm_labels_eval.py --split vlm_B --grids 4 8 --n 50 --noreg --gpu --out results/vlm_labels/B1` |
| Table 4 and Appendix E, stress test | `python stress_test.py` and `python stress_test.py --reader robust` |
| Appendix D, seam network sweep | `JIGSAW_DATA=data/jigshape python seamnet_sweep.py --out results/seamnet_sweep` |

Prompt development for the VLM probes used `--split vlm_A`. The VLM and seam-network jobs ran on Kaggle T4 GPUs, and the evaluation-set and holdout runs used Kaggle CPU instances.

**Protocol.** Every design choice was made on `dev` and confirmed on `dev2`. A change was adopted only if, per grid size, it broke at most one solved puzzle and fixed at least as many as it broke. Runs on `test` and `test2` keep scores only, never the names of failed puzzles. Each of those two sets was scored twice, once with the base solver and once with the portfolio solver.

## Layout

```
jigsaw/jigshape.py      layout reader, MGC seam costs, base search (beam + CP-SAT + repair)
jigsaw/search2.py       portfolio search on top of the base solver
jigsaw/robust_reader.py format-independent reader used by the stress test and as a fallback
jigsaw/label_readers.py OCR and VLM readers for printed piece IDs
jigsaw/edge_model.py    learned seam network (negative result in the paper)
jigsaw/render_jigshape.py  JigShape-style renderer for the stress test
paper_results/          score summaries behind every table in the paper
models/seamnet.pt       trained seam network weights
```

## Citation

```bibtex
@misc{aggarwal2027solver,
  title  = {Let the Solver Build: A Hybrid Pipeline That Removes the Scaling Cliff on {JigShape}},
  author = {Aggarwal, Utkarsh},
  note   = {GSR-VLM Workshop at AAAI-27},
  year   = {2027}
}
```

Please also cite JigShape:

```bibtex
@article{li2026jigshape,
  title   = {{JigShape}: Evaluating Visual-Geometric Reasoning in {VLMs} through Jigsaw Puzzles},
  author  = {Li, Shawn and Yang, Wei and Zhong, Jike and Li, Jiate and Yang, Jiawei and Qin, You and Rossi, Ryan and Dernoncourt, Franck and Zimmermann, Roger and Wang, Yue and Tu, Zhengzhong and Ordonez, Vicente and Bansal, Mohit and Zhao, Yue},
  journal = {arXiv preprint arXiv:2607.27670},
  year    = {2026}
}
```

## License

The code is released under the MIT License. JigShape data and the Kodak photos are not included and remain under their own terms.
