# When the target is still in the input

Code for the paper

> **When the target is still in the input: how added corruptions change what masked pretraining learns in medical imaging**
> Tirthajit Baruah, Sagar Kumar, Punit Rathore (Indian Institute of Science, Bengaluru)
> arXiv: https://arxiv.org/abs/XXXX.XXXXX

A small vision transformer (ViT-Tiny) learns to restore patch-corrupted images under a single loss.
Masking (erase) is combined with a second corruption (noise, rotation, or an unchanged copy of the patch)
on half of the images (a *Mix*), and a *dilution control* (the copy at rate 0) separates seeing masking
less often from the added corruption's own objective. The encoders are compared by frozen readouts
(k-NN, linear probes, a frozen linear segmentation head) and by fine-tuning, on CT (OrganAMNIST,
MosMedPlus), MRI (Promise12), retinal OCT (OCTMNIST) and fetal ultrasound (FHPsAOP). The initial
experiments of Appendix E ran on CIFAR-10, Tiny ImageNet and OrganAMNIST.

## Contents

| File | What it does |
|---|---|
| `train.py` | Pretrains one encoder: corruptions, schemes, heads, losses, per-corruption gradient logs, PCGrad |
| `evaluate_ckpt.py` | Evaluates a finished classification run: probes, fine-tuning (1%, 10%, 100% of the labels), whitened k-NN with the effective rank; random-init floors |
| `seg_eval.py` | Evaluates a segmentation run: frozen linear head and fine-tuning (10%, 100% of the images); floors |
| `launch.py` | Every experiment's job list, queued over GPUs; resumable, with `--dry-run` |
| `solvability_probe.py` | Local restorers: what a small network undoes from one corrupted patch, alone or with a border |
| `make_paper_assets.py` | The paper's tables, figures and in-text numbers, from the runs' outputs |
| `initial_experiments.py` | The numbers of Appendix E (Table 7) |
| `smoke_test.py` | Unit and end-to-end checks on synthetic data |
| `tfpp2d/` | Model, corruptions and schemes, data loaders, evaluation, job lists (`phase1.py`, `phase2.py`, `phase3.py`, `main_study.py`), paths, statistics |

## 1. Install

Python 3.9 or later. Install PyTorch for your hardware first (https://pytorch.org/get-started/locally/), then

```bash
pip install -r requirements.txt
```

## 2. Data and output folders

Two folders, set once in `paths.json` next to the code, hold everything that is not code:

```bash
cp paths.example.json paths.json     # then edit data_root and out_root
python -m tfpp2d.paths               # prints both folders and where each dataset was found
```

- `data_root` holds one subfolder per dataset: `cifar/`, `tinyimagenet/`, `medmnist/` (MedMNIST+ files
  such as `organamnist_64.npz` and `octmnist_64.npz`) and `medsegbench/` (`promise12_512.npz`,
  `fhpsaop_512.npz`, `mosmedplus_512.npz`). A missing dataset is downloaded on first use: CIFAR-10 through
  torchvision, Tiny ImageNet from cs231n.stanford.edu, MedMNIST+ and MedSegBench from Zenodo (MedSegBench
  files with their MD5 checked).
- `out_root` holds `runs/`, `reports/` and `cache/` (the converted datasets). Relative paths in every
  command below resolve under it.

Environment variables override the file: `TFPP_DATA`, `TFPP_OUT`, `TFPP_CACHE`, and `TFPP_PATHS` for
another paths file.

## 3. Check the installation

```bash
python smoke_test.py --device cuda        # a few minutes on a GPU; drop --device for CPU (about fifteen)
python smoke_test.py --datasets organamnist64,octmnist64,msb_promise12,msb_fhpsaop,msb_mosmedplus
```

Each prints one line per check and must end with `ALL CHECKS PASSED`. The second command also downloads
(or reads) and converts the medical datasets.

## 4. The main study (Sections 3 and 4, Appendices A to D)

Every launcher command prints `N jobs: D already done, R to run` first; a stopped queue resumes where it
left off. The counts below are for an empty output root. Use `--gpus` and `--per-gpu` to fit your machine;
`--dry-run` prints the commands without running them. In our runs a pretraining job took 0.3 to 1.2 hours
with three or four jobs sharing one GPU.

```bash
# OrganAMNIST: erase and rotation alone (21 jobs), then noise alone and the noise and rotation Mixes (15 jobs)
python launch.py --phase 1 --dataset organamnist64 --subset erase,rotate --gpus 0,1 --per-gpu 3
python launch.py --phase 3 --subset organ --gpus 0,1 --per-gpu 3
# Promise12, FHPsAOP and MosMedPlus: six arms each, 3 seeds (54 jobs)
python launch.py --phase seg --subset erase,noise,rotate,erase+noise_mix,erase+rotate_mix,mim --gpus 0,1 --per-gpu 2
# the copy controls on all five sets and every OCTMNIST arm (45 jobs)
python launch.py --phase main --gpus 0,1 --per-gpu 3
# evaluations: fine-tuning, whitened k-NN and random-init floors (classification); seg_eval.py (segmentation)
python launch.py --phase maineval --gpus 0,1 --per-gpu 2
# local restorers on OrganAMNIST's rotation (about a minute per row; two rows: patch alone, with a border)
python solvability_probe.py --dataset organamnist64 --keys rotate_n4_p0.3
# tables, figures and numbers (Figure 1 reads example images from the data root)
python make_paper_assets.py --paper paper
```

`make_paper_assets.py` ends with `wrote <...>/paper/generated: ... numbers, ... tables; 3 figures in
<...>/paper/figures`. The last section of `paper/generated/summary.md` lists anything still missing and
reads `nothing: every arm the paper needs has results` when all runs and evaluations are done.

## 5. The initial experiments (Appendix E)

```bash
python launch.py --phase 0 --subset heads --gpus 0,1 --per-gpu 3            # 20 jobs: the head factorial, 5 seeds
python launch.py --phase 0b --subset mim --gpus 0,1 --per-gpu 3             # 9 jobs: erase 75% of 4-px patches
python launch.py --phase 1 --gpus 0,1 --per-gpu 3                           # 60 jobs: strengths on CIFAR-10
python launch.py --phase 1 --dataset tinyimagenet --gpus 0,1 --per-gpu 3    # 39 jobs
python launch.py --phase 1 --dataset organamnist64 --gpus 0,1 --per-gpu 3   # 39 jobs (21 done in section 4)
python launch.py --phase 1b --subset noise --gpus 0 --per-gpu 3             # 9 jobs: the weak end of the noise curve
python launch.py --phase 2 --gpus 0,1 --per-gpu 3                           # 69 jobs: five pairs, five schemes
python launch.py --phase 3 --gpus 0,1 --per-gpu 3                           # 93 jobs: shares, remedies (15 done in section 4)
# 10%-label fine-tuning, the readout of the strength and scheme comparisons
python launch.py --phase eval --eval-roots runs/phase0 --match "p0_heads_loc0_rot0_*" --tasks ft10 --gpus 0,1 --per-gpu 3
python launch.py --phase eval --eval-roots runs/phase0b --match "p0b_mim_mlp_*" --tasks ft10 --gpus 0,1 --per-gpu 3
python launch.py --phase eval --tasks ft10 --gpus 0,1 --per-gpu 3 --eval-roots \
    runs/phase1,runs/phase1b,runs/phase1_tinyimagenet,runs/phase1_organamnist64,runs/phase2,runs/phase2_tinyimagenet,runs/phase2_organamnist64
python initial_experiments.py                                               # -> reports/initial_experiments.md
```

## 6. Where each result comes from

| In the paper | Output | Written by |
|---|---|---|
| Table 1 | `paper/generated/tab_main.tex` | `make_paper_assets.py` |
| Figure 1 | `paper/figures/fig_corruptions.pdf` | `make_paper_assets.py` (needs the data root) |
| Figure 2 | `paper/figures/fig_decomp.pdf` | `make_paper_assets.py` |
| Figure 3 | `paper/figures/fig_labels.pdf` | `make_paper_assets.py` |
| Tables 3, 4, 5 (Appendix C) | `tab_decomp_all.tex`, `tab_grad.tex`, `tab_rank.tex` | `make_paper_assets.py` |
| Table 6 (Appendix D) | `tab_other.tex` | `make_paper_assets.py` |
| Table 7 (Appendix E) | `reports/initial_experiments.md` | `initial_experiments.py` |
| Numbers in the text | `paper/generated/numbers.tex` (`\res{key}`), listed in `numbers.txt` | `make_paper_assets.py` |

All intervals are 95% t-intervals over seeds, and every change is paired by seed. The settings of
Table 2 are the defaults of `train.py`, `evaluate_ckpt.py` and `seg_eval.py` with the arguments in the job
lists of `tfpp2d/`.

## Citation

```bibtex
@article{baruah2026target,
  title   = {When the target is still in the input: how added corruptions change what masked pretraining learns in medical imaging},
  author  = {Baruah, Tirthajit and Kumar, Sagar and Rathore, Punit},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

MIT; see `LICENSE`. The datasets keep their own licences.
