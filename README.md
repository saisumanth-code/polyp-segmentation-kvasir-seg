# Polyp Segmentation on Kvasir-SEG: Comparing U-Net and SegFormer-B0 with Agent-Tuned Composite Loss

Sai Sumanth, Roll No. 2401AI11. Machine Learning project (semantic segmentation).

Binary polyp segmentation on the public Kvasir-SEG dataset. Two architecturally different models (CNN U-Net with a ResNet-18 encoder,
and the hierarchical-transformer SegFormer-B0) are trained under an identical pipeline, compared with classical baselines, seven loss
functions and a composite loss whose weights are searched by an Optuna agent. All selection uses the validation split only.

## Folder structure
```
README.md            this file
requirements.txt     python packages
configs/             splits.json (fixed 80/10/10 split, seed 42), hparams.json (settings used), final_config.example.json
data/                put Kvasir-SEG here (see data/README.txt); images are not redistributed
notebooks/           01_EDA.ipynb  (exploratory data analysis only; trains nothing)
src/                 all code: data.py, metrics.py, losses.py, models.py, infer.py, train.py, agent.py,
                     baseline_traditional.py, evaluate.py, aggregate.py, make_figures.py, stats.py,
                     profile_models.py, run_experiments.py, run_all.py
results/             one json per experiment (val + test metrics, confusion matrix), summary.md, dataset_stats.json,
                     complexity.json, confusion-matrix and failure-case images, figures/ (report figures)
logs/                complete trial logs of both search agents (agent_loss_*_trials.csv, agent_thr_*.csv) and the chosen weights
models/              (empty) trained weights are not stored; the commands below re-create them
report/ slides/      final report PDF and presentation
```

## Setup
```
python -m venv venv
venv\Scripts\activate            (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
Download Kvasir-SEG (https://datasets.simula.no/kvasir-seg/) and unzip it into `data/Kvasir-SEG/` so that `images/` and `masks/` exist.
Always run commands **from the project root**. A GPU is strongly recommended (one training epoch took about 4 minutes on a laptop CPU
at 192 px). The code uses a GPU automatically when one is available.

## Reproducing the experiments (each stage is resumable; finished runs are skipped)
```
python src/run_experiments.py prep                        # split, dataset statistics, parameters / FLOPs / inference time
python src/run_experiments.py baseline                    # Otsu, K-means, SLIC + Random Forest
python src/run_experiments.py models --epochs 12          # U-Net vs SegFormer-B0, BCE + Dice
python src/run_experiments.py losses --epochs 12          # 7 individual losses x 2 models
python src/run_experiments.py agent_loss                  # Optuna agent for composite-loss weights  -> logs/agent_loss_*
python src/run_experiments.py composite --epochs 12       # agent weights vs manual weights
python src/run_experiments.py improve --epochs 12         # improvements one at a time and cumulative, TTA, post-processing
python src/run_experiments.py final --final_epochs 30     # 3 seeds per model + ensemble (thresholds chosen by agent on validation)
python src/run_experiments.py tables                      # results/summary.md (mean +- std where several seeds exist)
python src/make_figures.py                                # results/figures/*.png
```
Single model, single run: `python src/train.py --model segformer --loss "bce=1,dice=1" --epochs 12 --seed 0 --tag demo`
then `python src/evaluate.py --name demo --runs runs/demo`.

## Data-leakage controls
* One fixed split (`configs/splits.json`, seed 42) is used by every experiment.
* `train.py` picks the best epoch with validation mIoU. Both agents (`agent.py`) read training/validation data only.
* `evaluate.py` is the only place test labels are read; thresholds and post-processing values come from validation.
* Test metrics were computed for every run so that results could be tabulated; no choice of model, loss or threshold was based on them.

## Settings and seeds
See `configs/hparams.json`. Seeds 0, 1, 2 are used for the final runs; the split seed is 42. GPU kernels are not bit-exact, so rerunning
gives results that agree closely but not digit-for-digit (the same configuration varied by up to about 0.015 test mIoU between two
single runs in this project).

## Environment
Python 3.10+, PyTorch, segmentation-models-pytorch, transformers, optuna. Record your versions with `pip freeze > env_versions.txt`.
Pretrained weights are downloaded automatically (ResNet-18 ImageNet via segmentation-models-pytorch, MiT-B0 from `nvidia/mit-b0`).

## Dataset and licence
Kvasir-SEG: D. Jha et al., "Kvasir-SEG: A Segmented Polyp Dataset", MMM 2020. Check the dataset page for its terms of use.
