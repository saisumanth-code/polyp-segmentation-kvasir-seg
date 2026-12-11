# Polyp Segmentation on Kvasir-SEG

Semantic segmentation project comparing **U-Net with a ResNet-18 encoder** and **SegFormer-B0** for detecting polyps in colonoscopy images. The project also evaluates traditional image-processing baselines, compares segmentation loss functions, and uses Optuna search agents to tune selected settings.

## Project overview

For each input colonoscopy image, a model predicts a pixel-level mask that labels polyp and background. The experiments use the Kvasir-SEG dataset and a fixed 80/10/10 train, validation, and test split (seed 42). Images are resized to 192 × 192 and normalized with ImageNet mean and standard deviation.

The same data split and training pipeline are used to compare the models. Validation data is used for selecting epochs and tuning thresholds. Test results are reported for evaluation and are not used to choose configurations.

## Models and experiments

- **U-Net + ResNet-18:** convolutional encoder-decoder segmentation model, initialized with ImageNet encoder weights.
- **SegFormer-B0:** transformer-based segmentation model using the MiT-B0 encoder and an MLP segmentation head.
- **Traditional baselines:** Otsu thresholding, K-means, SLIC with Random Forest, and an agent-tuned Random Forest variant.
- **Loss comparison:** BCE, Dice, Boundary, Focal, Focal Tversky, Lovasz, and Tversky losses, followed by composite-loss experiments.
- **Agent-assisted tuning:** an Optuna TPE search explores normalized weights for a composite loss using validation mIoU. A second search selects inference threshold and post-processing settings from validation data.
- **Additional experiments:** augmentation, CLAHE, encoder freezing, test-time augmentation, post-processing, and multi-seed final runs.

## Results

The final model comparison below reports mean and standard deviation across three runs (seeds 0, 1, and 2), from `results/summary.md`.

| Final configuration | Test mIoU | Test Dice | Polyp IoU |
| --- | ---: | ---: | ---: |
| SegFormer-B0 | 0.8462 ± 0.0009 | 0.9137 ± 0.0005 | 0.7489 ± 0.0017 |
| U-Net + ResNet-18 | 0.8323 ± 0.0035 | 0.9048 ± 0.0022 | 0.7259 ± 0.0047 |

In these final multi-seed runs, SegFormer-B0 achieved the higher mean mIoU. The highest mIoU among the reported single-run loss experiments was 0.8568 for SegFormer-B0 with BCE loss; that single run is separate from the three-seed final comparison above. See `results/summary.md` and `results/figures/` for the full experiment results and plots.

## Repository structure

```text
configs/       Fixed data split and experiment settings
data/          Dataset location instructions; dataset files are not included
logs/          Optuna trial logs and selected agent settings
models/        Reserved for trained weights (weights are not included)
notebooks/     Exploratory data analysis notebook
report/        Project report
results/       Metrics, summaries, figures, and evaluation outputs
slides/        Project presentation
src/           Data, model, training, evaluation, agent, and plotting code
requirements.txt
```

## Setup

Use Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Download Kvasir-SEG from the dataset source at <https://datasets.simula.no/kvasir-seg/>. Place the extracted `images/` and `masks/` directories under `data/Kvasir-SEG/`, following `data/README.txt`. Dataset images and masks are not included in this repository. Pretrained encoder weights are downloaded by the model libraries when needed.

## Run the experiments

Run commands from the project root. The experiment runner supports resumable stages:

```bash
python src/run_experiments.py prep
python src/run_experiments.py baseline
python src/run_experiments.py models --epochs 12
python src/run_experiments.py losses --epochs 12
python src/run_experiments.py agent_loss
python src/run_experiments.py composite --epochs 12
python src/run_experiments.py improve --epochs 12
python src/run_experiments.py final --final_epochs 30
python src/run_experiments.py tables
python src/make_figures.py
```

Training from scratch can take substantial time; a CUDA-capable GPU is recommended. Run `python src/run_experiments.py --help` for the available stages and options.

## Reproducibility and data handling

- The fixed split is stored in `configs/splits.json` and uses seed 42.
- The final model runs use seeds 0, 1, and 2; training settings are documented in `configs/hparams.json`.
- Best epochs and agent-selected settings use validation metrics.
- Dataset files and trained model weights are excluded; download the dataset separately and train the models to recreate weights.

## Author

Sai Sumanth · 2401AI11
