# CXR Image-Text Robustness

This repository contains the experimental code for the paper:

**Adversarial Robustness of Medical Image-Text Fusion for Chest X-ray Classification under Joint Attacks**

The project studies binary chest X-ray abnormality classification using paired frontal/lateral radiographs and report-derived text. It compares unimodal image and text models with several late-fusion multimodal models, and evaluates their behavior under clean inputs, image attacks, text perturbations, joint image-text attacks, and adversarially trained variants.

## Main Components

- **Image-only model (MI):** two-view chest X-ray classifier using frontal and lateral radiographs.
- **Text-only model (MT):** report-text classifier based on a BioClinicalBERT encoder.
- **Multimodal fusion models:** equal late fusion, globally weighted late fusion, and dynamic fusion.
- **Image attacks:** FGSM and PGD perturbations.
- **Text attacks:** token-level synonym replacement and token deletion.
- **Joint attacks:** coordinated image and text perturbations applied to the same sample.
- **Defense experiments:** adversarially trained unimodal and multimodal variants.

## Repository Structure

```text
.
|-- attacks/                 # Image and text attack implementations
|-- models/                  # Image, text, and multimodal fusion models
|-- result_picture/          # Scripts for generating paper figures
|-- dataset.py               # Indiana chest X-ray dataset and dataloaders
|-- train_baseline.py        # Training entry point for baseline and defended models
|-- train_dynamic.py         # Training entry point for dynamic fusion
|-- evaluate.py              # Clean and adversarial evaluation
|-- fusion.py                # Dynamic fusion utility
|-- prepare_indiana_dataset.py
|-- split_dataset.py
|-- requirements.txt
```

## Data

The experiments are designed for the Indiana chest X-ray dataset with paired frontal/lateral images and associated radiology report text. Large files are not included in this repository, including:

- image files,
- metadata CSV files,
- pretrained language-model weights,
- trained checkpoints,
- generated result files.

Prepare the dataset and local pretrained BioClinicalBERT files separately before running the scripts. By default, the code expects split metadata files such as `train.csv`, `val.csv`, and `test.csv` under `data/metadata/`.

## Installation

```bash
pip install -r requirements.txt
```

## Example Usage

Train an image-only model:

```bash
python train_baseline.py --model image --image-root /path/to/images
```

Train a text-only model:

```bash
python train_baseline.py --model text --bert-path /path/to/BioClinicalBERT
```

Train a multimodal model:

```bash
python train_baseline.py --model mm_weighted --image-root /path/to/images --bert-path /path/to/BioClinicalBERT
```

Evaluate a model on clean or adversarial settings:

```bash
python evaluate.py \
  --model mm_weighted \
  --checkpoint runs/baseline_mm_weighted/best.pt \
  --image-root /path/to/images \
  --bert-path /path/to/BioClinicalBERT \
  --scenario joint_pgd_synonym
```

## Notes

The labels in the reported experiments are derived from report-associated information. Therefore, results should be interpreted as robustness behavior in a report-derived-label setting rather than as independent clinical diagnosis from raw imaging alone. Text perturbations in this code are controlled token-level corruptions and are not claimed to be clinically validated semantic-preserving attacks.
