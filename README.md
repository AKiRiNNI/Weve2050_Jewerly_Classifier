# Weve2050_Jewelry_Classifier

Jewelry SKU Classifier for Weve2050

## Goal

This project develops a machine learning model that identifies handmade jewelry SKUs from images when barcode information is unavailable.

Inventory management for handmade jewelry can be difficult because visually similar items may not have barcodes or easily searchable identifiers. The classifier is designed to help retail associates recognize the correct SKU quickly in situations such as:

- Updating inventory after checkout
- Looking up inventory while responding to customer inquiries
- Checking whether an SKU already exists when new stock arrives
- Identifying visually similar jewelry items that are difficult to distinguish manually

## Core Classification Features

The classifier is expected to:

- Identify the most likely SKU from an image
- Recommend the Top-3 most likely SKU candidates
- Allow the user to start a new SKU search

## Inventory Features

After an SKU is identified, the application may also allow the user to:

- View SKU information
- View current inventory
- Add a new SKU
- Update SKU information
- Increase or decrease inventory quantity
- Delete an SKU

## Proposed Machine Learning Approach

The initial baseline will use 1-NN on image features extracted from a pretrained vision model. The primary approach will use a pretrained image encoder with a linear classification layer to predict jewelry SKUs.

The project will evaluate both Top-1 and Top-3 classification accuracy, with particular attention to visually similar jewelry items and variations in lighting, angle, and reflections.

## Current Implementation

The project currently contains 10 SKU classes. A frozen ImageNet-pretrained
ResNet50 converts each image into a 2,048-dimensional embedding. Experiments
compare cosine 1-nearest neighbor with a logistic-regression linear probe using
four-fold stratified cross-validation and a separately captured robustness set.

Training-time image augmentation improved the linear probe's independent-test
Top-1 accuracy from 55% to 75% and Top-3 accuracy from 95% to 100% on 20 images
from SKU_09 and SKU_10.

## Reproduce the Experiments

```bash
source .venv/bin/activate
pip install -r requirements.txt

python3 src/extract_embeddings.py
python3 src/evaluate_embeddings.py

python3 src/extract_embeddings.py \
  --image-root data/robustness_test \
  --output robustness_embeddings.npz
python3 src/evaluate_independent_test.py

python3 src/extract_embeddings.py \
  --augmentations-per-image 8 \
  --output augmented_embeddings.npz
python3 src/evaluate_independent_test.py \
  --train-embeddings augmented_embeddings.npz \
  --result-prefix augmented_independent
```

## Top-3 Prediction Demo

Run the final augmented linear probe on a new JPG, PNG, or HEIC image:

```bash
python3 src/predict.py path/to/image.jpg
```

The command prints the three most likely SKU labels and their model scores.

## Data availability

The raw inventory photographs are private and are not distributed in this
repository. Dataset composition, collection, labeling, evaluation splits, and
limitations are documented in [DATA_CARD.md](DATA_CARD.md). Aggregate metrics,
predictions, confusion matrices, and report-ready plots are available in
`results/`.
