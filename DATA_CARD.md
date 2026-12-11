# Jewelry SKU Image Dataset — Data Card

## Dataset summary

This dataset was collected specifically for a proof-of-concept classifier that
identifies handmade jewelry inventory items by SKU. It is not an existing
machine-learning benchmark or a dataset downloaded from Kaggle.

## Contents

- Reference/training set: 49 images from 10 classes (`SKU_01`–`SKU_10`)
- Per-class reference count: five images per class, except `SKU_07` with four
- Independent robustness set: 20 later-captured images
- Robustness classes: 10 images from `SKU_09` and 10 from `SKU_10`

The images include variation in viewing angle, distance, lighting, background,
crop, and reflections. Original phone photographs were converted from HEIC to
high-quality RGB JPEG while retaining their SKU folder labels.

## Collection and annotation

Images were manually collected from real jewelry inventory for this project.
Ground-truth labels were assigned from the known inventory SKU and stored using
one folder per class. The robustness images were captured separately and were
not used for feature scaling, classifier fitting, augmentation, or model
selection.

## Evaluation organization

The 49-image reference set is evaluated with four-fold stratified
cross-validation. A second evaluation trains on all reference images and tests
on the 20-image independent robustness set. Random crop, rotation, flip, and
color augmentations are generated only from reference images and are never
applied to the independent test images.

## Availability

The raw photographs are not published in this repository because they document
private commercial inventory and would substantially increase repository size.
The repository includes the collection/conversion code, model code, aggregate
class counts, evaluation metrics, predictions, and report-ready plots needed to
inspect and reproduce the experimental procedure with an equivalent folder
structure. Access to the original photographs may be provided to course staff
for grading upon request.

## Limitations

The dataset is small, with only four or five reference photographs per class.
The strictly independent test set covers only `SKU_09` and `SKU_10`, so its
accuracy should not be interpreted as independent-test performance across all
10 classes. Jewelry from other stores, cameras, and environments may differ
from this collection.

## Intended use

The dataset is intended for this CS 441 course project and for evaluating a
small-data jewelry SKU recognition workflow. It should not be used for facial
recognition, personal identification, or other unrelated purposes.
