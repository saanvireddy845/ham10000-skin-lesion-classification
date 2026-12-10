# Skin lesion classification with HAM10000

This project uses PyTorch to fine-tune ResNet-18 on 10,015 dermoscopic images from HAM10000. Given one image, the model ranks seven possible lesion types. The question I wanted to explore was how well it could recognize the less common types when most of the training images show melanocytic nevi.

## How the experiment works

HAM10000 includes multiple photographs of some lesions. I use `lesion_id` to keep those photographs together when splitting the data. Otherwise, the model could train on one view of a mole and be tested on another view of the same mole. Using a random seed of 42, the split assigns roughly 70% of lesions to training, 15% to validation, and 15% to testing, with each diagnosis represented in all three sets.

The notebook starts with ImageNet weights and replaces the final layer of ResNet-18 with seven outputs. Images are resized to 224 × 224 pixels. During training, random flips vary their orientation, and weighted cross-entropy gives rarer labels more influence. Training runs for eight epochs using AdamW, a learning rate of 0.0001, and batches of 32 images.

## Results from the 8-epoch run

The split contained 7,002 training images, 1,532 validation images, and 1,481 test images. Epoch 8 had the highest validation macro-F1 (0.704). I used that checkpoint for the test results below.

| Model | Test accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| Always predict melanocytic nevi | 66.98% | 0.115 | 14.29% |
| ResNet-18 | 81.57% | 0.663 | 66.13% |

Predicting nevi for every image already gets 992 of the 1,481 test images right. Macro-F1 gives each of the seven classes equal weight, which makes the improvement from 0.115 to 0.663 particularly informative here.

| Lesion type | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Actinic keratoses and intraepithelial carcinoma | 0.50 | 0.65 | 0.57 | 46 |
| Basal cell carcinoma | 0.61 | 0.72 | 0.66 | 71 |
| Benign keratosis-like lesions | 0.67 | 0.62 | 0.64 | 168 |
| Dermatofibroma | 1.00 | 0.45 | 0.62 | 20 |
| Melanoma | 0.58 | 0.53 | 0.56 | 165 |
| Melanocytic nevi | 0.91 | 0.92 | 0.92 | 992 |
| Vascular lesions | 0.64 | 0.74 | 0.68 | 19 |

Melanocytic nevi were the easiest class for the model, with an F1 of 0.92. Melanoma had the lowest F1 (0.56). The model recognized about 53% of the 165 melanoma images, so it missed nearly half of them. For dermatofibroma, every prediction was correct, but the model identified only 9 of the 20 examples. That distinction is easy to miss if you look at precision alone.

## Follow-up experiment

The first run reached its best validation macro-F1 at the final epoch. Would a longer run improve recognition across the seven classes?

The [20-epoch experiment](HAM10000_experiment_2.ipynb) uses the same ResNet-18 architecture and lesion split. It extends the training budget to 20 epochs and halves the learning rate when validation macro-F1 plateaus. It tracks validation accuracy and melanoma recall alongside macro-F1 so a gain on the common classes can be checked against performance on melanoma. Results for this run are pending.

## Run the notebook

1. Download [HAM10000.ipynb](HAM10000.ipynb) and upload it to [Google Colab](https://colab.research.google.com/).
2. Choose a GPU under **Runtime → Change runtime type**.
3. Run the cells in order. The first cell downloads the dataset and displays one image from each class.
4. After evaluation, run the final cell to see the top three predictions for a held-out image and download `ham10000_results.zip`.

The ZIP includes the trained checkpoint (`resnet18.pt`), the baseline comparison (`comparison.csv`), per-class scores (`class_metrics.csv`), and the confusion matrix (`confusion_matrix.png`). It also records the split assignments and validation score for each epoch.

## Dataset

The seven labels are melanocytic nevi (`nv`), melanoma (`mel`), benign keratosis-like lesions (`bkl`), basal cell carcinoma (`bcc`), actinic keratoses and intraepithelial carcinoma (`akiec`), dermatofibroma (`df`), and vascular lesions (`vasc`).

HAM10000 was published by Philipp Tschandl, Cliff Rosendahl, and Harald Kittler in 2018. [Original dataset](https://doi.org/10.7910/DVN/DBW86T) · [Kaggle copy used by the notebook](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

This is a coursework experiment on dermoscopic images. Its evaluation is limited to HAM10000, and its scores should not be used for clinical diagnosis.

