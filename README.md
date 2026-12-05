# CIFAR-10 Image Classifier: a CNN Written from Scratch in PyTorch

**Live app:** [cifar10-cnn-rr672.streamlit.app](https://cifar10-cnn-rr672.streamlit.app/) (free hosting: if it is asleep, click "Yes, get this app back up" and wait about a minute)

A convolutional neural network, with its training loop written by hand in PyTorch, that sorts small photos into 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). It is compared against two models that only see raw pixels, tested once on 10,000 images it never saw, and served in a Streamlit app where you can try your own photos.

![App screenshot](images/app_screenshot.png)

---

## Table of contents

1. [Key results](#key-results)
2. [The question](#the-question)
3. [Data](#data)
4. [Approach](#approach)
5. [Results](#results)
6. [Where the model goes wrong](#where-the-model-goes-wrong)
7. [What did not work](#what-did-not-work)
8. [The Streamlit app](#the-streamlit-app)
9. [Project structure](#project-structure)
10. [How to run locally](#how-to-run-locally)
11. [What I would do next](#what-i-would-do-next)
12. [What I learned](#what-i-learned)
13. [Tech stack](#tech-stack)

---

## Key results

| Metric | Value |
|---|---|
| **Test accuracy (10,000 unseen images, scored once)** | **88.9%** |
| Validation accuracy of the chosen model | 89.4% |
| Model | 3-block CNN, 307,946 parameters, 1.25 MB on disk |
| Best pixel-only baseline (MLP, 1.7M parameters) | 55.2% validation |
| Train/validation gap without augmentation | 12.6 points (99.8% vs 87.2%) |
| Train/validation gap with augmentation | **2.0 points** (91.3% vs 89.4%) |
| Hardest class / easiest class | cat 75.5% / automobile 95.3% |
| Training time | about 22 minutes per CNN on a 2-core CPU (20 epochs) |

**In one sentence:** convolutions take accuracy from 55% to 87% with 5.5 times fewer parameters than a fully connected network, and data augmentation turns a model that memorizes its training set into one that generalizes, for a final 88.9% on the test set.

---

## The question

How much better is a convolutional neural network than models that see an image as a flat list of pixels, and how much does data augmentation help a small CNN trained from scratch?

This is the first deep-learning project in my portfolio series. The goal was not a record score (state-of-the-art models pass 99% on CIFAR-10 using huge pretrained networks) but to build every part myself: the `Dataset` class, the training loop, the evaluation, and an honest comparison where every number comes from a validation set and the test set is used once.

---

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009): 60,000 color photos of 32x32 pixels in 10 balanced classes.

| Split | Images | Used for |
|---|---|---|
| Training | 45,000 | Fitting the models |
| Validation | 5,000 (stratified, 500 per class) | Every model comparison and decision |
| Test | 10,000 (1,000 per class) | One final score for the chosen model |

![Sample images](images/sample_images.png)

The data is read directly from the original Python pickle files with a custom loader (`src/data.py`), not through `torchvision.datasets`, so the code shows what the files contain: each image is a row of 3,072 bytes (1,024 red, 1,024 green, 1,024 blue values) reshaped to `(3, 32, 32)`. Pixels are scaled to 0 to 1 and normalized per channel with the training-set mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`.

The data files (163 MB) are not in this repository. Download "CIFAR-10 python version" from the link above and unpack it into `data/`.

---

## Approach

Four models, all trained with the same hand-written loop (`src/engine.py`): AdamW (weight decay 5e-4), a one-cycle learning-rate schedule, batch size 128, cross-entropy loss, fixed seed 42.

| Model | What it sees | Parameters | Epochs |
|---|---|---|---|
| Linear (logistic regression) | 3,072 pixel values | 30,730 | 10 |
| MLP (2 hidden layers, 512 and 256, dropout 0.3) | 3,072 pixel values | 1,707,274 | 10 |
| CNN | The image, through 3x3 filters | 307,946 | 20 |
| CNN + augmentation | Randomly shifted and mirrored images | 307,946 | 20 |

**CNN architecture.** Three blocks, each with two 3x3 convolutions (batch normalization and ReLU after each) followed by 2x2 max pooling. Channels grow 32 to 64 to 128 while the image shrinks 32 to 16 to 8 to 4 pixels. Then dropout (0.3) and one linear layer from 2,048 features to 10 classes.

**Augmentation.** Only on training images: a random 32x32 crop from the image padded by 4 pixels (reflect padding), and a random horizontal flip. Every epoch the model sees a slightly different version of each image.

![Augmentation examples](images/augmentation_examples.png)

---

## Results

![Model comparison](images/model_comparison.png)

| Model | Train acc | Validation acc | Gap | Minutes (CPU) |
|---|---|---|---|---|
| Linear | 45.8% | 41.4% | 4.4 | 0.2 |
| MLP | 59.4% | 55.2% | 4.1 | 0.6 |
| CNN | 99.8% | 87.2% | **12.6** | 21.5 |
| **CNN + augmentation** | 91.3% | **89.4%** | **2.0** | 21.8 |

![Learning curves](images/learning_curves.png)

- **Convolutions are the big step.** The MLP has 1.7 million parameters and reaches 55.2%; the CNN has 308,000 and reaches 87.2%. Sharing small filters across the whole image is a much better assumption about images than connecting every pixel to every neuron.
- **Without augmentation the CNN memorizes.** Its training loss falls to 0.014 while validation loss stalls around 0.50 from epoch 15 on. It ends at 99.8% training accuracy.
- **With augmentation train and validation move together.** Validation loss keeps falling to 0.317 and validation accuracy improves by 2.2 points. The augmented model was still improving at epoch 20, so it would likely gain more from longer training.

**Final test score.** The CNN with augmentation was chosen on validation accuracy and then scored on the 10,000 test images once: **88.9% accuracy** (test loss 0.326). The model was saved, reloaded and rescored to confirm the saved file reproduces the exact same 88.9%.

---

## Where the model goes wrong

![Per-class accuracy](images/per_class_accuracy.png)

![Confusion matrix](images/confusion_matrix.png)

| Most confused pair (both directions) | Test errors |
|---|---|
| cat and dog | 199 |
| automobile and truck | 73 |
| cat and frog | 64 |
| bird and cat | 62 |
| airplane and ship | 62 |

Animals are harder than vehicles: cats (75.5%), birds (83.2%) and dogs (84.0%) score lowest; automobiles (95.3%), ships (93.8%) and frogs (93.2%) highest. Animals change shape with pose and are often only partly visible, while vehicles have rigid shapes. The airplane and ship confusion happens mostly with blue backgrounds (sky or sea), a sign the model also uses background color.

![Most confident mistakes](images/confident_mistakes.png)

The 16 mistakes the model was most sure about are instructive. Several are pickups and vans where the label "automobile" or "truck" is honestly debatable, and some are images most people would struggle with at 32x32 pixels. A few, like the green frog-like cat, show the model leaning on color.

---

## What did not work

- **The plain CNN overfits badly.** Without augmentation, training accuracy reached 99.8% against 87.2% on validation. Dropout and weight decay alone were not enough; augmentation was what closed the gap.
- **The app is weaker on real photos than the test score suggests.** The model only knows 32x32 images with one centered object from 10 classes. Large modern photos lose most of their detail when shrunk, and an image of anything else (a person, a laptop) still gets one of the 10 labels, so the app warns when confidence is below 50%.
- **Of the 20 example images in the app (the first 2 test images of each class, not hand-picked), 4 are wrong,** including both automobiles (predicted as trucks). I left them in on purpose: an 80% hit rate on a small sample is consistent with 89% overall.
- **Limited experimentation.** Training ran on a CPU at about 65 seconds per epoch, so I compared four models rather than searching over architectures and hyperparameters.

---

## The Streamlit app

Pick one of 20 test images or upload your own photo. The app:

- center-crops and resizes the image to 32x32 (and shows you what the model actually sees),
- shows the predicted class, the confidence and the top 5 probabilities,
- says whether an example prediction is right or wrong,
- warns when the model is unsure (top probability below 50%),
- includes per-class test accuracy under "About the model".

Five automated tests (`tests/test_app.py`) check preprocessing of any-size and grayscale images, that probabilities sum to 1, that at least 16 of the 20 examples are classified correctly, and that the app runs in both modes without errors (Streamlit `AppTest`).

---

## Project structure

```
cifar10-cnn-classifier/
├── app.py                    # Streamlit app
├── cifar10_cnn.ipynb         # Full analysis: data, baselines, CNNs, evaluation
├── src/
│   ├── data.py               # Loading the CIFAR-10 pickles, CIFARDataset
│   ├── model.py              # LinearClassifier, MLP, SmallCNN
│   ├── engine.py             # Training loop, evaluation, prediction
│   └── inference.py          # Loading the saved model, preprocessing one image
├── models/cifar10_cnn.pt     # Trained CNN + metadata (1.25 MB)
├── examples/                 # 20 test images used by the app
├── images/                   # Charts and screenshots for this README
├── results/                  # Training histories, metrics and log (JSON / text)
├── tests/test_app.py         # 5 automated tests
├── requirements.txt          # App dependencies (CPU-only PyTorch)
└── requirements-notebook.txt # Extra packages for the notebook and tests
```

---

## How to run locally

```bash
git clone https://github.com/RupeshReddy672/cifar10-cnn-classifier.git
cd cifar10-cnn-classifier
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-notebook.txt

streamlit run app.py          # the app (uses the saved model, no data needed)
pytest tests                  # 5 tests
```

To retrain, download the CIFAR-10 python version into `data/` and run `cifar10_cnn.ipynb` top to bottom. The code picks a GPU automatically: CUDA (for example Google Colab), Apple Silicon (MPS), or the CPU.

---

## What I would do next

- **Train longer.** Validation accuracy was still rising at epoch 20 with augmentation; 50 to 100 epochs on a GPU usually adds a few points.
- **Stronger augmentation and regularization:** Cutout or RandAugment, label smoothing, and a wider network (ResNet-style skip connections).
- **Transfer learning.** Fine-tuning a ResNet pretrained on ImageNet passes 95% on CIFAR-10. That is my next project, on photos I collect myself.
- **Grad-CAM** heatmaps to check whether the model looks at the object or the background (the airplane and ship confusion suggests background matters).
- **Calibration.** Many wrong predictions have near-100% confidence; temperature scaling would make the probabilities more honest.

---

## What I learned

- How PyTorch fits together: tensors, a custom `Dataset`, `DataLoader`, `nn.Module`, and the five-line training step (forward, loss, zero_grad, backward, step).
- Why `model.train()` and `model.eval()` matter: dropout and batch normalization behave differently in training and prediction.
- How to read learning curves to spot overfitting, and how much augmentation changes them.
- That architecture choice (convolutions) mattered more than parameter count: the CNN beat an MLP with 5.5 times more parameters by 32 points.
- Packaging a model for use: saving the weights with the class names and normalization constants, reloading and re-checking the score, and putting it behind a tested app.

---

## Tech stack

Python 3.12 · PyTorch · torchvision (augmentation) · NumPy · pandas · scikit-learn (split, metrics) · Matplotlib · Seaborn · Streamlit · Altair · pytest

*Dataset: Alex Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009.*
