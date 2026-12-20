# Intel Image Classification

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white) ![Best test accuracy](https://img.shields.io/badge/best%20test%20accuracy-79.8%25-brightgreen) ![License: MIT](https://img.shields.io/badge/license-MIT-blue)

Classifying natural-scene photos into six categories with deep learning, and comparing how much each model design actually helps.

**Classes:** buildings · forest · glacier · mountain · sea · street
**Stack:** Python, TensorFlow / Keras, NumPy, Matplotlib, Jupyter

---

## Results

Three models were trained on the same data (150 × 150 RGB images, batch size 32) and compared:

| Model | Train accuracy | Validation accuracy | Test accuracy | What happened |
|-------|----------------|---------------------|---------------|---------------|
| Linear model (baseline) | ~55–60% | ~35–45% | **41.8%** | Underfits: a single dense layer can't see spatial patterns |
| Baseline CNN | ~98–99% | ~65–70% | **76.1%** | Learns features but memorises the training set (overfitting) |
| Improved CNN | ~60–65% | ~65–70% | **79.8%** | Best generalisation: train and validation curves stay close |

**Takeaway:** convolution layers are what make the difference for images, and regularisation (dropout) matters as much as depth: the improved CNN scores *lower* on training data than the baseline but *higher* on unseen data.

---

## Models

**Linear model:** rescale pixels → flatten → dense softmax over 6 classes. A deliberately simple reference point.

**Baseline CNN:** two convolution + max-pooling blocks followed by dense layers.

**Improved CNN:**

```
Rescaling(1/255)
Conv2D(32) → MaxPool
Conv2D(64) → MaxPool
Conv2D(128) → MaxPool
Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(6, softmax)
```

Trained with Adam and sparse categorical cross-entropy (15 epochs in the notebook). The standalone script `train_improved_cnn.py` also adds data augmentation (random flips, rotation and zoom) and trains for 10 epochs.

---

## Dataset

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle), about 25,000 scene images.
The images are not stored in this repo. Download the dataset and place the folders next to the code:

```
seg_train/   # labelled training images, one sub-folder per class
seg_test/    # labelled evaluation images, one sub-folder per class
seg_pred/    # unlabelled images for prediction
```

---

## How to run

```bash
pip install -r requirements.txt

# Train (each script saves its model to saved_models/)
python train_linear_model.py
python train_baseline_cnn.py
python train_improved_cnn.py

# Evaluate a saved model on the labelled seg_test/ images
python test_model.py

# Predict labels for unlabelled images in seg_pred/
python predict_unlabeled.py
```

Or open `Intel_Image_Classification.ipynb` to follow the full experiment step by step, with training curves.

---

## Project structure

```
requirements.txt                   # Python dependencies
Intel_Image_Classification.ipynb   # full experiment: data, 3 models, curves, comparison
train_linear_model.py              # linear baseline
train_baseline_cnn.py              # baseline CNN
train_improved_cnn.py              # improved CNN with dropout
predict_unlabeled.py               # label every image in seg_pred/
predict_batch.py                   # label the first N images in a folder
test_model.py                      # evaluate a saved model on seg_test/
```

---

## Limitations and next steps

- Validation and test currently use the same `seg_test` folder, so the test score is slightly optimistic. Next step: split a separate validation set out of `seg_train`.
- Bring the augmentation from `train_improved_cnn.py` into the notebook, and add early stopping.
- Try transfer learning (e.g. MobileNetV2 or ResNet50), which typically reaches 90%+ on this dataset.
- Add a confusion matrix: glacier vs. mountain and buildings vs. street are the classes most likely to be confused.

---

## License

MIT, see [LICENSE](LICENSE).

## Author

**Ido Cohen**, B.Sc. Computer Science, College of Law and Business (CLB)
[GitHub](https://github.com/idocohenman-del) · [LinkedIn](https://linkedin.com/in/ido-cohen220)
