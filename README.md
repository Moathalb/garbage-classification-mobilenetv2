# Garbage Classification (10 Classes) with MobileNetV2

An image classification project built with TensorFlow/Keras and transfer learning (`MobileNetV2`) to categorize waste into 10 classes across 12,259 images (9,808 training / 2,451 validation).

## Dataset
- **Source:** Kaggle (`standardized_256` subset, 12,259 total files across 10 classes).
- **Classes:** `battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`.
- **Note:** Raw images are excluded from this repository; download the dataset directly from Kaggle to reproduce the run.

## Model & Training Setup
- **Backbone:** `MobileNetV2` pretrained on ImageNet (`include_top=False`, frozen base layers; 2,270,794 total parameters, 12,810 trainable).
- **Preprocessing & Augmentation:** Resized to `224x224`, random horizontal flip, rotation (`0.1`), zoom (`0.1`), and `mobilenet_v2.preprocess_input`.
- **Training:** 10 epochs on GPU in Kaggle, `Adam` optimizer (`lr=1e-3`), `sparse_categorical_crossentropy`, `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`), and `ModelCheckpoint`.

## Validation Results (GPU)
- **Validation Accuracy (Classification Report / Best Weights at Epoch 8):** `88.98%` (`val_loss: 0.3389`)
- **Macro Avg F1-Score:** `0.8799`
- **Weighted Avg F1-Score:** `0.8898`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `battery` | 0.9762 | 0.8849 | 0.9283 | 139 |
| `biological` | 0.9714 | 0.9189 | 0.9444 | 148 |
| `cardboard` | 0.8837 | 0.8571 | 0.8702 | 266 |
| `clothes` | 0.9863 | 0.9863 | 0.9863 | 365 |
| `glass` | 0.8403 | 0.8696 | 0.8547 | 345 |
| `metal` | 0.8139 | 0.8995 | 0.8545 | 209 |
| `paper` | 0.8271 | 0.8494 | 0.8381 | 259 |
| `plastic` | 0.8272 | 0.8297 | 0.8284 | 323 |
| `shoes` | 0.9704 | 0.9768 | 0.9736 | 302 |
| `trash` | 0.7875 | 0.6632 | 0.7200 | 95 |

## External Web Image Test (Qualitative)
Evaluated on 4 external images from the web to inspect out-of-distribution generalization:

| Image | Top Prediction | Top-3 Probabilities | Notes |
| :--- | :--- | :--- | :--- |
| `battery.jpg` | `glass` (74.0%) | `glass` (74.0%), `battery` (10.2%), `plastic` (9.2%) | Confused with `glass`, likely due to glossy reflections and colors in a pile of batteries |
| `cardboard_box.jpg` | `paper` (84.2%) | `paper` (84.2%), `cardboard` (12.0%), `metal` (2.6%) | Overlap between stacked cardboard layers and paper |
| `glass_jar.jpg` | `glass` (79.8%) | `glass` (79.8%), `plastic` (19.8%), `metal` (0.3%) | Correct prediction |
| `plastic_bottle.jpg` | `plastic` (99.9%) | `plastic` (99.9%), `trash` (0.1%), `glass` (0.0%) | Correct high-confidence prediction |

![External Images Test](assets/google_images_test.png)

## Artifacts
- `assets/training_curves.png`
- `assets/confusion_matrix.png`
- `assets/google_images_test.png`

## Project Structure
```text
.
├── notebooks/
│   └── garbage_classification_mobilenetv2.ipynb
├── assets/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── google_images_test.png
├── requirements.txt
├── .gitignore
└── README.md
