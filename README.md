# Happy / Sad Image Classifier

A deep learning project where I train a model to look at a photo of a person and decide whether they look **happy** or **sad**.

I originally built this as a plain CNN from scratch (the classic image-classification setup), but after digging into the numbers I realised it wasn't actually generalising — it was just memorising the training images. So I rebuilt the whole thing around transfer learning with MobileNetV2, fixed the way the data was being split, and ended up with a model that gets around **94% accuracy on a held-out test set with 100% precision**.

## Tech stack

- **Python 3.11**
- **TensorFlow / Keras** – model building and training
- **MobileNetV2** (pretrained on ImageNet) – the backbone I used for transfer learning
- **OpenCV** – reading, colour-converting and resizing images
- **NumPy** – array handling
- **Matplotlib** – plotting loss/accuracy curves and previewing images
- **Jupyter Notebook** – everything runs in `notebook.ipynb`

## Project structure

```
.
├── data/
│   ├── happy/        # happy face images
│   └── sad/          # sad face images
├── models/
│   └── happysadmodel.keras   # the trained model
├── logs/             # TensorBoard logs
├── notebook.ipynb    # the full pipeline
└── README.md
```

## The dataset

The `data` folder has two subfolders, `happy` and `sad`, with roughly 900 images total. They're a mix of real photos scraped from the web, so the quality varies a lot. Keras picks up the class labels straight from the folder names (`happy = 0`, `sad = 1`).

## How it works

The whole pipeline lives in `notebook.ipynb` and runs top to bottom:

1. **Clean the data** – I loop through every file and delete anything that isn't a real image (wrong extension, corrupt files, etc.) so the loader doesn't choke.

2. **Load with a clean split** – I use `image_dataset_from_directory` to make a 70% train set and a 30% holdout, then split that holdout in half into validation and test. The holdout is loaded with `shuffle=False` so the validation and test sets never overlap. This part matters — my first version split the data on a reshuffled dataset, which leaked training images into the test set and gave fake high scores.

3. **Augmentation** – random flips, rotations and zooms on the training set only, to reduce overfitting. Images stay as raw 0–255 values; the MobileNetV2 preprocessing is baked into the model itself.

4. **Build the model** – a frozen MobileNetV2 backbone (ImageNet weights) with a small head on top: global average pooling → dropout → a single sigmoid output for the binary decision.

5. **Train** – Adam optimizer, binary cross-entropy loss, with `EarlyStopping` watching validation loss so it stops when the model stops improving and keeps the best weights.

6. **Evaluate** – Precision, Recall and Binary Accuracy on the held-out test set.

7. **Predict** – run a single new image through the model and print whether it's happy or sad.

8. **Save** – the trained model is written to `models/happysadmodel.keras`.

## Results

On the held-out test set:

| Metric    | Score |
|-----------|-------|
| Accuracy  | ~94%  |
| Precision | 100%  |
| Recall    | ~94%  |

These are honest numbers measured on images the model never saw during training.



## Running it

Set up the environment and install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install tensorflow opencv-python matplotlib
```

Then open `notebook.ipynb` and run all cells top to bottom. The first run downloads the MobileNetV2 weights (about 9 MB, one time). Training takes a couple of minutes on CPU.
