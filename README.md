# Lung Disease Detection & Localization in Chest X-rays (CNN)

A graduation project that classifies a chest X-ray as **COVID-19**, **Lung Opacity**, **Viral Pneumonia** or
**Normal**, and shows **where** in the lungs the model sees disease:

🔴 **Red** = diseased · 🟡 **Yellow** = possibly diseased · 🟢 **Green** = healthy
(a Normal prediction colours the whole lung green)

It combines a fine-tuned **DenseNet121** classifier (as in CheXNet), **Grad-CAM** explanations, and the pretrained
**TorchXRayVision** lung-segmentation model, wrapped in a simple **Streamlit** web app.

> ⚠️ **Not a medical diagnosis.** This is an educational research project. Its output must not be used for
> clinical decisions — always consult a qualified physician.

## The app

| Desktop (English) | Desktop (Arabic, right-to-left) | Mobile |
|---|---|---|
| ![App in English](docs/screenshots/app_english.png) | ![App in Arabic](docs/screenshots/app_arabic.png) | ![App on mobile](docs/screenshots/app_mobile.png) |

- Upload an X-ray **or try one of four sample images** from the test set — no X-ray needed.
- Result card with the predicted class, its probability and a confidence badge, plus probability bars for all four
  classes.
- Original and colour-coded X-ray side by side, with a legend and the share of lung area in each colour.
- A short, plain-language explanation of the predicted condition — what it is, how it typically looks on a chest
  X-ray, common symptoms and when to see a doctor (no treatment advice), with sources (WHO, CDC, MedlinePlus,
  Radiopaedia).
- **English / العربية** language toggle with proper right-to-left layout; works on phones.
- Link straight to a result: `?sample=covid|viral_pneumonia|lung_opacity|normal` and `&lang=en|ar`.

## Examples

| COVID-19 | Lung Opacity |
|---|---|
| ![COVID example](results/examples/covid.png) | ![Lung opacity example](results/examples/lung_opacity.png) |
| **Viral Pneumonia** | **Normal** |
| ![Viral pneumonia example](results/examples/viral_pneumonia.png) | ![Normal example](results/examples/normal.png) |

*Left: original X-ray · Right: lung regions coloured from Grad-CAM (all images from the held-out test set).*

## Results

Held-out test set of **3,175 images** (never seen during training) — **accuracy 95.18 %**, macro AUC 0.993.

| Class | Precision | Recall | F1-score | AUC | Test images |
|---|---|---|---|---|---|
| COVID-19 | 0.993 | 0.971 | 0.981 | 0.9995 | 542 |
| Lung Opacity | 0.940 | 0.921 | 0.931 | 0.9866 | 902 |
| Normal | 0.942 | 0.964 | 0.953 | 0.9881 | 1,529 |
| Viral Pneumonia | 0.975 | 0.946 | 0.960 | 0.9996 | 202 |
| **Macro average** | **0.962** | **0.950** | **0.956** | **0.9934** | 3,175 |

| Confusion matrix | ROC curves |
|---|---|
| ![Confusion matrix](results/confusion_matrix.png) | ![ROC curves](results/roc_curves.png) |

Training curves: [`results/training_curves.png`](results/training_curves.png) ·
lung-mask check: [`results/mask_check.png`](results/mask_check.png) ·
full report: [`results/classification_report.txt`](results/classification_report.txt)

## Quick start — run the app

The trained model (`checkpoints/best_model.pth`, ~28 MB) is included, so no training or dataset is needed.

```bash
git clone https://github.com/rigelrioangel-sudo/lung-disease-xray-cnn.git
cd lung-disease-xray-cnn

python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install -r requirements.txt      # CPU-only PyTorch: enough for the app

streamlit run app.py
```

Open http://localhost:8501 and upload a frontal chest X-ray (PNG/JPG), or click one of the sample images. The
first run downloads the lung segmentation weights (TorchXRayVision) automatically.

## How it works

```
X-ray ─► DenseNet121 (fine-tuned) ─► class probabilities
  │              └─► Grad-CAM for the predicted class
  └─► TorchXRayVision PSPNet ─► left + right lung mask
        Grad-CAM × lung mask ─► normalise 0–1 inside the lungs ─► ≥0.6 red · 0.3–0.6 yellow · <0.3 green
        (prediction Normal ─► whole lung green)  ─► semi-transparent overlay + legend
```

- **Classifier:** DenseNet121 with ImageNet weights, new 4-class head, fine-tuned end-to-end. Stratified
  70/15/15 split, light augmentation (rotation, shift/scale, brightness/contrast — no flips, since heart position
  matters), class-weighted loss for the imbalance, early stopping on validation macro-F1. Trained 15 epochs on a
  Kaggle T4 GPU; best epoch 12.
- **Lung mask:** pretrained `xrv.baseline_models.chestx_det.PSPNet` (Left Lung + Right Lung), so colours appear only
  inside the lungs. The app warns if the mask looks implausible (< 10 % or > 60 % of the image).
- **Localization:** Grad-CAM is masked to the lungs **first** and then normalised using in-lung values only, so a
  strong activation outside the lungs cannot hide a diseased region. Thresholds are in `config.yaml`.

## Train it yourself

Dataset: [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
(21,165 images, 299×299).

- **Kaggle (free GPU, recommended):** import `kaggle_train.ipynb`, follow the instructions in its first cell
  (GPU T4 + Internet on), *Run All*, then download `best_model.pth` into `checkpoints/`.
- **Locally:** install the CUDA build of PyTorch for your GPU (https://pytorch.org), put a Kaggle API token at
  `~/.kaggle/kaggle.json` (never commit it), then
  ```bash
  pip install kaggle
  kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data --unzip
  python dataset.py        # stratified split -> data/splits.csv
  python train.py          # needs a GPU for reasonable speed
  python evaluate.py       # metrics and plots -> results/
  python colorize.py --per-class 3   # example overlays -> results/samples/
  ```

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app (English / Arabic) |
| `disease_info.py` | plain-language disease explanations (EN/AR) and their sources |
| `.streamlit/config.toml` | app theme |
| `samples/` | four raw test-set X-rays used by the "try a sample" buttons |
| `config.yaml` | paths, hyper-parameters and colour thresholds |
| `dataset.py` | data split, augmentation, class weights |
| `model.py` | DenseNet121 model and checkpoint loading |
| `train.py` / `evaluate.py` | training and test-set evaluation |
| `gradcam.py` | Grad-CAM explanation for one image |
| `colorize.py` | lung segmentation and red/yellow/green colouring |
| `kaggle_train.ipynb` | GPU training notebook for Kaggle (generated by `make_notebook.py`) |

## Limitations

- Grad-CAM is a coarse explanation of *where the classifier looked*, not a pixel-accurate lesion segmentation.
- Labels are image-level only; the localization was not validated against radiologist-drawn lesion masks.
- The dataset merges several public sources; some images are cropped or annotated photos where lung segmentation
  can fail.

## References

1. P. Rajpurkar et al., "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning,"
   arXiv:1711.05225, 2017.
2. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,"
   ICCV, 2017.
3. J. P. Cohen et al., "TorchXRayVision: A library of chest X-ray datasets and models," MIDL, 2022.
   https://github.com/mlmed/torchxrayvision
4. J. Lian et al., "A Structure-Aware Relation Network for Thoracic Diseases Detection and Segmentation,"
   IEEE Trans. Medical Imaging, 2021 (ChestX-Det; PSPNet lung segmentation).
5. G. Huang et al., "Densely Connected Convolutional Networks," CVPR, 2017.
6. M. E. H. Chowdhury et al., "Can AI Help in Screening Viral and COVID-19 Pneumonia?" IEEE Access, 2020.
7. T. Rahman et al., "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray
   Images," Computers in Biology and Medicine, 2021.
8. J. Gildenblat et al., "PyTorch library for CAM methods," https://github.com/jacobgil/pytorch-grad-cam

Example X-ray images are from the COVID-19 Radiography Database (refs. 6–7) and are shown for illustration only.
