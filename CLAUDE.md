# CLAUDE.md

Graduation project: classify chest X-rays (COVID / Lung_Opacity / Normal / Viral Pneumonia) and colour lung
regions red/yellow/green from Grad-CAM. Keep it **simple** — a clean student project, not a large system.

## Pipeline
DenseNet121 (torchvision ImageNet weights, fine-tuned) → probs → Grad-CAM (pytorch-grad-cam, layer
`model.features[-1]`) → TorchXRayVision `chestx_det.PSPNet` lung mask (Left+Right Lung) →
**mask first, then normalize CAM 0–1 inside lungs only, then thresholds** (≥0.6 red, 0.3–0.6 yellow, else green).
Whole lung green if prediction is Normal or `1 − P(Normal) < disease_prob_threshold`.
App warns if lung mask covers <10% or >60% of the image.

## Files
- `config.yaml` — every path / hyper-parameter / threshold. Class order = folder order in `classes`.
- `dataset.py` (split → `data/splits.csv`, relative paths, seed 42; deterministic, identical locally and on Kaggle),
  `model.py`, `train.py`, `evaluate.py`, `gradcam.py` (`Explainer`), `colorize.py` (`LungSegmenter`, `colorize`,
  `analyze` = full pipeline; `__main__` writes sample panels), `app.py` (Streamlit, EN/AR).
- `app.py`: UI strings in dict `T` (en/ar); Arabic HTML blocks wrapped in `.rtl`. Models cached with
  `st.cache_resource`, per-image results with `st.cache_data` (language switch doesn't re-run models).
  URL params `?sample=<key>&lang=en|ar`. Sample buttons read raw X-rays from `samples/` (NOT `results/examples/`,
  which are composite panels for the README).
- `disease_info.py`: EN/AR explanations per class + `SOURCES`. Educational only — never add treatment/medication advice.
- Hosting: **Streamlit Community Cloud** from the GitHub repo (Hugging Face needs PRO for Python Spaces).
  `requirements.txt` pins CPU torch via `--find-links` to the PyTorch wheel pages — NOT `--extra-index-url`, which
  breaks uv (Streamlit Cloud's installer) because that index also hosts old numpy/tqdm. Check with
  `uv pip compile requirements.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28`.
- `.streamlit/config.toml`: teal theme, `toolbarMode = "viewer"`. README screenshots in `docs/screenshots/`.
- `kaggle_train.ipynb` is **generated** by `python make_notebook.py` (embeds dataset/model/train/evaluate.py +
  config.yaml). Re-run it after editing any of those files.

## Commands (Windows, venv at `.venv`)
```
.venv\Scripts\python dataset.py                      # split table
.venv\Scripts\python train.py --subset 40 --epochs 1 # CPU smoke test (full training: Kaggle notebook)
.venv\Scripts\python evaluate.py [--subset N]        # -> results/
.venv\Scripts\python colorize.py --per-class 2       # -> results/samples/
.venv\Scripts\streamlit run app.py
.venv\Scripts\python make_notebook.py                # regenerate kaggle_train.ipynb
```

## Gotchas
- **torchxrayvision shadows `model`**: it inserts its own folders into `sys.path` and imports a package named
  `model`. `colorize.py` isolates that import (pops/restores `sys.modules["model"]`, strips its paths). Always import
  torchxrayvision only via `colorize.py`.
- No NVIDIA GPU on this machine (Intel Iris Xe) → CPU only; ~1 h/epoch, so full training runs on Kaggle (T4).
- No horizontal flip augmentation (heart side is meaningful).
- With `disease_prob_threshold: 0.5` the probability rule is implied by argmax; it only matters if raised.
- `kaggle.json` lives in `~/.kaggle/`; `.gitignore` blocks it, `data/`, `.venv/`, `demo_images/`, `results/samples/`
  and `checkpoints/*.pth` **except** `checkpoints/best_model.pth` (committed so the app runs after cloning).
- README example images live in `results/examples/` (committed); `results/samples/` is scratch output.
- Public repo: `lung-disease-xray-cnn`. Commit author (repo-local config): Malak Abdulhamid (GitHub noreply email).
- Keep `results/mask_check.png` (used in the report).
