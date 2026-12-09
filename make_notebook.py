"""Generate kaggle_train.ipynb from the project files (re-run after editing dataset/model/train/evaluate.py).

    python make_notebook.py
"""
import json

FILES = ["dataset.py", "model.py", "train.py", "evaluate.py", "config.yaml"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [md("""
# Lung Disease Classifier — full training on Kaggle (GPU)

**Before running — notebook settings (right-hand panel → *Settings*):**
1. **Accelerator → GPU T4 x1** (or GPU T4 x2).
2. **Internet → On** (needed to download the ImageNet DenseNet121 weights).
3. **Input → + Add Input** → search **`tawsifurrahman/covid19-radiography-database`** → *Add*
   (skip if it is already attached).

Then click **Run All** (~30–60 min). Everything is saved to **`/kaggle/working/`**:

| File | What it is |
|---|---|
| `/kaggle/working/checkpoints/best_model.pth` | **the trained model — download this** |
| `/kaggle/working/splits.csv` | the exact train/val/test split used |
| `/kaggle/working/results/` | metrics, confusion matrix, ROC curves, training curves |
| `/kaggle/working/outputs.zip` | all of the above in one file |

**Download:** after the run finishes, open the *Output* panel on the right (or the notebook's *Output* tab after
*Save Version → Save & Run All*) and download `outputs.zip` (or just `checkpoints/best_model.pth`).
"""),
         code("""
import torch, subprocess
print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU T4, then restart the session."
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
"""),
         code("""
# Locate the dataset (Kaggle input paths can differ slightly between setups)
import glob, os
hits = glob.glob("/kaggle/input/**/COVID/images", recursive=True)
assert hits, "Dataset not found - add 'tawsifurrahman/covid19-radiography-database' via + Add Input"
DATA_DIR = os.path.dirname(os.path.dirname(hits[0]))
print("DATA_DIR =", DATA_DIR)
print({c: len(os.listdir(os.path.join(DATA_DIR, c, "images"))) for c in sorted(os.listdir(DATA_DIR))
       if os.path.isdir(os.path.join(DATA_DIR, c, "images"))})
"""),
         md("## Project code (identical to the local project files)")]

for fn in FILES:
    with open(fn, encoding="utf-8") as f:
        cells.append(code(f"%%writefile /kaggle/working/{fn}\n" + f.read()))

cells += [
    code("""
# Kaggle-specific config: same settings, Kaggle paths, outputs in /kaggle/working
import yaml
os.chdir("/kaggle/working")
cfg = yaml.safe_load(open("config.yaml"))
cfg.update(data_dir=DATA_DIR, splits_file="/kaggle/working/splits.csv",
           checkpoint="/kaggle/working/checkpoints/best_model.pth",
           results_dir="/kaggle/working/results", num_workers=4)
yaml.safe_dump(cfg, open("config_kaggle.yaml", "w"), sort_keys=False)
print(open("config_kaggle.yaml").read())
"""),
    code("!python dataset.py --config config_kaggle.yaml"),
    md("## Train (15 epochs max, early stopping on validation macro-F1)"),
    code("!TQDM_MININTERVAL=30 python train.py --config config_kaggle.yaml"),
    md("## Evaluate on the held-out test split"),
    code("!TQDM_MININTERVAL=30 python evaluate.py --config config_kaggle.yaml"),
    code("""
from IPython.display import Image, display
for f in ["training_curves.png", "confusion_matrix.png", "roc_curves.png"]:
    display(Image(f"/kaggle/working/results/{f}"))
"""),
    code("""
# Bundle everything for one-click download
!cd /kaggle/working && zip -qr outputs.zip checkpoints results splits.csv && ls -lh outputs.zip checkpoints/
"""),
]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}}
with open("kaggle_train.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"wrote kaggle_train.ipynb ({len(cells)} cells)")
