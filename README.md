<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,3,24&height=200&text=GLOF%20Hazard%20Screening&fontSize=44&fontAlignY=35&desc=Predicting%20High-Hazard%20Glacial%20Lakes%20in%20Afghanistan&descAlignY=57&fontColor=ffffff" width="100%" alt="GLOF Hazard Screening Banner" />

<!-- readme-gen:start:badges -->
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.1.1-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243?style=flat-square&logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-059669?style=flat-square)

![Stars](https://img.shields.io/github/stars/bibhushi15/GLOF_prediction_BSIT400?style=flat-square&logo=github)
![Forks](https://img.shields.io/github/forks/bibhushi15/GLOF_prediction_BSIT400?style=flat-square)
![Issues](https://img.shields.io/github/issues/bibhushi15/GLOF_prediction_BSIT400?style=flat-square)
![Last Commit](https://img.shields.io/github/last-commit/bibhushi15/GLOF_prediction_BSIT400?style=flat-square)
<!-- readme-gen:end:badges -->

<!-- readme-gen:start:tech-stack -->
<p align="center">
  <img src="https://skillicons.dev/icons?i=py,sklearn,git,github&theme=dark" alt="Tech Stack" />
</p>
<!-- readme-gen:end:tech-stack -->

</div>

> **Glacial Lake Outburst Floods (GLOFs)** are among the most destructive mountain hazards—and **moraine- and ice-dammed lakes** fail far more often than bedrock-dammed lakes. **GLOF_prediction_BSIT400** turns raw ICIMOD satellite inventories into a clean, tuned `RandomForestClassifier` pipeline and an interactive **Streamlit** screening dashboard with **79.2% recall** on holdout high-hazard lakes and **0.918** 5-fold CV ROC AUC.

<img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=2,3,24&height=2" width="100%" />

## Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🏔️ Domain-Driven Hazard Framing
Groups moraine (`M`) and ice-dammed (`I`) lakes as **high hazard** (`1`, `n = 477`) against stable bedrock-dammed (`B`) lakes (`0`, `n = 1,366`), excluding 82 lower-altitude `O` ("Other") lakes.

</td>
<td width="50%" valign="top">

### ⚖️ Recall-Focused Tuning
Uses `GridSearchCV` + 5-fold `StratifiedKFold` with `class_weight="balanced"` to prioritize catching dangerous lakes (`Recall = 0.7988` CV, `0.7917` holdout) over raw majority-class accuracy.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🧪 External 2000 Validation
Cross-checked against ICIMOD's **2000** Afghanistan inventory after removing 1,667 overlapping `GLIMS_ID` lakes—achieving **0.8853 ROC AUC** and **0.8444 recall** on 216 unseen historical lakes.

</td>
<td width="50%" valign="top">

### 📊 Interactive Streamlit Dashboard
Features Apache ECharts spatial mapping (`dataZoom`), top-10 feature importances, scenario presets (`Low risk` / `High risk` / `Custom`), and a dual light/dark theme in `.streamlit/config.toml`.

</td>
</tr>
</table>

<img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=2,3,24&height=2" width="100%" />

## Model Results

### 1. Baseline Comparison (2010 Stratified 80/20 Holdout, `n = 369`)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (Baseline) | 0.8347 | 0.7536 | 0.5417 | 0.6303 | 0.8660 |
| `RandomForestClassifier` (Default, `n_estimators=200`) | **0.8699** | **0.7791** | **0.6979** | **0.7363** | 0.9132 |
| `GradientBoostingClassifier` | 0.8537 | 0.7283 | **0.6979** | 0.7128 | **0.9133** |

### 2. Final Tuned Random Forest (`n_estimators=100`, `max_depth=8`, `class_weight="balanced"`)

| Evaluation Set | `n` | Accuracy | Precision | Recall | F1 | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Stratified CV (2010)** | 1,843 | 0.8519 | 0.6835 | 0.7988 | 0.7363 | **0.9180** |
| **Holdout Test Split (2010)** | 369 | 0.8374 | 0.6552 | 0.7917 | 0.7170 | 0.9052 |
| **External 2000 (Unseen `glims_id`)** | 216 | 0.8333 | **0.8837** | **0.8444** | **0.8636** | 0.8853 |
| **External 2000 ($>200\text{ m}$ from 2010)** | 177 | **0.8362** | 0.8776 | 0.8350 | 0.8557 | 0.8861 |

> **Holdout Confusion Matrix (`n = 369`, threshold = `0.50`):** `TN = 233`, `FP = 40`, `FN = 20`, `TP = 76` — catching **76 of 96** high-hazard lakes.

<img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=2,3,24&height=2" width="100%" />

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/bibhushi15/GLOF_prediction_BSIT400.git
cd GLOF_prediction_BSIT400

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain & export the model artifact
python -m src.train

# 4. Launch the Streamlit hazard screening dashboard
streamlit run app/dashboard.py
```

**Input features used by the pipeline:** `latitude`, `longitude`, `area` ($\text{km}^2$), `altitude` ($\text{m}$), `gdist` (distance to glacier in $\text{m}$), `basin`, `sub_basin`, and `gfed` (glacier connectivity: `0` / `1` / `2`).

<img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=2,3,24&height=2" width="100%" />

## Architecture

<!-- readme-gen:start:architecture -->
```mermaid
graph LR
    A["🗄️ GL_2010.shp<br/>(1,925 lakes)"] --> B["🧹 src/data.py<br/>clean & label (n=1,843)"]
    B --> C["⚙️ src/train.py<br/>ColumnTransformer + Tuned RF"]
    C --> D["📦 models/<br/>rf_afghan_hazard.joblib"]
    D --> E["🔮 src/predict.py<br/>inference & importances"]
    E --> F["📱 app/dashboard.py<br/>Streamlit + ECharts"]
    G["🗄️ GL_2000.shp<br/>(unseen lakes)"] -.->|"External Validation"| E
```
<!-- readme-gen:end:architecture -->

## Project Structure

<!-- readme-gen:start:tree -->
```text
📦 GLOF_prediction_BSIT400
├── 📂 .streamlit/
│   └── 📄 config.toml                  # Dual light/dark dashboard theme
├── 📂 Notebook/
│   ├── 📓 afghan_experiment.ipynb      # EDA, cleaning, CV, GridSearchCV & ROC/CM
│   └── 📓 glof_experiment.ipynb        # Initial Nepal 2017–2024 regression exploration
├── 📂 app/
│   └── 📄 dashboard.py                 # Streamlit hazard screening app (ECharts)
├── 📂 dataset/
│   ├── 📂 Glacial lake of Afghanistan 2000/   # ICIMOD 2000 shapefile & metadata
│   ├── 📂 Glacial lake of Afghanistan 2010/   # ICIMOD 2010 shapefile & metadata
│   └── 📄 nepal_lakes_annual_2017_2024.csv    # Local exploration dataset (gitignored)
├── 📂 models/
│   └── 📄 rf_afghan_hazard.joblib      # Serialized scikit-learn Pipeline
├── 📂 src/
│   ├── 📄 config.py                    # Paths, features, basin map & threshold
│   ├── 📄 data.py                      # Shapefile loader & cleaning logic
│   ├── 📄 train.py                     # 5-fold CV training & model export
│   └── 📄 predict.py                   # Model loading, inference & importances
├── 📄 requirements.txt                 # Pinned deps for Streamlit Cloud
└── 📄 README.md
```
<!-- readme-gen:end:tree -->

<img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=2,3,24&height=2" width="100%" />

## Project Health

<!-- readme-gen:start:health -->
| Category | Status | Score |
| :--- | :---: | ---: |
| Documentation | ████████████████░░░░ | 80% |
| Model Validation | ████████████████░░░░ | 80% |
| Reproducibility | ████████████████░░░░ | 80% |
| Automated Tests | ░░░░░░░░░░░░░░░░░░░░ | 0% |
| CI/CD | ░░░░░░░░░░░░░░░░░░░░ | 0% |

> **Overall: 48%** — Solid ML pipeline & external validation; ready for pytest + GitHub Actions CI.
<!-- readme-gen:end:health -->

## Dataset & Attribution

* **Glacial Lake of Afghanistan 2010** — ICIMOD & NWARA (SERVIR-HKH Initiative). `doi.org/10.26066/RDS.1973407`
* **Glacial Lake of Afghanistan 2000** — ICIMOD inventory used for leak-free external validation (`GL_2000.shp`).
* Free to use with attribution to the original ICIMOD source.

## Contributing

Contributions, issues, and feature requests are welcome—open a pull request against the repository or start a discussion on [GitHub Issues](https://github.com/bibhushi15/GLOF_prediction_BSIT400/issues).

<!-- readme-gen:start:footer -->
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,3,24&height=100&section=footer" width="100%" alt="Footer Wave" />

**Built for BSIT400 by [Kushal Thapa](https://github.com/bibhushi15/GLOF_prediction_BSIT400/graphs/contributors) & [bibhushi15](https://github.com/bibhushi15)**

</div>
<!-- readme-gen:end:footer -->
