# Machine Learning-Based Predictive Maintenance & Fault Diagnosis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Chart.js](https://img.shields.io/badge/Chart.js-FF6384?logo=chartdotjs&logoColor=white)

An end-to-end machine learning project for diagnosing industrial machine failures from operating conditions. The system compares classification algorithms, addresses imbalanced training data, and integrates five independent fault classifiers into a browser-based human–machine interface (HMI).

Developed as an undergraduate Machine Learning module project, BSc (Hons) in Mechatronic Engineering, General Sir John Kotelawala Defence University (KDU).

## Application Screenshots

The Flask HMI accepts machine operating parameters and presents the model's predicted diagnostic status with a color-coded failure chart.

### Heat dissipation failure (HDF)

![Predictive maintenance dashboard showing a heat dissipation failure prediction](docs/screenshots/heat-dissipation-failure.jpeg)

*Example of the HMI displaying a heat dissipation failure prediction for an operating record with six input features.*

| Power failure (PWF) | Overstrain failure (OSF) |
|:---:|:---:|
| ![Dashboard showing a power failure prediction](docs/screenshots/power-failure.jpeg) | ![Dashboard showing an overstrain failure prediction](docs/screenshots/overstrain-failure.jpeg) |

The screenshots illustrate the application's diagnostic outputs; they are not a substitute for statistical model evaluation.

## Project Overview

Unplanned machine downtime makes early fault diagnosis an important part of industrial maintenance. This project investigates how machine learning can identify failure categories from machine type, temperatures, rotational speed, torque and tool wear.

The project includes two complementary experiments: a tuned multiclass classification study and a multi-label fault diagnosis application that can flag several failure modes at once.

## Key Features

- Exploratory data analysis of 10,000 machine operating records.
- Comparison of eight supervised machine learning algorithms.
- Data preprocessing using numerical scaling and categorical encoding.
- Class imbalance handling using SMOTE and SMOTENC.
- Stratified five-fold cross-validation and randomized hyperparameter tuning.
- Five independent Gradient Boosting fault classification pipelines.
- Flask-based diagnostic HMI with visual indicators for predicted failure modes.
- Reproducible training code, saved model artifacts and experimental results.

## System Architecture

```mermaid
flowchart TD
    A[AI4I 2020 Dataset] --> B[Data Analysis and Preprocessing]
    B --> C[Multiclass Experiment]
    B --> D[Binary Model Comparison]
    C --> E[SMOTENC and Hyperparameter Tuning]
    E --> F[Multiclass Test Evaluation]
    D --> G[SMOTE and Gradient Boosting Selection]
    G --> H[Five Independent Fault Classifiers]
    H --> I[Serialized Model Bundle]
    J[Machine Operating Parameters] --> K[Flask Application]
    I --> K
    K --> L[Fault Status and Predicted Failure Modes]
```

## Diagnostic Dashboard

The application accepts six operating parameters and evaluates the input against each saved model. If any classifier predicts a fault, the dashboard shows a **Failure Detected** status. Otherwise, it displays **No Failure**.

| Input parameter | Unit / category |
|---|---|
| Machine type | L, M or H |
| Air temperature | K |
| Process temperature | K |
| Rotational speed | rpm |
| Torque | Nm |
| Tool wear | min |

The system can identify the following predicted failure modes:

| Code | Failure mode |
|---|---|
| TWF | Tool Wear Failure |
| HDF | Heat Dissipation Failure |
| PWF | Power Failure |
| OSF | Overstrain Failure |
| RNF | Random Failure |

The dashboard's doughnut chart identifies the active predicted failure categories; the segments are not estimates of fault probability.

## Dataset and Preprocessing

The project uses the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository. It contains 10,000 synthetic machine operating records, with 339 observations labelled as machine failures (3.39%).

The preprocessing workflow excludes identifiers and target labels from the input features, scales numerical variables and encodes the categorical machine type. Resampling is integrated into training pipelines so that validation folds are not oversampled.

The multiclass experiment removes inconsistent and ambiguous failure labels before constructing its six-class target (including no failure and multiple failures). It uses SMOTENC to accommodate both categorical and numerical features. The separate binary and multi-label workflow uses SMOTE.

## Machine Learning Models

The following algorithms were compared:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Support Vector Machine (SVM)
- Naive Bayes
- Random Forest
- Gradient Boosting
- AdaBoost

Gradient Boosting was selected for the multiclass experiment by macro F1 and for the multi-label training workflow by the preceding binary comparison's mean average precision.

## Experimental Results

### 1. Tuned Multiclass Classification

Results recorded during five-fold stratified cross-validation after hyperparameter tuning:

| Algorithm | CV accuracy | CV balanced accuracy | CV macro F1 |
|---|---:|---:|---:|
| **Gradient Boosting** | **97.57%** | 73.25% | **0.6785** |
| SVM | 96.58% | 75.59% | 0.6778 |
| Random Forest | 96.99% | 67.94% | 0.6331 |
| Decision Tree | 96.48% | 67.96% | 0.6209 |
| K-Nearest Neighbors | 93.46% | 63.53% | 0.5007 |
| AdaBoost | 92.48% | 71.10% | 0.4884 |
| Logistic Regression | 79.00% | 78.36% | 0.3419 |
| Naive Bayes | 48.57% | 53.78% | 0.2016 |

The selected Gradient Boosting model achieved approximately **98% accuracy** and **0.70 macro F1** on a held-out test set of 1,995 samples.

![Held-out test confusion matrix for the multiclass Gradient Boosting model](docs/multiclass_confusion_matrix.png)

Because failures are relatively rare, accuracy alone is not a sufficient measure of diagnostic performance. The held-out tool wear failure class, for example, achieved F1 of 0.08 on eight samples despite the model's high overall accuracy.

[Multiclass experiment notebook](multiclass_experiments.ipynb) · [Full tuned model results](results/tuned_model_results.csv)

### 2. Binary Model Comparison

Before training the five individual fault classifiers, eight algorithms were compared on the binary machine-failure target.

| Gradient Boosting mean CV metric | Score |
|---|---:|
| ROC-AUC | 0.9724 |
| Average precision | 0.7505 |
| Recall | 0.8339 |
| Precision | 0.4247 |
| F1 | 0.5623 |

Gradient Boosting achieved the highest mean average precision, while Random Forest achieved the highest mean binary F1 (0.6475).

[Binary model comparison results](results/model_comparison_results.csv)

### 3. Multi-Label Fault Diagnosis

The deployed HMI loads five independently trained Gradient Boosting pipelines, one for each fault mode. Each pipeline processes the same input features and returns a binary prediction for its corresponding fault.

**Evaluation scope:** The figures reported above are from the multiclass and binary comparison experiments. They are not aggregate performance metrics for the dashboard's five-model bundle. Individual fault-model evaluation is implemented in the training script, but complete recorded per-mode results are not included in this repository.

## Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Data analysis | Pandas, NumPy |
| Machine learning | Scikit-learn, imbalanced-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Experimentation | Jupyter Notebook |
| Web application | Flask, HTML, CSS, JavaScript |
| Dashboard charts | Chart.js |
| Model persistence | Joblib |

## Installation and Usage

### 1. Download the repository

Clone the repository using GitHub's **Code** menu or download and extract its ZIP file. Open a terminal in the repository's root folder.

### 2. Set up the Python environment

Use Python 3.14 to match the environment of the pretrained model bundle.

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The saved Joblib models require compatible library versions. The requirements are pinned to the original application environment; a clean installation has not been independently verified. If exact versions are unavailable for your platform, retrain the models using a consistent environment. Only load serialized models from a trusted source.

### 4. Start the dashboard

```bash
python app.py
```

Open **http://127.0.0.1:5000** in a browser. Enter the machine operating parameters and click **Run Diagnostic**.

The interface uses externally hosted fonts and Chart.js, which may require internet access.

## Retraining and Experimentation

Install the extended training dependencies:

```bash
python -m pip install -r requirements-training.txt
```

Open the multiclass experiment:

```bash
jupyter notebook multiclass_experiments.ipynb
```

Run the binary comparison and train the five fault classifiers:

```bash
python train_multilabel.py
```

Run these commands from the repository root. Hyperparameter tuning may take considerable time. Retraining the multi-label classifiers overwrites the saved model bundle; back it up if you wish to retain the original models.

## Repository Structure

```text
predictive-maintenance-ml/
├── app.py
├── train_multilabel.py
├── multiclass_experiments.ipynb
├── requirements.txt
├── requirements-training.txt
├── data/
│   └── ai4i2020.csv
├── models/
│   └── machine_failure_multilabel_models.joblib
├── results/
│   ├── model_comparison_results.csv
│   └── tuned_model_results.csv
├── docs/
│   ├── multiclass_confusion_matrix.png
│   └── screenshots/
│       ├── heat-dissipation-failure.jpeg
│       ├── power-failure.jpeg
│       └── overstrain-failure.jpeg
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Limitations and Future Improvements

This is an academic proof of concept based on a synthetic benchmark, not a validated industrial safety or maintenance decision system. The HMI uses manual data entry; no live industrial sensor connection or remaining-useful-life forecasting is demonstrated. Random failure is particularly difficult to infer from measured features.

Potential future work includes:

- Real-time sensor integration using MQTT or OPC UA.
- Explainable predictions using SHAP.
- Fault probability calibration and historical condition trends.
- Improved validation of rare failure categories using per-mode precision, recall and F1.
- Validation with real industrial machine data and independent deployment testing.

## Dataset Attribution and License

**AI4I 2020 Predictive Maintenance Dataset** (2020), UCI Machine Learning Repository.

- DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- The included dataset CSV is unchanged. Experimental preprocessing and label cleaning are implemented in the corresponding code.

The dataset license does not automatically apply to the project code. No separate software license has been assigned.

