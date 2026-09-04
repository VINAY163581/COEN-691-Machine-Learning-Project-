# COEN-691-Machine-Learning-Project-

# Earthquake Magnitude Estimation Using Machine Learning

_(Supervised Machine Learning Approach)_

## Project Overview

This project presents an end-to-end supervised machine learning pipeline for estimating earthquake magnitude from historical seismic data. The workflow includes data ingestion, schema validation, data-drift checks, preprocessing, model training, evaluation, visualization, SHAP-based interpretability, and deployment through a Streamlit web application.

### Presentation Slides

**Presentation:** [View the presentation slides](https://liveconcordia-my.sharepoint.com/:p:/g/personal/ha_sola_live_concordia_ca/IQDOrgLyvsZQSIBdvpGkEbEsAVTqZvb45AHox6H25TQqRs4?e=xQbkWF)

### Demo / Tool Video

**Demo video:** [View the demo materials](https://drive.google.com/drive/folders/19xvg5ZLp-sWY_rz1jdPakZM57XEOTIo2?usp=sharing)

The demo showcases the deployed Streamlit application, real-time magnitude prediction from user-provided seismic parameters, and example real-world validation scenarios.

### Source Code

**GitHub repository:** [VINAY163581/COEN-691-Machine_Learning_Project-](https://github.com/VINAY163581/COEN-691-Machine_Learning_Project-.git)

## What Problem This Project Solves

Earthquake magnitude is estimated from multiple measurements collected by seismic stations. This project learns the relationship between those measurements and the observed magnitude so that a trained regression model can provide a rapid estimate for a new event. It also provides evaluation plots and model explanations to help assess model quality and feature influence.

The model is intended for analytical and educational use. It performs best for well-instrumented regions and may be less reliable for rare, extreme earthquakes or events with sparse observations. A prediction is not an early-warning or life-safety system.

## Dataset and Input Files

The primary source file is `Earthquake_Data/dataset.csv`. Its schema includes:

- Numeric seismic fields: `latitude`, `longitude`, `depth`, `mag`, `nst`, `gap`, `dmin`, and `rms`
- Metadata fields: `time`, `magType`, `net`, `id`, `updated`, and `place`
- Error and quality fields: `horizontalError`, `depthError`, `magError`, `magNst`, `status`, `locationSource`, and `magSource`

The target column is `mag`, as defined in `data_schema/schema.yaml`. The ingestion workflow can also read the MongoDB database `Earthquake_Data` and collection `earthquake_collection`. It creates a feature-store CSV and an 80/20 train-test split under a timestamped directory in `Artifacts/`.

## Processing Modules

1. **Data ingestion:** `push_data.py` loads the source CSV into MongoDB. `main.py` exports the MongoDB collection and creates feature-store, training, and test files.
2. **Data validation:** `data_validation.py` checks required columns and uses a Kolmogorov-Smirnov test to produce a data-drift report.
3. **Data transformation:** `data_transformation.py` converts numeric and datetime values, fills missing values, scales numeric columns, one-hot encodes categorical columns, and saves NumPy arrays and the preprocessing object.
4. **Data visualization:** `data_visualization.py`, `run_visualization_only.py`, and `data_visualization.py` at the repository root generate distributions, correlation plots, scatter plots, pair plots, and box plots.
5. **Model training:** `model_trainer.py` compares nine regression models, calculates R2, MSE, RMSE, MAE, bias, and variance, selects the best model by test R2, and saves the trained estimator.
6. **Interpretability:** SHAP summary plots are generated for supported tree-based models. `shap_feature_importance.py` provides additional feature-importance analysis.
7. **Deployment:** `app.py` loads the saved preprocessor and model and exposes an interactive Streamlit prediction form.

## Outputs Produced

Timestamped pipeline outputs are written below `Artifacts/<timestamp>/`, including:

- `data_ingestion/feature_store/dataset.csv`
- `data_ingestion/ingested/train.csv` and `test.csv`
- Validated data and drift reports under `data_validation/`
- Transformed arrays and `preprocessing.pkl` under `data_transformation/`
- `model_trainer/trained_model/model.pkl`
- `model_trainer/trained_model/evaluation/model_evaluation_report.csv`
- Evaluation plots such as R2, RMSE, MAE, residual, predicted-vs-actual, and SHAP plots

Runtime logs are written to timestamped directories under `logs/`. The Streamlit app currently loads the preprocessor and model from `Artifacts/11_10_2025_15_41_39/`.

## Technology Stack

- Python 3.13-compatible environment
- pandas and NumPy for data processing
- scikit-learn for preprocessing, model selection, and regression models
- SciPy for drift detection
- SHAP, Matplotlib, and Seaborn for interpretability and visualization
- PyMongo for MongoDB access
- Streamlit for the prediction interface
- PyYAML and python-dotenv for configuration
- Azure Blob Storage dependencies are included for artifact-storage integrations

## Prerequisites

- Python 3.10 or newer; Python 3.13 is used in the included virtual environment.
- Git and a local clone of this repository.
- A MongoDB deployment and connection string if running data upload or ingestion.
- Sufficient disk space and memory for the large earthquake CSV and generated artifacts.
- A saved model and preprocessor at the paths expected by `app.py` before starting the web app.

## How to Run the Project

Run these commands from the repository root.

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with `.venv\\Scripts\\activate`.

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure MongoDB

Create a `.env` file in the repository root:

```env
MONGO_DB_URL=mongodb+srv://<username>:<password>@<cluster>/<database>?retryWrites=true&w=majority
```

Do not commit credentials or the `.env` file.

### 4. Upload the CSV to MongoDB

```bash
python push_data.py
```

The script reads `Earthquake_Data/dataset.csv` and inserts records into `Earthquake_Data.earthquake_collection`.

### 5. Run data ingestion

```bash
python main.py
```

This exports the MongoDB collection, writes the feature store, and creates the train/test split under a new `Artifacts/<timestamp>/` directory.

### 6. Launch the prediction application

```bash
streamlit run app.py
```

The app opens a browser page where latitude, longitude, depth, station, error, and related seismic parameters can be entered to obtain a predicted magnitude.

## Quick Start

```bash
git clone https://github.com/VINAY163581/COEN-691-Machine_Learning_Project-.git
cd COEN-691-Machine_Learning_Project-
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
printf 'MONGO_DB_URL=<your-mongodb-connection-string>\n' > .env
python push_data.py
python main.py
streamlit run app.py
```

The final two commands require a reachable MongoDB instance and the model artifacts expected by `app.py`.

## Environment Variables Reference

| Variable | Required for | Description |
| --- | --- | --- |
| `MONGO_DB_URL` | `push_data.py`, `main.py` | MongoDB connection string used for the earthquake database and collection. |
| `AZURE_STORAGE_CONNECTION_STRING` | Azure artifact-storage integrations | Azure Blob Storage connection string, when the optional Azure storage workflow is used. |
| `AZURE_CONTAINER_NAME` | Azure artifact-storage integrations | Blob container name. |
| `AZURE_BLOB_NAME` | Azure artifact-storage integrations | Blob name used by the storage integration. |

Only set variables required by the workflow you are running. Keep secrets in a local `.env` file or a secret manager.

## Project Structure

```text
.
├── Earthquake_Data/dataset.csv       # Source earthquake dataset
├── data_schema/schema.yaml            # Input schema and target definition
├── Earthquake_Magnitude_Estimation/
│   ├── components/                    # Ingestion, validation, transformation, visualization, training
│   ├── constant/                      # Pipeline constants and artifact names
│   ├── entity/                        # Configuration and artifact data classes
│   ├── exception/                     # Project exception type
│   ├── logging/                       # Timestamped logging configuration
│   ├── pipeline/                      # Pipeline orchestration
│   └── utils/                         # Serialization, metrics, and model helpers
├── Artifacts/                         # Generated datasets, models, plots, and reports
├── final_model/                       # Persisted preprocessing/model assets
├── app.py                             # Streamlit application
├── main.py                            # MongoDB data-ingestion entry point
├── push_data.py                       # CSV-to-MongoDB loader
├── requirements.txt                   # Python dependencies
└── setup.py                            # Package installation metadata
```

## Troubleshooting

- **`MONGO_DB_URL` is missing:** Add it to `.env`, confirm `python-dotenv` is installed, and run the command from the repository root.
- **MongoDB connection fails:** Check the URI, credentials, network access list, TLS settings, and that the database user can read and write the target collection.
- **The Streamlit app cannot load artifacts:** Confirm that both files exist at the paths configured in `app.py`: the preprocessor under `data_transformation/transformed_object/preprocessing.pkl` and the model under `model_trainer/trained_model/model.pkl`.
- **A model or plot is absent:** Complete ingestion, validation, transformation, and training first. Generated artifacts are timestamped, so check the newest directory under `Artifacts/`.
- **Out-of-memory or slow processing:** The dataset is large and model comparison uses grid search. Use a machine with adequate memory, reduce the dataset for development, or reduce model search ranges.
- **Schema validation fails:** Compare the input header with `data_schema/schema.yaml`; the target column must be `mag` and all required schema columns must be present.
- **Import errors occur:** Activate the virtual environment and reinstall dependencies with `python -m pip install -r requirements.txt`.

## Deployment

The trained Random Forest model is deployed using Streamlit, enabling interactive magnitude estimation through a user-friendly web interface.

## Key Highlights

- Evaluated **9 supervised regression models**.
- Selected **Random Forest** as the best-performing model in the reported experiment.
- Achieved high predictive accuracy in the reported evaluation (R2 approximately 0.999).
- Used **SHAP** for model interpretability.
- Demonstrated real-world applicability through deployment.

## Note

This model is for research and demonstration purposes. It performs best for well-instrumented regions and highlights limitations when predicting rare, extreme earthquakes with sparse observational data.

# Earthquake Magnitude Estimation using Machine Learning

_(Supervised Machine Learning Approach)_

## 📌 Project Overview

This project presents an end-to-end supervised machine learning pipeline for estimating earthquake magnitude using historical seismic data.  
The system includes data ingestion, preprocessing, model training, evaluation, interpretability analysis, and deployment via a Streamlit web application.

---

### 🎤 Presentation Slides

🔗 **Presentation Link:**  
https://liveconcordia-my.sharepoint.com/:p:/g/personal/ha_sola_live_concordia_ca/IQDOrgLyvsZQSIBdvpGkEbEsAVTqZvb45AHox6H25TQqRs4?e=xQbkWF

---

### 🎥 Demo / Tool Video

🔗 **Demo Video Link:**  
https://drive.google.com/drive/folders/19xvg5ZLp-sWY_rz1jdPakZM57XEOTIo2?usp=sharing

The demo video showcases:

- The deployed Streamlit application
- Real-time earthquake magnitude prediction using user-provided seismic parameters
- Example real-world validation scenarios

---

### 💻 Source Code (GitHub Repository)

🔗 **GitHub Repository:**  
https://github.com/VINAY163581/COEN-691-Machine_Learning_Project-.git

This repository contains:

- Modular ML pipeline implementation
- Data preprocessing and feature engineering logic
- Model training and evaluation scripts
- SHAP-based interpretability analysis
- Streamlit deployment code

---

## 🚀 Deployment

The trained Random Forest model is deployed using **Streamlit**, enabling interactive magnitude estimation through a user-friendly web interface.

---

## 📊 Key Highlights

- Evaluated **9 supervised regression models**
- Selected **Random Forest** as the best-performing model
- Achieved high predictive accuracy (R² ≈ 0.999)
- Used **SHAP** for model interpretability
- Demonstrated real-world applicability through deployment

---

## 🧠 Note

The model performs best for well-instrumented regions and highlights limitations when predicting rare, extreme earthquakes with sparse observational data.
