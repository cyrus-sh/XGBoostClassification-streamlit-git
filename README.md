# XGBoost Hotel Booking Classification

A comprehensive machine learning project that uses XGBoost to predict hotel booking cancellations. This project includes a Streamlit web application, FastAPI REST API, and a complete training pipeline.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Information Display](#model-information-display)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements an XGBoost classifier to predict whether a hotel booking will be canceled or not. The model uses various features such as lead time, arrival date, stay duration, guest information, and booking characteristics to make predictions.

The project provides three ways to use the model:
1. **Streamlit Web Application** - User-friendly interface for predictions
2. **FastAPI REST API** - Programmatic access via HTTP endpoints
3. **Local Python Scripts** - Direct model usage in Python code

## ✨ Features

### Core Features
- **XGBoost Classification**: Implementation of gradient boosting for binary classification
- **Hyperparameter Tuning**: Randomized search for optimal model parameters
- **Model Evaluation**: Cross-validation and comprehensive accuracy metrics
- **Feature Importance**: Analysis of important features
- **Model Metadata**: Complete model information storage and display

### Application Features
- **Streamlit Web App**: 
  - Beautiful and intuitive user interface
  - File upload (CSV/TXT) for batch predictions
  - Real-time model information display
  - Detailed prediction results with probabilities
  - Results download capability
  - Support for both local model and API-based predictions

- **FastAPI REST API**:
  - RESTful endpoints for predictions
  - Single and batch prediction support
  - Health check endpoint
  - Model information endpoint
  - Interactive API documentation (Swagger UI)

- **Enhanced Model Display**:
  - Visual model status indicators
  - Key metrics (test accuracy, CV accuracy)
  - Dataset information (features, samples)
  - Hyperparameters organized by category
  - Feature names list
  - Training configuration details

## 🔧 Prerequisites

Before running this project, make sure you have the following installed:

- **Python 3.8+** (Python 3.9 or higher recommended)
- **pip** (Python package installer)
- **Git** (for cloning the repository)

## 📦 Installation

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd XGBoostClassification-streamlit-git
```

### Step 2: Create a Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install the following packages:
- `pandas` - Data manipulation and analysis
- `xgboost` - Gradient boosting framework
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning utilities
- `matplotlib` - Data visualization
- `streamlit` - Web application framework
- `fastapi` - Modern REST API framework
- `uvicorn` - ASGI server
- `requests` - HTTP library
- `pydantic` - Data validation

## 🚀 Usage

### Step 1: Train the Model

Before using the application, you need to train the model:

```bash
python app/training/train.py
```

Or use the helper script:

```bash
python app/run_training.py
```

This process may take several minutes. After completion, the model will be saved to:
- `app/models/best_xgboost_model.pkl` - The trained model
- `app/models/model_metadata.json` - Model metadata and information

### Step 2: Run the Application

#### Option 1: Streamlit Web Application (Recommended)

```bash
streamlit run app/streamlit_app.py
```

The application will automatically open in your browser. You can:
- Upload CSV or TXT files for batch predictions
- View detailed model information
- See prediction results with probabilities
- Download results as CSV

#### Option 2: FastAPI REST API

```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Then visit `http://localhost:8000/docs` for interactive API documentation.

#### Option 3: Combined (Streamlit + FastAPI)

1. In one terminal, start FastAPI:
```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

2. In another terminal, start Streamlit:
```bash
streamlit run app/streamlit_app.py
```

3. In Streamlit, select "استفاده از FastAPI" (Use FastAPI) option.

## 📁 Project Structure

```
XGBoostClassification-streamlit-git/
│
├── app/
│   ├── __init__.py
│   ├── config.py              # Configuration settings
│   ├── utils.py               # Utility functions
│   ├── streamlit_app.py       # Streamlit web application
│   ├── run_training.py        # Training helper script
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py           # Model training script
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py            # FastAPI application
│   │
│   ├── models/
│   │   ├── best_xgboost_model.pkl    # Trained model
│   │   └── model_metadata.json       # Model metadata
│   │
│   ├── test-data/             # Sample test files
│   │   ├── test.csv
│   │   └── target-test.txt
│   │
│   └── QUICKSTART_FA.md       # Quick start guide (Persian)
│
├── hotel_bookings_clean.csv   # Dataset file
├── requirements.txt            # Python dependencies
├── README.md                   # English documentation
└── README_FA.md                # Persian documentation
```

## 📊 Dataset

The project uses the **Hotel Booking Demand Dataset** which contains:
- **119,210 rows** of booking data
- **53 columns** including 52 features and 1 target variable
- **Target Variable**: `is_canceled` (binary: 1 = canceled, 0 = not canceled)

### Dataset Features Include:
- Lead time
- Arrival date information (week number, day, month)
- Stay duration (weekend nights, week nights)
- Guest information (adults, children, babies)
- Booking characteristics (repeated guest, previous cancellations)
- Hotel type (City/Resort)
- Meal type
- Market segment
- Distribution channel
- Deposit type
- Customer type
- And more...

**Dataset Source**: [Kaggle - Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

### Input File Format

For predictions, your input file should:
- Have **exactly 52 columns** (without the target column)
- Contain only numeric values
- Be in CSV or TXT format
- Columns can be separated by comma (CSV) or tab (TXT)
- Header row is optional

## 📈 Model Information Display

When the model is loaded, comprehensive information is displayed in a beautiful, organized format:

### In the Sidebar:
- **Model Status**: Visual indicator showing model is ready
- **Key Metrics**: Test accuracy and Cross-Validation accuracy
- **Dataset Information**: Number of features, training samples, test samples
- **Hyperparameters**: Organized by category (learning, tree, other parameters)
- **Feature Names**: Complete list of all 52 features
- **Training Configuration**: Random state, test size, etc.

### In the Main Area:
- **Status Card**: Gradient-colored card showing model is ready
- **Quick Stats**: Key metrics displayed in columns:
  - Test Accuracy
  - CV Accuracy
  - Number of Features
  - Training Samples

All information is displayed using Streamlit's visual components with icons, metrics, and expandable sections for better organization.

## 🔌 API Documentation

### FastAPI Endpoints

#### Health Check
```bash
GET /health
```
Returns API health status.

#### Model Information
```bash
GET /model/info
```
Returns model type and metadata.

#### Single Prediction
```bash
POST /predict
Content-Type: application/json

{
  "features": [0, 342, 27, 1, 7, ...]  # 52 features
}
```

#### Batch Prediction
```bash
POST /predict/batch
Content-Type: application/json

{
  "data": [
    [0, 342, 27, 1, 7, ...],  # Record 1
    [5, 100, 15, 2, 3, ...]   # Record 2
  ]
}
```

Visit `http://localhost:8000/docs` for interactive API documentation with Swagger UI.

## 📈 Model Performance

The model achieves the following performance after hyperparameter tuning:

- **Cross-Validation Accuracy**: ~81-84% (varies based on hyperparameters)
- **Test Accuracy**: ~81-84% (varies based on hyperparameters)

### Hyperparameter Search Space:
- `max_depth`: 3-11
- `alpha`: 0, 0.001, 0.01, 0.1, 1
- `subsample`: 0.5, 0.75, 1
- `learning_rate`: 0.01 to 0.5 (various values)
- `n_estimators`: 10, 25, 40, 50, 100

The best parameters are found using RandomizedSearchCV and saved in the model metadata.

## 🔍 Key Insights

- The dataset shows an imbalanced distribution of canceled vs. non-canceled bookings
- Lead time and temporal features are highly correlated with cancellations
- XGBoost effectively captures non-linear relationships in the data
- Hyperparameter tuning significantly improves model performance
- The model provides probability scores for better decision-making

## 🐛 Troubleshooting

### Error: "Model file not found"
**Solution**: Train the model first:
```bash
python app/training/train.py
```

### Error: "Expected 52 features, got X"
**Solution**: Ensure your input file has exactly 52 columns. Use `hotel_bookings_clean.csv` as a reference.

### Error: "Connection to API failed"
**Solution**: 
1. Make sure FastAPI is running
2. Check the API URL in the sidebar (default: http://localhost:8000)
3. Or use the "استفاده از مدل محلی" (Use Local Model) option

### Error: "Data contains missing values"
**Solution**: The application automatically fills missing values with 0, but ensure your data is properly formatted.

## 🤝 Contributing

Contributions are welcome! If you'd like to contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 Notes

- Always train the model before using the application
- Input data must have exactly 52 columns
- For best results, use the same data format as the training data
- The trained model is saved in `app/models/`
- Model metadata includes all training information for reference

## 📄 License

This project is open source and available for educational purposes.

---

**Note**: For Persian documentation, see [README_FA.md](README_FA.md). For quick start guide, see [app/QUICKSTART_FA.md](app/QUICKSTART_FA.md).
