"""
Streamlit application for Hotel Bookings Classification
"""
import streamlit as st
import pandas as pd
import numpy as np
import requests
import sys
from pathlib import Path
from io import StringIO
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import MODEL_FILE
from app.utils import load_model, validate_input_data, prepare_prediction_data, predict_batch, predict_proba_batch

# Page configuration
st.set_page_config(
    page_title="Hotel Bookings Classification",
    page_icon="🏨",
    layout="wide"
)

# Title
st.title("🏨 Hotel Bookings Cancellation Prediction")
st.markdown("---")

# Initialize session state
if 'predictions' not in st.session_state:
    st.session_state.predictions = []
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_metadata' not in st.session_state:
    st.session_state.model_metadata = None


@st.cache_resource
def load_cached_model():
    """Load model with caching"""
    try:
        model, metadata = load_model()
        return model, metadata, True
    except Exception as e:
        return None, None, False


def load_model_locally():
    """Load model locally"""
    try:
        model, metadata = load_model()
        st.session_state.model = model
        st.session_state.model_metadata = metadata
        st.session_state.model_loaded = True
        return True
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Please train the model first by running: `python app/training/train.py`")
        return False


def predict_with_api(data: pd.DataFrame, api_url: str = "http://localhost:8000"):
    """Predict using FastAPI"""
    try:
        # Convert to list of lists
        data_list = data.values.tolist()
        
        # Make API request
        response = requests.post(
            f"{api_url}/predict/batch",
            json={"data": data_list},
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['predictions'], None
        else:
            return None, f"API Error: {response.status_code} - {response.text}"
    
    except requests.exceptions.ConnectionError:
        return None, "Failed to connect to API. Please make sure FastAPI is running."
    except Exception as e:
        return None, f"API connection error: {str(e)}"


def predict_locally(data: pd.DataFrame):
    """Predict using local model"""
    try:
        if st.session_state.model is None:
            return None, "Model not loaded"
        
        # Get feature names from metadata if available
        feature_names = None
        if st.session_state.model_metadata and 'feature_names' in st.session_state.model_metadata:
            feature_names = st.session_state.model_metadata['feature_names']
        else:
            # If feature names are not in metadata, this is a problem
            return None, "Model metadata missing feature names. Please retrain the model."
        
        # Check if number of columns matches
        if data.shape[1] != len(feature_names):
            return None, f"Column count mismatch: Expected {len(feature_names)} columns, got {data.shape[1]}"
        
        # Prepare data with correct column names
        data = prepare_prediction_data(data, feature_names=feature_names)
        
        # Predict
        predictions = predict_batch(st.session_state.model, data)
        probabilities = predict_proba_batch(st.session_state.model, data)
        
        # Format results
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                "record_id": i + 1,
                "prediction": int(pred),
                "prediction_label": "Canceled" if int(pred) == 1 else "Not Canceled",
                "probability": float(prob[int(pred)]),
                "probability_class_0": float(prob[0]),
                "probability_class_1": float(prob[1])
            })
        
        return results, None
    
    except Exception as e:
        return None, f"Prediction error: {str(e)}"


# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Model loading option
    use_api = st.radio(
        "Prediction Method:",
        ["Use Local Model", "Use FastAPI"],
        help="Choose whether to use local model or API"
    )
    
    if use_api == "Use Local Model":
        if not st.session_state.model_loaded:
            if st.button("Load Model"):
                with st.spinner("Loading model..."):
                    if load_model_locally():
                        st.success("Model loaded successfully!")
                        st.rerun()
    else:
        api_url = st.text_input(
            "API URL:",
            value="http://localhost:8000",
            help="FastAPI server address"
        )
        
        if st.button("Check API Connection"):
            try:
                response = requests.get(f"{api_url}/health", timeout=5)
                if response.status_code == 200:
                    st.success("✅ API is available")
                else:
                    st.error("❌ API is not available")
            except:
                st.error("❌ Failed to connect to API")
    
    st.markdown("---")
    st.markdown("### 📊 Model Information")
    if st.session_state.model_loaded and st.session_state.model_metadata:
        metadata = st.session_state.model_metadata
        
        # Display model status
        st.success("✅ Model loaded successfully")
        
        # Key metrics in columns
        if 'test_accuracy' in metadata or 'best_cv_accuracy' in metadata:
            col1, col2 = st.columns(2)
            with col1:
                if 'test_accuracy' in metadata:
                    st.metric(
                        "🎯 Test Accuracy",
                        f"{metadata['test_accuracy']:.2%}",
                        help="Model accuracy on test data"
                    )
            with col2:
                if 'best_cv_accuracy' in metadata:
                    st.metric(
                        "📈 Cross-Validation Accuracy",
                        f"{metadata['best_cv_accuracy']:.2%}",
                        help="Best accuracy in Cross-Validation"
                    )
        
        # Dataset information
        if 'n_features' in metadata or 'n_train_samples' in metadata:
            with st.expander("📋 Dataset Information", expanded=False):
                col1, col2, col3 = st.columns(3)
                if 'n_features' in metadata:
                    with col1:
                        st.metric("Number of Features", metadata['n_features'])
                if 'n_train_samples' in metadata:
                    with col2:
                        st.metric("Training Samples", f"{metadata['n_train_samples']:,}")
                if 'n_test_samples' in metadata:
                    with col3:
                        st.metric("Test Samples", f"{metadata['n_test_samples']:,}")
                
                if 'test_size' in metadata:
                    st.info(f"Data split ratio: {metadata['test_size']:.1%} test")
        
        # Hyperparameters
        if 'best_parameters' in metadata and metadata['best_parameters']:
            with st.expander("⚙️ Model Hyperparameters", expanded=False):
                params = metadata['best_parameters']
                
                # Group parameters by category
                learning_params = {}
                tree_params = {}
                other_params = {}
                
                for key, value in params.items():
                    if 'learning_rate' in key or 'eta' in key:
                        learning_params[key] = value
                    elif 'max_depth' in key or 'min_child' in key or 'tree' in key or 'gamma' in key:
                        tree_params[key] = value
                    elif 'subsample' in key or 'colsample' in key or 'reg' in key:
                        other_params[key] = value
                    else:
                        other_params[key] = value
                
                if learning_params:
                    st.markdown("**Learning Parameters:**")
                    for key, value in learning_params.items():
                        st.write(f"  • **{key}**: `{value}`")
                
                if tree_params:
                    st.markdown("**Tree Parameters:**")
                    for key, value in tree_params.items():
                        st.write(f"  • **{key}**: `{value}`")
                
                if other_params:
                    st.markdown("**Other Parameters:**")
                    for key, value in other_params.items():
                        if key not in learning_params and key not in tree_params:
                            st.write(f"  • **{key}**: `{value}`")
        
        # Feature names (if available)
        if 'feature_names' in metadata and metadata['feature_names']:
            with st.expander(f"🔤 Feature List ({len(metadata['feature_names'])} features)", expanded=False):
                # Display in columns for better readability
                n_cols = 3
                cols = st.columns(n_cols)
                features = metadata['feature_names']
                
                for idx, feature in enumerate(features):
                    with cols[idx % n_cols]:
                        st.text(f"{idx + 1}. {feature}")
        
        # Training configuration
        if 'random_state' in metadata:
            with st.expander("🔧 Training Configuration", expanded=False):
                if 'random_state' in metadata:
                    st.write(f"**Random State**: `{metadata['random_state']}`")
                if 'test_size' in metadata:
                    st.write(f"**Test Size**: `{metadata['test_size']:.1%}`")
        
        # Model type
        st.info("🤖 **Model Type**: XGBoost Classifier")
    else:
        st.info("ℹ️ Model not loaded yet. Use the button above to load the model.")


# Main content
# Display model status if loaded
if st.session_state.model_loaded and st.session_state.model_metadata:
    metadata = st.session_state.model_metadata
    
    # Create a nice status card
    st.markdown("""
    <div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
                padding: 20px; 
                border-radius: 10px; 
                color: white; 
                margin-bottom: 20px;'>
        <h3 style='color: white; margin: 0;'>✅ Model Ready to Use</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Quick stats in columns
    if 'test_accuracy' in metadata or 'best_cv_accuracy' in metadata or 'n_features' in metadata:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'test_accuracy' in metadata:
                st.metric("🎯 Test Accuracy", f"{metadata['test_accuracy']:.2%}")
        
        with col2:
            if 'best_cv_accuracy' in metadata:
                st.metric("📈 CV Accuracy", f"{metadata['best_cv_accuracy']:.2%}")
        
        with col3:
            if 'n_features' in metadata:
                st.metric("🔢 Number of Features", metadata['n_features'])
        
        with col4:
            if 'n_train_samples' in metadata:
                st.metric("📊 Training Samples", f"{metadata['n_train_samples']:,}")
    
    st.markdown("---")

st.header("📤 Upload Data File")

# File upload
uploaded_file = st.file_uploader(
    "Upload CSV or TXT file",
    type=['csv', 'txt'],
    help="File must contain 52 feature columns (without target column)"
)

if uploaded_file is not None:
    try:
        # Read file
        if uploaded_file.name.endswith('.csv'):
            # Try different encodings
            try:
                df = pd.read_csv(uploaded_file)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='utf-8-sig')
        else:  # txt file
            content = uploaded_file.read().decode('utf-8')
            # Try to parse as CSV
            df = pd.read_csv(StringIO(content), sep='\t' if '\t' in content else ',')
        
        # If columns are numeric strings (like '70', '27'), they need to be renamed
        # This will be handled in prepare_prediction_data using feature_names from metadata
        
        st.success(f"✅ File read successfully: {df.shape[0]} records and {df.shape[1]} columns")
        
        # Display preview
        with st.expander("Data Preview", expanded=False):
            st.dataframe(df.head(10))
        
        # Validate data
        is_valid, error_msg = validate_input_data(df)
        
        if not is_valid:
            st.error(f"❌ Data validation error: {error_msg}")
        else:
            st.info("✅ Data is valid")
            
            # Predict button
            if st.button("🔮 Make Prediction", type="primary", use_container_width=True):
                with st.spinner("Making predictions..."):
                    if use_api == "Use FastAPI":
                        results, error = predict_with_api(df, api_url)
                    else:
                        if not st.session_state.model_loaded:
                            st.error("Please load the model first")
                            results, error = None, "Model not loaded"
                        else:
                            results, error = predict_locally(df)
                    
                    if error:
                        st.error(f"❌ {error}")
                    else:
                        st.session_state.predictions = results
                        st.success(f"✅ Predictions completed for {len(results)} records!")
                        st.rerun()
    
    except Exception as e:
        st.error(f"❌ Error reading file: {str(e)}")


# Display predictions
if st.session_state.predictions:
    st.markdown("---")
    st.header("📋 Prediction Results")
    
    # Convert to DataFrame for display
    results_df = pd.DataFrame(st.session_state.predictions)
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(results_df))
    with col2:
        canceled_count = len(results_df[results_df['prediction'] == 1])
        st.metric("Predicted Canceled", canceled_count)
    with col3:
        not_canceled_count = len(results_df[results_df['prediction'] == 0])
        st.metric("Predicted Not Canceled", not_canceled_count)
    with col4:
        avg_prob = results_df['probability'].mean()
        st.metric("Average Probability", f"{avg_prob:.2%}")
    
    # Display results table
    st.subheader("Results Table")
    
    # Format probability columns for display
    display_df = results_df.copy()
    display_df['Probability'] = display_df['probability'].apply(lambda x: f"{x:.2%}")
    display_df['Prob. Not Canceled'] = display_df['probability_class_0'].apply(lambda x: f"{x:.2%}")
    display_df['Prob. Canceled'] = display_df['probability_class_1'].apply(lambda x: f"{x:.2%}")
    display_df['Prediction'] = display_df['prediction_label']
    
    # Select columns to display
    display_columns = ['record_id', 'Prediction', 'Probability', 'Prob. Not Canceled', 'Prob. Canceled']
    display_df = display_df[display_columns]
    display_df.columns = ['Record ID', 'Prediction', 'Probability', 'Prob. Not Canceled', 'Prob. Canceled']
    
    st.dataframe(display_df, use_container_width=True, height=400)
    
    # Download results
    csv = results_df.to_csv(index=False, encoding='utf-8-sig')
    st.download_button(
        label="📥 Download Results (CSV)",
        data=csv,
        file_name=f"predictions_{int(time.time())}.csv",
        mime="text/csv"
    )
    
    # Clear predictions button
    if st.button("🗑️ Clear Results"):
        st.session_state.predictions = []
        st.rerun()


# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    <p>Hotel Bookings Classification App | Powered by XGBoost</p>
    </div>
    """,
    unsafe_allow_html=True
)

