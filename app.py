"""
AgriSense - Smart Crop Yield & Profit Prediction System
Streamlit Application for Farmers

Features:
- Crop yield prediction using ML
- Profit calculation
- Risk assessment
- What-If simulation
- Explainable AI output
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Page configuration
st.set_page_config(
    page_title="AgriSense - Smart Crop Prediction",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #558B2F;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F1F8E9;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 0.5rem 0;
    }
    .risk-high {
        background-color: #FFEBEE;
        color: #C62828;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #FFF3E0;
        color: #EF6C00;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-low {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .explanation-box {
    background: linear-gradient(135deg, #E3F2FD, #BBDEFB);
    color: #0D47A1;
    padding: 1.2rem;
    border-radius: 12px;
    border-left: 6px solid #1565C0;
    margin: 1rem 0;
    font-weight: 500;
    }
    .whatif-box {
        background-color: #FFF8E1;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FFA000;
        margin: 1rem 0;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 2rem;
    }
    .stButton>button:hover {
        background-color: #45A049;
    }
</style>
""", unsafe_allow_html=True)


# ============== MODEL LOADING ==============
@st.cache_resource
def load_model():
    """Load the trained model and label encoder."""
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'model', 'yield_prediction_model.pkl')
        encoder_path = os.path.join(current_dir, 'model', 'label_encoder.pkl')
        
        model = joblib.load(model_path)
        label_encoder = joblib.load(encoder_path)
        
        return model, label_encoder
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None


# ============== CONSTANTS ==============
# Mandi prices (₹ per quintal)
CROP_PRICES = {
    'Rice': 2200,
    'Wheat': 2100,
    'Maize': 1800
}

# Fixed cost per hectare
COST_PER_HECTARE = 25000

# Optimal thresholds for explanation
OPTIMAL_THRESHOLDS = {
    'rainfall': {'min': 600, 'max': 1200, 'unit': 'mm'},
    'temperature': {'min': 20, 'max': 30, 'unit': '°C'},
    'nitrogen': {'min': 50, 'max': 100, 'unit': 'kg/ha'},
    'phosphorus': {'min': 30, 'max': 55, 'unit': 'kg/ha'},
    'potassium': {'min': 35, 'max': 70, 'unit': 'kg/ha'},
    'ph': {'min': 6.0, 'max': 7.0, 'unit': ''}
}


# ============== PREDICTION FUNCTION ==============
def predict_yield(model, label_encoder, crop, rainfall, temperature, nitrogen, 
                   phosphorus, potassium, ph):
    """
    Predict crop yield using the trained model.
    
    Returns:
        float: Predicted yield in quintals per hectare
    """
    # Encode crop
    crop_encoded = label_encoder.transform([crop])[0]
    
    # Create feature array
    features = np.array([[crop_encoded, rainfall, temperature, nitrogen, 
                          phosphorus, potassium, ph]])
    
    # Predict
    prediction = model.predict(features)[0]
    
    return max(0, prediction)  # Ensure non-negative yield


# ============== PROFIT CALCULATION ==============
def calculate_profit(yield_value, crop):
    """
    Calculate profit based on yield and crop price.
    
    Args:
        yield_value (float): Predicted yield in quintals/hectare
        crop (str): Crop name
        
    Returns:
        float: Estimated profit in ₹
    """
    price_per_quintal = CROP_PRICES.get(crop, 2000)
    revenue = yield_value * price_per_quintal
    profit = revenue - COST_PER_HECTARE
    return profit


# ============== RISK ASSESSMENT ==============
def assess_risk(rainfall, nitrogen):
    """
    Assess risk level based on rainfall and nitrogen levels.
    
    Args:
        rainfall (float): Rainfall in mm
        nitrogen (float): Nitrogen level
        
    Returns:
        str: Risk level (High / Medium / Low)
    """
    if rainfall < 500 or nitrogen < 40:
        return "High"
    elif 500 <= rainfall <= 800:
        return "Medium"
    else:
        return "Low"


def get_risk_css_class(risk_level):
    """Get CSS class for risk level."""
    risk_classes = {
        'High': 'risk-high',
        'Medium': 'risk-medium',
        'Low': 'risk-low'
    }
    return risk_classes.get(risk_level, 'risk-low')


# ============== EXPLAINABLE AI ==============
def generate_explanation(inputs, predicted_yield, crop):
    """
    Generate explanation for the prediction.
    
    Args:
        inputs (dict): Input parameters
        predicted_yield (float): Predicted yield
        crop (str): Crop type
        
    Returns:
        str: Explanation text
    """
    explanations = []
    factors = []
    
    # Check each parameter against optimal thresholds
    for param, value in inputs.items():
        if param in OPTIMAL_THRESHOLDS:
            threshold = OPTIMAL_THRESHOLDS[param]
            if value < threshold['min']:
                factors.append((param, 'low', threshold['min'] - value))
            elif value > threshold['max']:
                factors.append((param, 'high', value - threshold['max']))
    
    # Sort factors by severity
    factors.sort(key=lambda x: x[2], reverse=True)
    
    # Generate explanation
    if not factors:
        explanations.append(f"✅ All parameters are within optimal range. Good conditions for {crop} cultivation!")
    else:
        # Primary factor
        primary = factors[0]
        param_name = primary[0].capitalize()
        
        if primary[1] == 'low':
            explanations.append(f"⚠️ Predicted yield is affected by low {param_name} level.")
        else:
            explanations.append(f"⚠️ Predicted yield is affected by high {param_name} level.")
        
        # Secondary factors
        if len(factors) > 1:
            secondary_names = [f[0] for f in factors[1:3]]
            if secondary_names:
                explanations.append(f"📊 Additional factors: {', '.join(secondary_names).capitalize()} levels need attention.")
    
    # Crop-specific advice
    crop_advice = {
        'Rice': "Rice requires abundant water and warm temperatures.",
        'Wheat': "Wheat grows best in moderate temperatures with adequate moisture.",
        'Maize': "Maize needs well-balanced nutrients and consistent moisture."
    }
    explanations.append(f"💡 {crop_advice.get(crop, '')}")
    
    return "\n\n".join(explanations)


# ============== WHAT-IF SIMULATION ==============
def run_whatif_simulation(model, label_encoder, inputs, scenario):
    """
    Run what-if scenario simulation.
    
    Args:
        model: Trained model
        label_encoder: Label encoder
        inputs (dict): Original inputs
        scenario (str): Scenario name
        
    Returns:
        dict: Modified inputs and new prediction
    """
    modified_inputs = inputs.copy()
    
    if scenario == "Increase Nitrogen by 10%":
        modified_inputs['nitrogen'] = inputs['nitrogen'] * 1.10
    elif scenario == "Decrease Rainfall by 15%":
        modified_inputs['rainfall'] = inputs['rainfall'] * 0.85
    elif scenario == "Increase Temperature by 2°C":
        modified_inputs['temperature'] = inputs['temperature'] + 2
    elif scenario == "Optimize pH to 6.5":
        modified_inputs['ph'] = 6.5
    
    # Predict with modified inputs
    new_yield = predict_yield(
        model, label_encoder,
        modified_inputs['crop'],
        modified_inputs['rainfall'],
        modified_inputs['temperature'],
        modified_inputs['nitrogen'],
        modified_inputs['phosphorus'],
        modified_inputs['potassium'],
        modified_inputs['ph']
    )
    
    return modified_inputs, new_yield


def create_comparison_chart(original_yield, scenarios_results):
    """
    Create a bar chart comparing original and what-if scenarios.
    
    Args:
        original_yield (float): Original predicted yield
        scenarios_results (list): List of (scenario_name, yield) tuples
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    labels = ['Original'] + [s[0] for s in scenarios_results]
    yields = [original_yield] + [s[1] for s in scenarios_results]
    
    # Colors
    colors = ['#4CAF50'] + ['#FF9800'] * len(scenarios_results)
    
    # Create bars
    bars = ax.bar(labels, yields, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, yield_val in zip(bars, yields):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{yield_val:.1f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Customize chart
    ax.set_ylabel('Yield (Quintals/Hectare)', fontsize=12, fontweight='bold')
    ax.set_title('Yield Comparison: Original vs What-If Scenarios', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(0, max(yields) * 1.15)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Rotate x labels for better readability
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    
    return fig


# ============== MAIN APPLICATION ==============
def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<div class="main-header">🌾 AgriSense</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Smart Crop Yield & Profit Prediction System</div>', unsafe_allow_html=True)
    
    # Load model
    model, label_encoder = load_model()
    
    if model is None:
        st.error("❌ Failed to load model. Please train the model first by running: python model/train_model.py")
        return
    
    # Sidebar for inputs
    st.sidebar.markdown("## 🌱 Input Parameters")
    st.sidebar.markdown("---")
    
    # Crop selection
    crop = st.sidebar.selectbox(
        "Select Crop",
        options=['Rice', 'Wheat', 'Maize'],
        help="Choose the crop you want to predict yield for"
    )
    
    st.sidebar.markdown("### 🧪 Soil Parameters")
    
    # Soil inputs
    nitrogen = st.sidebar.slider(
        "Nitrogen (N) - kg/ha",
        min_value=0.0,
        max_value=150.0,
        value=70.0,
        step=1.0,
        help="Amount of Nitrogen in soil (kg per hectare)"
    )
    
    phosphorus = st.sidebar.slider(
        "Phosphorus (P) - kg/ha",
        min_value=0.0,
        max_value=100.0,
        value=40.0,
        step=1.0,
        help="Amount of Phosphorus in soil (kg per hectare)"
    )
    
    potassium = st.sidebar.slider(
        "Potassium (K) - kg/ha",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=1.0,
        help="Amount of Potassium in soil (kg per hectare)"
    )
    
    ph = st.sidebar.slider(
        "Soil pH",
        min_value=4.0,
        max_value=9.0,
        value=6.5,
        step=0.1,
        help="pH level of the soil (optimal: 6.0-7.0)"
    )
    
    st.sidebar.markdown("### 🌤️ Weather Parameters")
    
    # Weather inputs
    rainfall = st.sidebar.slider(
        "Rainfall - mm",
        min_value=0.0,
        max_value=2000.0,
        value=800.0,
        step=10.0,
        help="Annual/Seasonal rainfall in millimeters"
    )
    
    temperature = st.sidebar.slider(
        "Temperature - °C",
        min_value=5.0,
        max_value=45.0,
        value=25.0,
        step=0.5,
        help="Average temperature in Celsius"
    )
    
    st.sidebar.markdown("---")
    
    # Predict button
    predict_button = st.sidebar.button("🔮 Predict Yield", use_container_width=True)
    
    # Main content area
    if predict_button:
        # Store inputs
        inputs = {
            'crop': crop,
            'rainfall': rainfall,
            'temperature': temperature,
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'ph': ph
        }
        
        # Save to session state for what-if analysis
        st.session_state['inputs'] = inputs
        st.session_state['predicted'] = True
        
        # Make prediction
        predicted_yield = predict_yield(
            model, label_encoder, crop, rainfall, temperature, 
            nitrogen, phosphorus, potassium, ph
        )
        
        st.session_state['predicted_yield'] = predicted_yield
        
        # Calculate profit
        profit = calculate_profit(predicted_yield, crop)
        
        # Assess risk
        risk_level = assess_risk(rainfall, nitrogen)
        
        # Generate explanation
        explanation = generate_explanation(inputs, predicted_yield, crop)
        
        # Display results
        st.markdown("## 📊 Prediction Results")
        st.markdown("---")
        
        # Metrics in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric(
                label="🌾 Predicted Yield",
                value=f"{predicted_yield:.2f} q/ha"
            )
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            risk_class = get_risk_css_class(risk_level)
            st.markdown(f"**⚠️ Risk Level**")
            st.markdown(f'<div class="{risk_class}">{risk_level} Risk</div>', 
                       unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            profit_color = "green" if profit > 0 else "red"
            st.metric(
                label="💰 Estimated Profit",
                value=f"₹{profit:,.0f}/ha"
            )
            st.markdown(f"<small>At ₹{CROP_PRICES[crop]:,}/quintal</small>", 
                       unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Explanation section
        st.markdown("### 🧠 AI Explanation")
        st.markdown(f'<div class="explanation-box">{explanation}</div>', 
                   unsafe_allow_html=True)
        
        # What-If Simulation Section
        st.markdown("---")
        st.markdown("## 🔄 What-If Simulator")
        st.markdown("Select scenarios to compare with your original prediction:")
        
        # Initialize session state for scenario checkboxes if not exists
        if 'scenario_nitrogen' not in st.session_state:
            st.session_state['scenario_nitrogen'] = False
        if 'scenario_rainfall' not in st.session_state:
            st.session_state['scenario_rainfall'] = False
        if 'scenario_temp' not in st.session_state:
            st.session_state['scenario_temp'] = False
        if 'scenario_ph' not in st.session_state:
            st.session_state['scenario_ph'] = False
        
        # What-if checkboxes (work better than buttons for this use case)
        whatif_col1, whatif_col2, whatif_col3, whatif_col4 = st.columns(4)
        
        with whatif_col1:
            st.session_state['scenario_nitrogen'] = st.checkbox(
                "⬆️ +10% Nitrogen", 
                value=st.session_state['scenario_nitrogen']
            )
        
        with whatif_col2:
            st.session_state['scenario_rainfall'] = st.checkbox(
                "⬇️ -15% Rainfall", 
                value=st.session_state['scenario_rainfall']
            )
        
        with whatif_col3:
            st.session_state['scenario_temp'] = st.checkbox(
                "🌡️ +2°C Temp", 
                value=st.session_state['scenario_temp']
            )
        
        with whatif_col4:
            st.session_state['scenario_ph'] = st.checkbox(
                "⚗️ pH to 6.5", 
                value=st.session_state['scenario_ph']
            )
        
        # Build scenarios list based on checkboxes
        scenarios_results = []
        
        if st.session_state['scenario_nitrogen']:
            scenarios_results.append(
                ("+10% Nitrogen", 
                 run_whatif_simulation(model, label_encoder, inputs, 
                                      "Increase Nitrogen by 10%")[1])
            )
        
        if st.session_state['scenario_rainfall']:
            scenarios_results.append(
                ("-15% Rainfall", 
                 run_whatif_simulation(model, label_encoder, inputs, 
                                      "Decrease Rainfall by 15%")[1])
            )
        
        if st.session_state['scenario_temp']:
            scenarios_results.append(
                ("+2°C Temperature", 
                 run_whatif_simulation(model, label_encoder, inputs, 
                                      "Increase Temperature by 2°C")[1])
            )
        
        if st.session_state['scenario_ph']:
            scenarios_results.append(
                ("Optimal pH 6.5", 
                 run_whatif_simulation(model, label_encoder, inputs, 
                                      "Optimize pH to 6.5")[1])
            )
        
        # Run all scenarios button
        if st.button("🚀 Run All Scenarios", use_container_width=True):
            st.session_state['scenario_nitrogen'] = True
            st.session_state['scenario_rainfall'] = True
            st.session_state['scenario_temp'] = True
            st.session_state['scenario_ph'] = True
            st.rerun()
        
        # Clear all button
        if st.button("🔄 Clear All Scenarios", use_container_width=True):
            st.session_state['scenario_nitrogen'] = False
            st.session_state['scenario_rainfall'] = False
            st.session_state['scenario_temp'] = False
            st.session_state['scenario_ph'] = False
            st.rerun()
        
        # Display comparison if any scenarios are selected
        if scenarios_results:
            
            # Comparison table
            st.markdown("### 📋 Comparison Table")
            
            comparison_data = {
                'Scenario': ['Original'] + [s[0] for s in scenarios_results],
                'Predicted Yield (q/ha)': [f"{predicted_yield:.2f}"] + 
                                          [f"{s[1]:.2f}" for s in scenarios_results],
                'Change': ['-'] + 
                         [f"{((s[1] - predicted_yield) / predicted_yield * 100):+.1f}%" 
                          for s in scenarios_results],
                'Est. Profit (₹/ha)': [f"{calculate_profit(predicted_yield, crop):,.0f}"] + 
                                     [f"{calculate_profit(s[1], crop):,.0f}" 
                                      for s in scenarios_results]
            }
            
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            # Comparison chart
            st.markdown("### 📊 Visualization")
            fig = create_comparison_chart(predicted_yield, scenarios_results)
            st.pyplot(fig)
            
            # Insights
            st.markdown("### 💡 Key Insights")
            
            # Find best and worst scenarios
            all_scenarios = [("Original", predicted_yield)] + scenarios_results
            best_scenario = max(all_scenarios, key=lambda x: x[1])
            worst_scenario = min(all_scenarios, key=lambda x: x[1])
            
            insight_col1, insight_col2 = st.columns(2)
            
            with insight_col1:
                st.success(f"✅ **Best Scenario:** {best_scenario[0]} "
                          f"({best_scenario[1]:.2f} q/ha)")
            
            with insight_col2:
                st.warning(f"⚠️ **Worst Scenario:** {worst_scenario[0]} "
                          f"({worst_scenario[1]:.2f} q/ha)")
    
    else:
        # Welcome message when no prediction yet
        st.markdown("## 👋 Welcome to AgriSense!")
        st.markdown("---")
        
        welcome_col1, welcome_col2 = st.columns([2, 1])
        
        with welcome_col1:
            st.markdown("""
            ### 🌾 What is AgriSense?
            
            AgriSense is an AI-powered decision support system designed to help farmers make 
            **data-driven and profit-oriented decisions** for crop cultivation.
            
            ### ✨ Key Features:
            
            - **🤖 AI-Powered Yield Prediction** using Machine Learning
            - **💰 Profit Estimation** based on current mandi prices
            - **⚠️ Risk Assessment** for informed decision making
            - **🔄 What-If Simulator** to test different scenarios
            - **🧠 Explainable AI** to understand prediction factors
            
            ### 🚀 How to Use:
            
            1. Select your crop from the sidebar
            2. Enter soil parameters (N, P, K, pH)
            3. Enter weather conditions (Rainfall, Temperature)
            4. Click **"Predict Yield"** to see results
            5. Try **What-If scenarios** to optimize your yield!
            """)
        
        with welcome_col2:
            st.markdown("""
            ### 🌾 Supported Crops
            
            | Crop | Price (₹/q) |
            |------|-------------|
            | Rice | 2,200 |
            | Wheat | 2,100 |
            | Maize | 1,800 |
            
            ### 📊 Model Performance
            
            - **Algorithm:** Random Forest
            - **R² Score:** ~0.85
            - **MAE:** ~5.5 q/ha
            """)
        
        st.info("👈 **Get started by entering your farm parameters in the sidebar!**")

    # Footer
    st.markdown("---")
    st.markdown("<center><small>🌾 AgriSense - Smart Farming Decision Support System | "
                "Powered by Machine Learning</small></center>", 
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
