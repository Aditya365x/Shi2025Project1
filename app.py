import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to import joblib, but continue without it if not available
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    st.warning("⚠️ Joblib is not installed. Using pickle for model loading.")

# Set page configuration
st.set_page_config(
    page_title="Crop Yield Prediction Model",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling (removed upload-box styling)
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4682B4;
        padding: 0.5rem 0;
    }
    .prediction-box {
        background-color: #F0F8FF;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 10px 0;
    }
    .info-box {
        background-color: #FFF8DC;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .stButton > button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 10px 24px;
    }
    .stButton > button:hover {
        background-color: #45a049;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🌾 Crop Yield Prediction Model</h1>', unsafe_allow_html=True)
st.markdown("""
This application predicts crop yield based on various agricultural parameters.
Fill in the details below to get a yield prediction for your selected crop.
""")

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

def load_model_from_file(uploaded_file):
    """Load model from uploaded file with fallback options"""
    try:
        if JOBLIB_AVAILABLE:
            try:
                # Try to load with joblib first
                model = joblib.load(uploaded_file)
                return model, "joblib"
            except:
                # If joblib fails, fall back to pickle
                uploaded_file.seek(0)  # Reset file pointer
                model = pickle.load(uploaded_file)
                return model, "pickle (fallback)"
        else:
            # Use pickle if joblib not available
            model = pickle.load(uploaded_file)
            return model, "pickle"
    except Exception as e:
        raise Exception(f"Failed to load model: {str(e)}")

# Sidebar for model upload
with st.sidebar:
    st.header("📁 Upload Model File")
    
    uploaded_file = st.file_uploader(
        "Choose a .pkl file",
        type=['pkl'],
        help="Upload your trained model file in .pkl format"
    )
    
    if uploaded_file is not None:
        try:
            # Load the model
            model, loader_type = load_model_from_file(uploaded_file)
            
            st.session_state.model = model
            st.session_state.model_loaded = True
            
            st.success(f"✅ Model loaded successfully using {loader_type}!")
            
            # Display model information
            st.markdown("---")
            st.subheader("📊 Model Information")
            try:
                # Try to get model type
                model_type = type(model).__name__
                st.write(f"**Model Type**: {model_type}")
                
                # Try to get feature count if available
                if hasattr(model, 'n_features_in_'):
                    st.write(f"**Number of Features**: {model.n_features_in_}")
                elif hasattr(model, 'n_features_'):
                    st.write(f"**Number of Features**: {model.n_features_}")
            except:
                st.write("**Model Type**: Unable to determine")
                
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            st.session_state.model_loaded = False
    else:
        st.info("⬆️ Please upload a .pkl model file to begin")
        st.session_state.model_loaded = False
    
    # Quick instructions
    st.markdown("---")
    st.subheader("ℹ️ How to Use")
    st.markdown("""
    1. Upload your `.pkl` model file
    2. Fill in all the parameters
    3. Click **Predict Yield**
    4. View your results!
    """)
    
    # Technical info
    st.markdown("---")
    st.subheader("🔧 Technical Info")
    st.write(f"**Joblib Available**: {JOBLIB_AVAILABLE}")
    st.write(f"**Pandas Version**: {pd.__version__}")
    st.write(f"**NumPy Version**: {np.__version__}")

# Main content area
if not st.session_state.model_loaded:
    st.warning("⚠️ Please upload a model file using the sidebar to continue.")
    st.stop()

# Get model from session state
model = st.session_state.model

# Create input form
with st.form("prediction_form"):
    st.markdown('<h3 class="sub-header">🌱 Crop Information</h3>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Crop selection
        crops = ['sunflower', 'mustard', 'soybean', 'safflower', 'niger seed', 
                'groundnut', 'castor', 'sesame']
        crop = st.selectbox("Select Crop 🌾", crops)
        
        # Variety group
        variety_options = ['early', 'late', 'mid']
        variety_group = st.selectbox("Variety Group 🏷️", variety_options)
        
        # Maturity days
        maturity_days = st.number_input(
            "Maturity Days 📅",
            min_value=60,
            max_value=200,
            value=120,
            step=5,
            help="Number of days from sowing to maturity"
        )
    
    with col2:
        # Base yield potential
        base_yield_potential_t_ha = st.number_input(
            "Base Yield Potential (t/ha) 📈",
            min_value=0.5,
            max_value=10.0,
            value=2.5,
            step=0.1,
            help="Expected yield potential under ideal conditions"
        )
        
        # Temperature parameters
        mean_temp_gs_C = st.number_input(
            "Mean Temperature Growing Season (°C) 🌡️",
            min_value=15.0,
            max_value=35.0,
            value=25.0,
            step=0.5,
            help="Average temperature during growing season"
        )
        
        temp_flowering_C = st.number_input(
            "Temperature at Flowering (°C) 🌸",
            min_value=15.0,
            max_value=35.0,
            value=25.0,
            step=0.5,
            help="Temperature during flowering stage"
        )
    
    with col3:
        # Rainfall parameters
        seasonal_rain_mm = st.number_input(
            "Seasonal Rainfall (mm) 🌧️",
            min_value=200.0,
            max_value=2000.0,
            value=600.0,
            step=50.0,
            help="Total rainfall during growing season"
        )
        
        rain_flowering_mm = st.number_input(
            "Rainfall at Flowering (mm) 🌧️🌸",
            min_value=0.0,
            max_value=500.0,
            value=100.0,
            step=10.0,
            help="Rainfall during flowering stage"
        )
        
        humidity_mean_pct = st.number_input(
            "Mean Humidity (%) 💧",
            min_value=30.0,
            max_value=90.0,
            value=65.0,
            step=1.0,
            help="Average relative humidity"
        )
    
    st.markdown("---")
    st.markdown('<h3 class="sub-header">🌞 Environmental Conditions</h3>', unsafe_allow_html=True)
    
    col4, col5, col6 = st.columns(3)
    
    with col4:
        solar_MJ_m2_day = st.number_input(
            "Solar Radiation (MJ/m²/day) ☀️",
            min_value=10.0,
            max_value=30.0,
            value=20.0,
            step=0.5,
            help="Daily solar radiation"
        )
        
        # Soil parameters
        soil_pH = st.slider(
            "Soil pH 🧪",
            min_value=4.0,
            max_value=9.0,
            value=6.5,
            step=0.1,
            help="Soil pH level (acidity/alkalinity)"
        )
        
        soil_oc_pct = st.number_input(
            "Soil Organic Carbon (%) 🌱",
            min_value=0.1,
            max_value=5.0,
            value=1.5,
            step=0.1,
            help="Organic carbon content in soil"
        )
    
    with col5:
        soil_texture = st.selectbox(
            "Soil Texture 🏜️",
            ['sandy', 'loamy', 'clayey', 'silty'],
            help="Type of soil texture"
        )
        
        clay_pct = st.number_input(
            "Clay Percentage (%) 🟤",
            min_value=5.0,
            max_value=60.0,
            value=25.0,
            step=1.0,
            help="Clay content in soil"
        )
        
        soil_depth_cm = st.number_input(
            "Soil Depth (cm) ⬇️",
            min_value=30,
            max_value=200,
            value=100,
            step=10,
            help="Depth of soil profile"
        )
    
    with col6:
        # Soil nutrient status
        soil_N_status_kg_ha = st.number_input(
            "Soil N Status (kg/ha) 🟢",
            min_value=50.0,
            max_value=500.0,
            value=200.0,
            step=10.0,
            help="Available nitrogen in soil"
        )
        
        soil_P_status_kg_ha = st.number_input(
            "Soil P Status (kg/ha) 🔴",
            min_value=10.0,
            max_value=200.0,
            value=50.0,
            step=5.0,
            help="Available phosphorus in soil"
        )
        
        soil_K_status_kg_ha = st.number_input(
            "Soil K Status (kg/ha) 🟡",
            min_value=50.0,
            max_value=500.0,
            value=200.0,
            step=10.0,
            help="Available potassium in soil"
        )
    
    st.markdown("---")
    st.markdown('<h3 class="sub-header">🧪 Fertilizer Application</h3>', unsafe_allow_html=True)
    
    col7, col8, col9 = st.columns(3)
    
    with col7:
        fert_N_kg_ha = st.number_input(
            "Fertilizer N (kg/ha) 🟢",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=10.0,
            help="Nitrogen fertilizer applied"
        )
    
    with col8:
        fert_P_kg_ha = st.number_input(
            "Fertilizer P (kg/ha) 🔴",
            min_value=0.0,
            max_value=150.0,
            value=50.0,
            step=5.0,
            help="Phosphorus fertilizer applied"
        )
    
    with col9:
        fert_K_kg_ha = st.number_input(
            "Fertilizer K (kg/ha) 🟡",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=10.0,
            help="Potassium fertilizer applied"
        )
    
    st.markdown("---")
    st.markdown('<h3 class="sub-header">🌱 Crop Management</h3>', unsafe_allow_html=True)
    
    col10, col11, col12 = st.columns(3)
    
    with col10:
        sowing_doy = st.number_input(
            "Sowing Day of Year 📅",
            min_value=1,
            max_value=365,
            value=150,
            step=1,
            help="Day of year when sowing occurred (1-365)"
        )
        
        plant_density_plants_m2 = st.number_input(
            "Plant Density (plants/m²) 🌿",
            min_value=5.0,
            max_value=100.0,
            value=25.0,
            step=1.0,
            help="Number of plants per square meter"
        )
    
    with col11:
        irrigation_events = st.number_input(
            "Irrigation Events 💦",
            min_value=0,
            max_value=20,
            value=5,
            step=1,
            help="Number of irrigation events"
        )
        
        herbicide_apps = st.number_input(
            "Herbicide Applications 🚫🌿",
            min_value=0,
            max_value=10,
            value=2,
            step=1,
            help="Number of herbicide applications"
        )
    
    with col12:
        insecticide_apps = st.number_input(
            "Insecticide Applications 🐛",
            min_value=0,
            max_value=10,
            value=1,
            step=1,
            help="Number of insecticide applications"
        )
        
        fungicide_apps = st.number_input(
            "Fungicide Applications 🍄",
            min_value=0,
            max_value=10,
            value=1,
            step=1,
            help="Number of fungicide applications"
        )
    
    st.markdown("---")
    st.markdown('<h3 class="sub-header">⚠️ Pest & Disease Pressure</h3>', unsafe_allow_html=True)
    
    col13, col14, col15 = st.columns(3)
    
    with col13:
        weed_pressure_index = st.slider(
            "Weed Pressure Index 🌿🚫",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.1,
            help="0 = No weeds, 10 = Severe weed infestation"
        )
    
    with col14:
        pest_pressure_index = st.slider(
            "Pest Pressure Index 🐛",
            min_value=0.0,
            max_value=10.0,
            value=2.0,
            step=0.1,
            help="0 = No pests, 10 = Severe pest infestation"
        )
    
    with col15:
        disease_pressure_index = st.slider(
            "Disease Pressure Index 🍄",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
            help="0 = No diseases, 10 = Severe disease infestation"
        )
    
    st.markdown("---")
    st.markdown('<h3 class="sub-header">📡 NDVI Values</h3>', unsafe_allow_html=True)
    
    col16, col17, col18, col19, col20 = st.columns(5)
    
    with col16:
        ndvi_early = st.number_input(
            "NDVI Early 📊",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.05,
            help="NDVI during early growth stage"
        )
    
    with col17:
        ndvi_flowering = st.number_input(
            "NDVI Flowering 🌸",
            min_value=0.1,
            max_value=0.9,
            value=0.6,
            step=0.05,
            help="NDVI during flowering stage"
        )
    
    with col18:
        ndvi_peak = st.number_input(
            "NDVI Peak 📈",
            min_value=0.1,
            max_value=0.9,
            value=0.8,
            step=0.05,
            help="Maximum NDVI during peak growth"
        )
    
    with col19:
        ndvi_late = st.number_input(
            "NDVI Late 📉",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="NDVI during late growth stage"
        )
    
    with col20:
        ndvi_veg_slope = st.number_input(
            "NDVI Veg Slope ↗️",
            min_value=0.001,
            max_value=0.1,
            value=0.02,
            step=0.001,
            format="%.3f",
            help="Slope of NDVI during vegetative growth"
        )
    
    # Seed moisture
    st.markdown("---")
    col21, col22 = st.columns([1, 3])
    with col21:
        seed_moisture_pct = st.number_input(
            "Seed Moisture (%) 💧",
            min_value=5.0,
            max_value=25.0,
            value=12.0,
            step=0.5,
            help="Moisture content in seeds at harvest"
        )
    
    # Submit button
    st.markdown("---")
    submit_col1, submit_col2, submit_col3 = st.columns([1, 2, 1])
    with submit_col2:
        submit_button = st.form_submit_button("🌾 Predict Yield", type="primary", use_container_width=True)

# Process form submission
if submit_button:
    # Create input dataframe
    input_data = {
        'crop': crop,
        'variety_group': variety_group,
        'maturity_days': maturity_days,
        'base_yield_potential_t_ha': base_yield_potential_t_ha,
        'mean_temp_gs_C': mean_temp_gs_C,
        'temp_flowering_C': temp_flowering_C,
        'seasonal_rain_mm': seasonal_rain_mm,
        'rain_flowering_mm': rain_flowering_mm,
        'humidity_mean_pct': humidity_mean_pct,
        'solar_MJ_m2_day': solar_MJ_m2_day,
        'soil_pH': soil_pH,
        'soil_oc_pct': soil_oc_pct,
        'soil_texture': soil_texture,
        'clay_pct': clay_pct,
        'soil_depth_cm': soil_depth_cm,
        'soil_N_status_kg_ha': soil_N_status_kg_ha,
        'soil_P_status_kg_ha': soil_P_status_kg_ha,
        'soil_K_status_kg_ha': soil_K_status_kg_ha,
        'fert_N_kg_ha': fert_N_kg_ha,
        'fert_P_kg_ha': fert_P_kg_ha,
        'fert_K_kg_ha': fert_K_kg_ha,
        'sowing_doy': sowing_doy,
        'plant_density_plants_m2': plant_density_plants_m2,
        'irrigation_events': irrigation_events,
        'herbicide_apps': herbicide_apps,
        'insecticide_apps': insecticide_apps,
        'fungicide_apps': fungicide_apps,
        'weed_pressure_index': weed_pressure_index,
        'pest_pressure_index': pest_pressure_index,
        'disease_pressure_index': disease_pressure_index,
        'ndvi_early': ndvi_early,
        'ndvi_flowering': ndvi_flowering,
        'ndvi_peak': ndvi_peak,
        'ndvi_late': ndvi_late,
        'ndvi_veg_slope': ndvi_veg_slope,
        'seed_moisture_pct': seed_moisture_pct
    }
    
    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Show input summary
    st.markdown("---")
    st.markdown("### 📋 Input Summary")
    
    col_sum1, col_sum2, col_sum3 = st.columns(3)
    
    with col_sum1:
        st.write(f"**Crop:** {crop.title()}")
        st.write(f"**Variety:** {variety_group.title()}")
        st.write(f"**Maturity Days:** {maturity_days}")
    
    with col_sum2:
        st.write(f"**Base Yield Potential:** {base_yield_potential_t_ha} t/ha")
        st.write(f"**Temperature (Mean):** {mean_temp_gs_C}°C")
        st.write(f"**Rainfall (Seasonal):** {seasonal_rain_mm} mm")
    
    with col_sum3:
        st.write(f"**Soil pH:** {soil_pH}")
        st.write(f"**Soil OC:** {soil_oc_pct}%")
        st.write(f"**Soil Texture:** {soil_texture.title()}")
    
    try:
        # Make prediction
        with st.spinner("🔮 Making prediction..."):
            prediction = model.predict(input_df)
            predicted_yield = float(prediction[0])
        
        # Display results
        st.markdown("---")
        st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
        st.markdown(f"### 📊 Prediction Results")
        
        col_result1, col_result2, col_result3 = st.columns(3)
        
        with col_result1:
            st.metric(
                label=f"Predicted Yield for {crop.title()}",
                value=f"{predicted_yield:.2f} t/ha",
                delta=f"{predicted_yield - base_yield_potential_t_ha:.2f} t/ha"
            )
        
        with col_result2:
            # Calculate percentage of base yield
            yield_percentage = (predicted_yield / base_yield_potential_t_ha) * 100
            if yield_percentage >= 100:
                delta_color = "normal"
                delta_text = f"+{yield_percentage - 100:.1f}%"
            else:
                delta_color = "inverse"
                delta_text = f"-{100 - yield_percentage:.1f}%"
            
            st.metric(
                label="Achieved vs Base Yield",
                value=f"{yield_percentage:.1f}%",
                delta=delta_text,
                delta_color=delta_color
            )
        
        with col_result3:
            # Create a simple gauge visualization
            fig, ax = plt.subplots(figsize=(8, 3))
            
            # Create bars
            bars = ax.barh(['Base Yield', 'Predicted Yield'], 
                          [base_yield_potential_t_ha, predicted_yield], 
                          color=['#4682B4', '#2E8B57'])
            
            # Set labels
            ax.set_xlabel('Yield (t/ha)')
            ax.set_xlim(0, max(predicted_yield, base_yield_potential_t_ha) * 1.3)
            
            # Add value labels on bars
            for bar in bars:
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2, 
                       f'{width:.2f}', 
                       ha='left', va='center', fontweight='bold')
            
            st.pyplot(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Display insights
        st.markdown("### 💡 Insights & Recommendations")
        
        insights = []
        
        # Yield comparison insights
        if predicted_yield < base_yield_potential_t_ha * 0.7:
            insights.append("⚠️ **Significantly below potential**: Consider reviewing all management practices and environmental factors")
        elif predicted_yield < base_yield_potential_t_ha * 0.9:
            insights.append("📉 **Below potential**: There's room for improvement in crop management")
        elif predicted_yield > base_yield_potential_t_ha * 1.1:
            insights.append("✅ **Excellent yield**: Exceeding base potential! Current practices are effective")
        else:
            insights.append("📈 **Good yield**: Meeting expected potential with current practices")
        
        # Soil insights
        if soil_oc_pct < 1.0:
            insights.append("🌱 **Low organic carbon**: Consider adding organic amendments like compost or manure")
        elif soil_oc_pct > 3.0:
            insights.append("🌿 **High organic carbon**: Excellent soil health maintained")
        
        # pH insights
        if soil_pH < 5.5:
            insights.append("🧪 **Acidic soil**: Consider liming to adjust pH for better nutrient availability")
        elif soil_pH > 7.5:
            insights.append("🧪 **Alkaline soil**: Consider sulfur or acidifying fertilizers")
        
        # Pressure indices insights
        if weed_pressure_index > 7:
            insights.append("🌿 **Very high weed pressure**: Increase herbicide applications or consider mechanical weeding")
        elif weed_pressure_index > 5:
            insights.append("🌿 **High weed pressure**: Monitor closely and consider additional control measures")
        
        if pest_pressure_index > 7:
            insights.append("🐛 **Very high pest pressure**: Implement integrated pest management strategies")
        elif pest_pressure_index > 5:
            insights.append("🐛 **High pest pressure**: Consider increasing insecticide applications")
        
        if disease_pressure_index > 7:
            insights.append("🍄 **Very high disease pressure**: Increase fungicide applications and consider resistant varieties")
        elif disease_pressure_index > 5:
            insights.append("🍄 **High disease pressure**: Monitor closely and apply preventive fungicides")
        
        # Water management insights
        if irrigation_events < 3 and seasonal_rain_mm < 500:
            insights.append("💧 **Low water availability**: Consider increasing irrigation for optimal yield")
        
        # Fertilizer insights
        total_fert = fert_N_kg_ha + fert_P_kg_ha + fert_K_kg_ha
        if total_fert < 100:
            insights.append("🧪 **Low fertilizer application**: Consider balanced fertilizer application for better yield")
        
        # Display insights
        for insight in insights:
            st.markdown(f"- {insight}")
            
    except Exception as e:
        st.error(f"❌ Error making prediction: {str(e)}")
        st.info("💡 Please ensure all input features match the model's training data format.")
        
        # Debug information
        with st.expander("🔧 Debug Information"):
            st.write("**Input Data Shape:**", input_df.shape)
            st.write("**Input Data Types:**")
            st.write(input_df.dtypes)
            st.write("**Input Data:**")
            st.write(input_df)

# Footer
st.markdown("---")
st.markdown("### 📋 Model & Application Information")
col_info1, col_info2 = st.columns(2)

with col_info1:
    st.markdown("""
    **Features Used:**
    - Crop characteristics (crop type, variety, maturity)
    - Environmental conditions (temperature, rainfall, humidity)
    - Soil properties (pH, texture, nutrients)
    - Management practices (fertilizer, irrigation, plant density)
    - Pest & disease pressure indices
    - NDVI vegetation indices
    - Seed moisture content
    """)

with col_info2:
    st.markdown("""
    **Output:**
    - Predicted yield in tonnes per hectare (t/ha)
    
    **Supported Crops:**
    - Sunflower, Mustard, Soybean
    - Safflower, Niger Seed
    - Groundnut, Castor, Sesame
    
    **Total Features:** 35 parameters
    """)

# Final footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; padding: 20px;'>"
    "🌾 Agricultural Yield Prediction Model | Made with Streamlit"
    "</div>",
    unsafe_allow_html=True
)