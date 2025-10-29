import os
import io
import joblib
import random
from typing import List, Optional
import pandas as pd
import numpy as np
import streamlit as st
from fpdf import FPDF
from datetime import datetime

# -----------------------------
# Feature Validation Data for Stroke (WHO-based)
# -----------------------------
VALIDATION_FEATURES_STROKE = {
    "age": {
        "description": "Age is the strongest non-modifiable risk factor for stroke. Risk doubles each decade after 55.",
        "role": "Demographic",
        "link": "https://www.stroke.org/en/about-stroke/stroke-risk-factors"
    },
    "hypertension": {
        "description": "Hypertension (high blood pressure) is the leading preventable cause of stroke. It damages arteries, making them prone to blockage or rupture.",
        "role": "Medical History",
        "link": "https://www.cdc.gov/stroke/risk_factors.htm"
    },
    "heart_disease": {
        "description": "Conditions like atrial fibrillation (AFib) can cause blood clots to form in the heart, which can travel to the brain and cause a stroke.",
        "role": "Medical History",
        "link": "https://www.stroke.org/en/about-stroke/stroke-risk-factors/atrial-fibrillation-and-stroke"
    },
    "avg_glucose_level": {
        "description": "High blood glucose levels (Diabetes) damage blood vessels over time, increasing the risk of clot formation and stroke.",
        "role": "Biometric",
        "link": "https://www.stroke.org/en/about-stroke/stroke-risk-factors/diabetes-and-stroke" # Corrected Link
    },
    "bmi": {
        "description": "Obesity (high BMI >= 30) is linked to hypertension, diabetes, and high cholesterol, all major risk factors. Overweight (BMI 25-29.9) also increases risk.",
        "role": "Biometric",
        "link": "https://www.cdc.gov/stroke/risk_factors.htm"
    },
    "smoking_status": {
        "description": "Smoking doubles the risk of ischemic stroke by thickening the blood and promoting plaque buildup in arteries. Former smoking history also carries risk.",
        "role": "Lifestyle",
        "link": "https://www.stroke.org/en/about-stroke/stroke-risk-factors/smoking-and-stroke"
    },
    "gender": {"description": "Stroke risk varies by gender and age. Men have a higher risk at younger ages, but women have more strokes overall and are more likely to die from them.", "role": "Demographic"},
    "ever_married": {"description": "Marital status can be a proxy for social support networks, which may influence health behaviors and outcomes.", "role": "Social Factor"},
    "work_type": {"description": "Work type can correlate with stress levels (e.g., Self-employed) or socioeconomic status, which are linked to stroke risk.", "role": "Socioeconomic"},
    "Residence_type": {"description": "Residence type (Urban/Rural) can affect access to healthcare, diet, and environmental exposures, influencing overall risk.", "role": "Environmental"}
}
# Add specific keys used in explain_risk_factors if needed (using original text input keys)
VALIDATION_FEATURES_STROKE['hypertension_input'] = VALIDATION_FEATURES_STROKE['hypertension']
VALIDATION_FEATURES_STROKE['heart_disease_input'] = VALIDATION_FEATURES_STROKE['heart_disease']
VALIDATION_FEATURES_STROKE['smoking_status_input'] = VALIDATION_FEATURES_STROKE['smoking_status']


# -----------------------------
# Utilities
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    # Try loading the model, handle potential file not found or other errors
    try:
        model = joblib.load(model_path)
        # Attempt to access feature_names_in_ to verify it's likely the correct model type
        if not hasattr(model, 'feature_names_in_'):
             raise AttributeError("Model object does not have 'feature_names_in_'.")
        return model
    except FileNotFoundError:
        st.error(f"**Fatal Error:** Model file not found at '{model_path}'. Ensure it's in the correct directory.")
        st.stop()
    except AttributeError as e:
         st.error(f"**Fatal Error:** The loaded object from '{model_path}' doesn't seem to be a trained scikit-learn model with feature names. {e}")
         st.stop()
    except Exception as e:
        st.error(f"**Fatal Error:** Could not load model from '{model_path}'. Details: {e}")
        st.stop()


def risk_label_from_proba(p_high: float) -> str:
    # Thresholds based on OvaPredict example, adjust if needed for Stroke
    if p_high < 0.40: return "Low Risk"
    elif p_high < 0.70: return "Moderate Risk"
    else: return "High Risk"

# --- Data Preprocessing Function (Crucial for Stroke Model) ---
def preprocess_for_prediction(df_raw, model):
    """
    Prepares the raw input DataFrame (from user selections) for the model.
    Handles numeric conversion, one-hot encoding, and age binning based on training.
    """
    model_feature_order = model.feature_names_in_
    processed_df = pd.DataFrame(0, index=df_raw.index, columns=model_feature_order)

    # Ensure required numeric columns are present and numeric
    for col in ['age', 'avg_glucose_level', 'bmi']:
        if col not in df_raw.columns:
            st.error(f"Input data is missing required column: {col}")
            return None # Stop processing
        df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')
        if df_raw[col].isnull().any():
            st.warning(f"Non-numeric value detected in '{col}'. Replacing with default for prediction.")
            # Use appropriate defaults or medians if available
            default_vals = {'age': 50, 'avg_glucose_level': 100, 'bmi': 25}
            df_raw[col].fillna(default_vals.get(col, 0), inplace=True)

    # Populate direct features first, ensuring they exist in the processed_df columns
    for col in ['age', 'avg_glucose_level', 'bmi']:
        if col in processed_df.columns:
            processed_df[col] = df_raw[col]

    # One-hot encode and bin features exactly as in the training notebook
    # Age categories
    if 'age_category_child' in processed_df.columns: processed_df['age_category_child'] = (df_raw['age'] < 16).astype(int)
    if 'age_category_senior' in processed_df.columns: processed_df['age_category_senior'] = (df_raw['age'] > 60).astype(int)

    # Binary Text Features ('Yes'/'No')
    if 'gender_Male' in processed_df.columns: processed_df['gender_Male'] = (df_raw['gender'] == 'Male').astype(int)
    if 'gender_Other' in processed_df.columns: processed_df['gender_Other'] = (df_raw['gender'] == 'Other').astype(int) # Include if model expects it
    if 'ever_married_Yes' in processed_df.columns: processed_df['ever_married_Yes'] = (df_raw['ever_married'] == 'Yes').astype(int)
    if 'Residence_type_Urban' in processed_df.columns: processed_df['Residence_type_Urban'] = (df_raw['Residence_type'] == 'Urban').astype(int)

    # Check for hypertension/heart disease IF model expects them directly (unlikely based on feature list)
    # These were likely removed during feature selection, but we keep the check just in case
    if 'hypertension' in processed_df.columns: processed_df['hypertension'] = (df_raw['hypertension'] == 'Yes').astype(int)
    if 'heart_disease' in processed_df.columns: processed_df['heart_disease'] = (df_raw['heart_disease'] == 'Yes').astype(int)

    # Work Type One-Hot Encoding
    for work_type in ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]:
        col_name = f"work_type_{work_type}"
        if col_name in processed_df.columns: processed_df[col_name] = (df_raw['work_type'] == work_type).astype(int)

    # Smoking Status One-Hot Encoding
    for smoke_status in ["formerly smoked", "never smoked", "smokes", "Unknown"]:
        col_name = f"smoking_status_{smoke_status}"
        if col_name in processed_df.columns: processed_df[col_name] = (df_raw['smoking_status'] == smoke_status).astype(int)

    # Final check: Ensure all expected columns are present before returning
    missing_final_cols = set(model_feature_order) - set(processed_df.columns)
    if missing_final_cols:
         st.error(f"Internal Error after processing: Missing columns expected by model: {missing_final_cols}")
         return None

    # Ensure final df has columns in the exact order model expects
    return processed_df[model_feature_order]


# -----------------------------
# Rule-based Explanation + Clinical Facts for Stroke (using TEXT inputs)
# -----------------------------
def explain_risk_factors_stroke(patient_data_text):
    """Generates an explanation table based on user's text inputs."""
    risk_indicators_keys = []
    # Use patient_data_text which contains "Yes"/"No" etc.
    if patient_data_text.get('age', 0) > 55: risk_indicators_keys.append("age")
    if patient_data_text.get('hypertension') == 'Yes': risk_indicators_keys.append("hypertension_input")
    if patient_data_text.get('heart_disease') == 'Yes': risk_indicators_keys.append("heart_disease_input")
    if patient_data_text.get('avg_glucose_level', 0) > 125: risk_indicators_keys.append("avg_glucose_level")
    if patient_data_text.get('bmi', 0) >= 30: risk_indicators_keys.append("bmi")
    if patient_data_text.get('smoking_status') in ["formerly smoked", "smokes"]: risk_indicators_keys.append("smoking_status_input")

    # Include other factors for the table, marking them differently
    if patient_data_text.get('gender') == 'Male': risk_indicators_keys.append("gender")
    if patient_data_text.get('ever_married') == 'No': risk_indicators_keys.append("ever_married")
    if patient_data_text.get('work_type') in ['Self-employed', 'Never_worked']: risk_indicators_keys.append("work_type")
    if patient_data_text.get('Residence_type') == 'Rural': risk_indicators_keys.append("Residence_type")

    if not risk_indicators_keys: return None, None

    major_risks_keys = {"age", "hypertension_input", "heart_disease_input", "avg_glucose_level", "bmi", "smoking_status_input"}

    table_data = []
    for feat_key in risk_indicators_keys:
        lookup_key = feat_key.replace('_input', '')
        info = VALIDATION_FEATURES_STROKE.get(lookup_key, {})
        feat_display = lookup_key.replace('_', ' ').title()
        val = patient_data_text.get(lookup_key, 'N/A') # Get value using original key
        val_display = f"{val:.2f}" if isinstance(val, float) else str(val)

        # Assign Risk Level
        risk_level = "High" if feat_key in major_risks_keys else "Noted Factor"

        # Refine descriptions based on context if needed
        desc = info.get("description", "")
        role = info.get("role", "")
        if lookup_key == 'bmi':
            if val >= 30: desc = "BMI >=30 indicates Obesity, a major risk factor."
            elif val >=25 : desc = "BMI 25-29.9 indicates Overweight, increasing risk."
            # Keep original role from dict
        elif lookup_key == 'avg_glucose_level':
             if val > 125: desc = "Glucose >125 mg/dL suggests Diabetes, increasing risk."
             elif val >= 100: desc = "Glucose 100-125 mg/dL suggests Prediabetes, associated with increased risk."
             # Keep original role
        # Add specific interpretation for other factors if desired
        elif lookup_key == 'gender' and val == 'Male': desc = "Men may have higher stroke risk at younger ages."
        elif lookup_key == 'ever_married' and val == 'No': desc = "Being unmarried may correlate with different social support levels."
        elif lookup_key == 'work_type' and val == 'Self-employed': desc = "Self-employment can be associated with higher stress levels."
        elif lookup_key == 'work_type' and val == 'Never_worked': desc = "Lack of employment can correlate with socioeconomic factors affecting health."
        elif lookup_key == 'Residence_type' and val == 'Rural': desc = "Rural residence may affect healthcare access times."


        table_data.append({
            "Feature": feat_display, "Value": val_display,
            "Risk": risk_level, # Use the assigned risk level
            "Role": role, "Interpretation": desc
        })

    df_table = pd.DataFrame(table_data)
    df_table.drop_duplicates(subset=['Feature'], keep='first', inplace=True)
    table_html = df_table.to_html(index=False, escape=False)
    # Applying the standard table style from OvaPredict
    styled_html = f"""
    <div style='overflow-x:auto;'>
        <style>
            table {{ border-collapse: collapse; width: 100%; margin-top: 10px;}}
            th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left !important; vertical-align: top; white-space: normal; color: #000000 !important; }}
            th {{ background-color: #f2f2f2; font-weight: bold; color: #000000 !important;}}
        </style>
        {table_html}
    </div>
    """
    return df_table, styled_html

# --- Map short names to full display names for PDF ---
def get_feature_display_name_stroke(short_name):
    mapping = {
        'age': 'Age (years)',
        'hypertension': 'Hypertension History',
        'heart_disease': 'Heart Disease History',
        'avg_glucose_level': 'Avg. Glucose Level (mg/dL)',
        'bmi': 'Body Mass Index (kg/m²)',
        'smoking_status': 'Smoking Status',
        'gender': 'Gender',
        'ever_married': 'Ever Married',
        'work_type': 'Work Type',
        'Residence_type': 'Residence Type'
    }
    return mapping.get(short_name, short_name.replace('_', ' ').title())

# -----------------------------
# PDF Generation Function (Adapted for Stroke)
# -----------------------------
def generate_pdf_report(user_vals_dict_pdf, risk_label, percent, df_table=None):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Arial", "B", 16)
    pdf.set_text_color(0, 0, 0) # Black title
    pdf.cell(0, 10, "CerebroSafe AI - Stroke Risk Report", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "1. Patient Input Values", ln=True)
    pdf.ln(2)
    pdf.set_font("Arial", "", 9)
    col_widths = [80, 100]
    # Use the simple feature names for display order
    pdf_display_order = ['gender', 'age', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status']
    for feature_key in pdf_display_order:
         if feature_key in user_vals_dict_pdf:
            value = user_vals_dict_pdf[feature_key]
            display_name = get_feature_display_name_stroke(feature_key)
            if isinstance(value, float): display_value = f"{value:.2f}"
            else: display_value = str(value) # Assumes user_vals_dict_pdf has text Yes/No

            pdf.cell(col_widths[0], 6, display_name, border=1)
            pdf.cell(col_widths[1], 6, display_value, border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "2. Prediction Result", ln=True)
    pdf.ln(2)
    pdf.set_font("Arial", "B", 14)
    # Set text color based on risk
    if risk_label == "High Risk": pdf.set_text_color(220, 53, 69)
    elif risk_label == "Moderate Risk": pdf.set_text_color(255, 193, 7)
    else: pdf.set_text_color(76, 175, 80)
    pdf.cell(0, 8, f"Risk Assessment: {risk_label} ({percent:.2f}%)", ln=True)
    pdf.set_text_color(0, 0, 0) # Reset to black
    pdf.ln(5)

    if df_table is not None and not df_table.empty:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "3. Risk Indicators & Clinical Interpretation", ln=True)
        pdf.ln(2)
        pdf.set_font("Arial", "B", 8)
        # Adjusted widths for stroke features, allowing more space for role/interpretation
        col_widths_risk = [30, 20, 20, 30, 80] # Feature, Value, Risk, Role, Interpretation
        headers = ["Feature", "Value", "Risk", "Role", "Interpretation"]
        for i, header in enumerate(headers):
            pdf.cell(col_widths_risk[i], 6, header, border=1)
        pdf.ln()

        pdf.set_font("Arial", "", 7)
        for _, row in df_table.iterrows():
            start_y = pdf.get_y()
            # Ensure text being sent to PDF doesn't contain forbidden chars
            feature_text = str(row["Feature"]).replace("≥", ">=")
            value_text = str(row["Value"]).replace("≥", ">=")
            risk_text = str(row["Risk"]).replace("≥", ">=") # Includes "Noted Factor"
            role_text = str(row["Role"]).replace("≥", ">=")
            interpretation_text = str(row["Interpretation"]).replace("≥", ">=")

            # Use multi_cell for all columns to handle wrapping consistently
            pdf.multi_cell(col_widths_risk[0], 5, feature_text, border=1, align='L')
            y1 = pdf.get_y()
            pdf.set_xy(pdf.l_margin + col_widths_risk[0], start_y)

            pdf.multi_cell(col_widths_risk[1], 5, value_text, border=1, align='L')
            y2 = pdf.get_y()
            pdf.set_xy(pdf.l_margin + sum(col_widths_risk[:2]), start_y)

            pdf.multi_cell(col_widths_risk[2], 5, risk_text, border=1, align='L')
            y3 = pdf.get_y()
            pdf.set_xy(pdf.l_margin + sum(col_widths_risk[:3]), start_y)

            pdf.multi_cell(col_widths_risk[3], 5, role_text, border=1, align='L')
            y4 = pdf.get_y()
            pdf.set_xy(pdf.l_margin + sum(col_widths_risk[:4]), start_y)

            pdf.multi_cell(col_widths_risk[4], 5, interpretation_text, border=1, align='L')
            y5 = pdf.get_y()
            pdf.set_y(max(y1, y2, y3, y4, y5)) # Ensure row height accommodates tallest cell

    pdf.ln(10)
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 8, "Generated by CerebroSafe AI - For clinical decision support only", ln=True, align="R")

    return bytes(pdf.output())

# -----------------------------
# UI Setup
# -----------------------------
st.set_page_config(page_title="CerebroSafe AI", layout="wide")

# --- Custom CSS Injection ---
st.markdown(
    """
    <style>
    /* Main App Styling - White Background */
    .main, .stApp {
        background-color: #ffffff !important;
        font-family: 'Arial', sans-serif;
    }
    .block-container { padding: 2rem 3rem; }
    /* Text visibility - Black Text */
    body, p, label, div, span,
    .stTextInput label, .stNumberInput label, .stSelectbox label,
    h1, h2, h3, h4, h5, h6,
    .stMarkdown, .stAlert, .stMetricLabel, .stMetricValue,
    th, td
     { color: #000000 !important; }
    .stSelectbox [data-baseweb="list-item"] div, .stSelectbox [role="option"] { color: #000000 !important; }
    .stSelectbox div[data-baseweb="select"] > div { color: #000000 !important; }
    /* Titles */
    h1 { color: #1c4e80 !important; text-align: center; }
    h3 { color: #1c4e80 !important; text-align: left; margin-top: 20px; }
    h4 { color: #555555 !important; text-align: center; }
    /* Risk Table Headers */
    th { background-color: #f2f2f2 !important; font-weight: bold; }
    /* Result Card */
    .risk-card-low { background-color: #4CAF50; color: white !important; }
    .risk-card-moderate { background-color: #FFEB3B; color: black !important; }
    .risk-card-high { background-color: #F44336; color: white !important; }
    /* Links */
    .stMarkdown a { color: #0056b3 !important; }
    /* Reference Card Headers */
    div[style*="background:#E8F4FF"] h4, div[style*="background:#FFF1F2"] h4,
    div[style*="background:#E8FFF3"] h4, div[style*="background:#FFF4E6"] h4
    { color: #102a43 !important; }
    /* Reference Card Text */
    div[style*="background:"] p { color: #243b53 !important; }
    /* Button Styling */
    .stButton>button {
        width: 100%; border-radius: 10px; border: none; background-color: #1c4e80;
        color: white; transition: all 0.2s ease-in-out; padding: 12px 0;
        font-size: 16px; font-weight: bold; margin-top: 10px;
    }
    .stButton>button:hover { background-color: #2769b3; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🧠 CerebroSafe AI: Stroke Risk Prediction")
st.markdown("<h4 style='text-align: center;'>AI-Powered Assistant for Stroke Risk Assessment</h4>", unsafe_allow_html=True)


# --- Model Loading (Check if successful) ---
model = None
try:
    # Ensure this is the correct path to your stroke model
    model = load_model("best_global_stacking_model.pkl")
except Exception as e:
    # Error displayed by load_model, st.stop() halts execution
    pass # Keep linters happy

# Stop execution if model loading failed
if model is None:
    st.error("**Fatal Error:** Could not load the required model file. Please ensure 'best_global_stacking_model.pkl' is in the application directory.")
    st.stop()


# -----------------------------
# Tabs
# -----------------------------
# Using only two tabs as requested
tabs = st.tabs(["Single Prediction", "Clinical Reference"])

with tabs[0]:
    st.subheader("Single Patient Prediction")
    st.markdown("Enter the patient's feature values below.")
    # Stores user selections as text (Yes/No etc.) for display/PDF/risk explanation
    user_vals_input = {}

    with st.form("single_prediction_form"):
        # Use 3 columns layout from OvaPredict example
        col1, col2, col3 = st.columns(3)
        with col1:
            # Defaults set to reflect a higher-risk profile as requested
            user_vals_input['gender'] = st.selectbox("Gender", ["Male", "Female", "Other"], key='s_gender', index=0) # Default Male
            user_vals_input['age'] = st.number_input("Age (years)", 1, 120, 68, key='s_age') # Default High risk age
            user_vals_input['hypertension'] = st.selectbox("Hypertension?", ["No", "Yes"], key='s_hyper', index=1) # Default Yes
        with col2:
            user_vals_input['heart_disease'] = st.selectbox("Heart Disease?", ["No", "Yes"], key='s_heart', index=1) # Default Yes
            user_vals_input['ever_married'] = st.selectbox("Ever Married?", ["No", "Yes"], key='s_married', index=1) # Default Yes
            user_vals_input['work_type'] = st.selectbox("Work Type",
                                                  ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                                                  key='s_work', index=1) # Default Self-employed
        with col3:
            user_vals_input['Residence_type'] = st.selectbox("Residence Type", ["Urban", "Rural"], key='s_res', index=0) # Default Urban
            user_vals_input['avg_glucose_level'] = st.number_input("Avg. Glucose (mg/dL)", 50.0, 300.0, 130.0, format="%.2f", key='s_glucose') # Default High Glucose
            user_vals_input['bmi'] = st.number_input("BMI (kg/m²)", 10.0, 70.0, 32.0, format="%.2f", key='s_bmi') # Default Obese
            user_vals_input['smoking_status'] = st.selectbox("Smoking Status",
                                                       ["never smoked", "formerly smoked", "smokes", "Unknown"],
                                                       key='s_smoke', index=2) # Default Smokes

        predict_button = st.form_submit_button("Predict", type="primary")

    if predict_button:
        try:
             # Prepare DataFrame with raw inputs for preprocessing
             raw_df = pd.DataFrame([user_vals_input])
             processed_df = preprocess_for_prediction(raw_df, model)

             if processed_df is None: # Handle preprocessing error
                 st.stop()

             # Model handles scaling internally (assuming StackingClassifier pipeline)
             proba = model.predict_proba(processed_df)[0]
             p_high = float(proba[1]) # Assuming class 1 is stroke
             risk_label = risk_label_from_proba(p_high)
             percent = p_high * 100

             # Define risk card class based on label
             risk_card_class = "risk-card-low"
             if risk_label == "Moderate Risk": risk_card_class = "risk-card-moderate"
             elif risk_label == "High Risk": risk_card_class = "risk-card-high"

             st.markdown(f'<div class="{risk_card_class}" style="padding:20px; border-radius:10px; font-size:28px; font-weight:bold; text-align:center; margin-bottom:20px;">{risk_label} ({percent:.2f}%)</div>', unsafe_allow_html=True)


             # Display Risk Indicators table (using the logic from app-1.py structure)
             st.markdown("### Risk Indicators")
             # Pass the original user inputs (with text like "Yes") to explanation function
             df_table, table_html = explain_risk_factors_stroke(user_vals_input)
             if table_html:
                 st.markdown(table_html, unsafe_allow_html=True)
             else:
                 # Message for Low Risk or cases where rules don't trigger despite model risk
                 st.markdown("✅ No major clinical risk factors identified based on simple rule thresholds.")


             st.markdown("### Download Complete Report")
             # Pass the user_vals_input (with text Yes/No etc.) for PDF display
             pdf = generate_pdf_report(user_vals_input, risk_label, percent, df_table)
             st.download_button(label="Download Full Report (PDF)", data=pdf, file_name="CerebroSafeAI_Report.pdf", mime="application/pdf", type="primary")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(e) # Show full traceback

with tabs[1]: # Clinical Reference Tab
    st.header("Clinical Reference for Stroke Risk Factors")

    categories = {
        "Demographic & Social Factors": {"features": ["age", "gender", "ever_married", "Residence_type"], "color": "#E8F4FF"},
        "Medical History": {"features": ["hypertension", "heart_disease"], "color": "#FFF1F2"},
        "Lifestyle & Biometrics": {"features": ["smoking_status", "avg_glucose_level", "bmi", "work_type"], "color": "#E8FFF3"}
    }
    # Expanded Texts specific to Stroke (using ASCII >)
    expanded_texts_stroke = {
        "age": (
            "Age is the most significant non-modifiable risk factor for stroke. While strokes can occur at any age, the likelihood increases substantially as people get older.",
            "Specifically, the risk of stroke approximately doubles for each decade of life after age 55. This is due to cumulative damage to blood vessels, increased prevalence of other risk factors like hypertension, and changes in heart function.",
            "Clinicians always consider age when assessing stroke risk and interpreting diagnostic tests."
        ),
        "hypertension": (
            "High blood pressure (hypertension) is the single most important modifiable risk factor for both ischemic and hemorrhagic strokes.",
            "Consistently elevated pressure damages the lining of arteries, making them susceptible to atherosclerosis (narrowing) and rupture. It forces the heart to work harder, which can lead to other complications.",
            "Controlling blood pressure through lifestyle changes (diet, exercise, stress management) and medication, if necessary, is crucial for stroke prevention. Aiming for a target below 130/80 mmHg is often recommended."
        ),
        "heart_disease": (
             "Various heart conditions significantly increase stroke risk. Atrial fibrillation (AFib), an irregular heartbeat, is a major cause.",
             "In AFib, blood can pool in the heart's upper chambers, forming clots. If a clot breaks loose, it can travel to the brain and block blood flow, causing an ischemic stroke.",
             "Other conditions like heart failure, valve disease, and previous heart attacks also elevate risk. Managing heart conditions is essential for stroke prevention."
        ),
        "avg_glucose_level": (
             "High average blood glucose levels, characteristic of diabetes mellitus, significantly increase stroke risk.",
             "Diabetes damages blood vessels throughout the body, including those in the brain, making them more prone to atherosclerosis and blockage. It also often coexists with other risk factors like hypertension and high cholesterol.",
             "Strict blood sugar control, along with managing blood pressure and cholesterol, is vital for reducing stroke risk in individuals with diabetes. Even prediabetes (glucose 100-125 mg/dL) is associated with increased risk."
        ),
        "bmi": (
            "Body Mass Index (BMI) is an estimate of body fat based on height and weight.",
            "Obesity (BMI >= 30 kg/m²) is a major risk factor for stroke, primarily because it contributes to other stroke risk factors, including hypertension, high cholesterol, and diabetes.",
            "Being overweight (BMI 25-29.9 kg/m²) also increases risk. Maintaining a healthy weight through diet and exercise helps control these related conditions and lowers stroke likelihood."
        ),
        "smoking_status": (
             "Smoking tobacco is a major preventable risk factor for stroke.",
             "Chemicals in cigarette smoke damage blood vessel linings, accelerate atherosclerosis, increase blood pressure, reduce oxygen in the blood, and make blood thicker and more prone to clotting.",
             "Quitting smoking significantly reduces stroke risk over time. Even former smokers have a lower risk than current smokers, although it may take years for the risk to approach that of a never-smoker."
        ),
        "gender": (
             "Overall lifetime risk of stroke is higher for women than men, largely because women live longer. However, at younger and middle ages, men have a higher incidence rate.",
             "Women have unique risk factors, including pregnancy-related complications (like preeclampsia), use of certain types of birth control (especially combined with smoking), and hormonal changes after menopause.",
             "Women are also more likely than men to die from a stroke."
        ),
        "ever_married": (
             "Studies have shown varying associations between marital status and stroke risk, often linked to differences in social support, stress levels, and health behaviors.",
             "Being married is sometimes associated with better health outcomes, potentially due to shared healthy habits or spousal support in managing health conditions.",
             "However, the quality of the relationship and other socioeconomic factors play a significant role, and marital status alone is not a direct biological risk factor."
        ),
        "work_type": (
             "Occupation can indirectly influence stroke risk through factors like job stress, physical activity levels, exposure to hazards, and socioeconomic status.",
             "High-stress jobs ('high demand, low control') have been linked to increased cardiovascular risk. Sedentary jobs may contribute to obesity and related risk factors.",
             "Socioeconomic status associated with certain job types can also affect access to healthcare and healthy lifestyle choices."
        ),
        "Residence_type": (
             "Living in urban versus rural areas can impact stroke risk through various mechanisms.",
             "Differences may exist in access to timely emergency stroke care (e.g., 'stroke centers'), availability of healthy food options, levels of environmental pollution, and prevalence of certain lifestyle behaviors.",
             "Socioeconomic disparities between urban and rural populations can also play a role in access to preventative care."
         )
    }

    for cat_name, cat_info in categories.items():
        st.subheader(cat_name)
        for feat_key in cat_info["features"]:
            info = VALIDATION_FEATURES_STROKE.get(feat_key, {})
            link_html = f'<a href="{info.get("link", "")}" target="_blank" style="text-decoration:none; color:#0056b3; font-weight:600;">Learn More</a>' if info.get("link") else ""

            texts = expanded_texts_stroke.get(feat_key, info.get("description", "No detailed summary available."))
            if isinstance(texts, tuple): paragraphs = [p for p in texts if p and p.strip()]
            else: paragraphs = [texts] if texts else ["No detailed summary available."]

            # Ensure text displayed in UI uses '>='
            cleaned_paragraphs = [p.replace("≥", ">=") for p in paragraphs]

            # Use st.markdown for card structure
            st.markdown(f"""
            <div style="background:{cat_info['color']}; border:1px solid rgba(0,0,0,0.06); border-radius:12px; padding:16px; margin-bottom:16px;">
                <h4 style="margin:0 0 8px 0;">{get_feature_display_name_stroke(feat_key)}</h4>
            """, unsafe_allow_html=True)

            for p in cleaned_paragraphs:
                 st.markdown(f'<p style="margin:6px 0; font-size:15px; line-height:1.5;">{p}</p>', unsafe_allow_html=True)

            if link_html:
                 st.markdown(f'<div style="margin-top:10px; text-align:right;">{link_html}</div>', unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True) # Close card div

