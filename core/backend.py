"""Model + data layer. Copied byte-for-byte from the original app.py - do not edit.

Every number the UI shows is produced here. The UI only calls these functions.
"""
import streamlit as st
import pandas as pd
import pickle


# =====================================================================
# BACKEND — copied unchanged from the original app.py.
# Do not edit: these lines define how every number on screen is produced.
# =====================================================================

# ---------------- Load data & model (cached) ----------------
@st.cache_data
def load_data():
    return pd.read_csv("bengaluru_features.csv")

@st.cache_resource
def load_model():
    with open("geodemand_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return model, le

# Compute success_probability for the WHOLE dataset only once, not on every click
@st.cache_data
def compute_all_probabilities(df, _model, _le):
    df = df.copy()
    X_all = df[['competition_score', 'demand_score']].copy()
    X_all['business_type_encoded'] = _le.transform(df['business_type'])
    df['success_probability'] = _model.predict_proba(
        X_all[['competition_score', 'demand_score', 'business_type_encoded']]
    )[:, 1]
    return df

# For a CHOSEN business type, score EVERY location in the city as if that
# business type were opened there — regardless of what's actually there today.
# This is what powers the "top alternative locations" recommendation.
@st.cache_data
def compute_probability_for_type(df, _model, _le, biz_type):
    df = df.copy()
    encoded = _le.transform([biz_type])[0]
    X = df[['competition_score', 'demand_score']].copy()
    X['business_type_encoded'] = encoded
    df['type_probability'] = _model.predict_proba(
        X[['competition_score', 'demand_score', 'business_type_encoded']]
    )[:, 1]
    return df

df = load_data()
model, le = load_model()
df = compute_all_probabilities(df, model, le)


# The two functions below wrap the original inline dashboard code
# (original app.py lines 231-240 and 265-268) without changing it.
def predict_for(selected_name, business_type):
    selected_row = df[df['name'] == selected_name].iloc[0]

    # ---------------- Prediction ----------------
    input_encoded = le.transform([business_type])[0]
    comp_score = selected_row['competition_score']
    demand_score = selected_row['demand_score']

    X_input = pd.DataFrame([[comp_score, demand_score, input_encoded]],
                            columns=['competition_score', 'demand_score', 'business_type_encoded'])
    probability = model.predict_proba(X_input)[0][1]
    return selected_row, probability, comp_score, demand_score


def top_alternatives(business_type, selected_name):
    # ---------------- Top 3 alternative locations for this business type ----------------
    type_df = compute_probability_for_type(df, model, le, business_type)
    top_alts = type_df[type_df['name'] != selected_name].sort_values(
        'type_probability', ascending=False
    ).drop_duplicates(subset=['latitude', 'longitude']).head(3)
    return type_df, top_alts
