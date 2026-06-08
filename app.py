import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background-color: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0f1628;
    border-right: 1px solid #1e2d4a;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1a2332 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin-bottom: 10px;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #38bdf8;
}
.metric-label {
    font-size: 0.8rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* Risk badges */
.risk-high {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 1px solid #ef4444;
    color: #fca5a5;
    padding: 8px 20px;
    border-radius: 999px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 2px;
    display: inline-block;
}
.risk-medium {
    background: linear-gradient(135deg, #78350f, #92400e);
    border: 1px solid #f59e0b;
    color: #fcd34d;
    padding: 8px 20px;
    border-radius: 999px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 2px;
    display: inline-block;
}
.risk-low {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #10b981;
    color: #6ee7b7;
    padding: 8px 20px;
    border-radius: 999px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 2px;
    display: inline-block;
}

/* Section headers */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 1px solid #1e3a5f;
}

/* Result box */
.result-box {
    background: linear-gradient(135deg, #0f1f35 0%, #162032 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 30px;
    text-align: center;
}

/* Probability bar */
.prob-bar-container {
    background: #1e2d4a;
    border-radius: 999px;
    height: 12px;
    margin: 12px 0;
    overflow: hidden;
}

/* History table */
.history-row {
    background: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

/* Inputs */
[data-testid="stSelectbox"] > div,
[data-testid="stNumberInput"] > div {
    background-color: #111827 !important;
    border-color: #1e3a5f !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #0284c7);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    letter-spacing: 1px;
    padding: 12px 24px;
    width: 100%;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #38bdf8, #0ea5e9);
    transform: translateY(-1px);
}

/* Divider */
hr { border-color: #1e3a5f; }

/* Hide streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'customer_churn_model.pkl')
    with open(model_path, 'rb') as f:
        return pickle.load(f)

pkg = load_model()
model      = pkg['model']
scaler     = pkg['scaler']
feat_cols  = pkg['feature_columns']

# ── Session state for history ─────────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []

# ── Prediction function ───────────────────────────────────────────────────────
def predict_churn(customer_data: dict) -> dict:
    input_df = pd.DataFrame([customer_data])
    input_df = pd.get_dummies(input_df, drop_first=True)
    input_df = input_df.reindex(columns=feat_cols, fill_value=0)
    num_cols = ['tenure', 'MonthlyCharges']
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    proba = model.predict_proba(input_df)[0][1]
    if proba >= 0.6:
        risk, action, color = 'HIGH',   'Immediate retention offer recommended', 'high'
    elif proba >= 0.4:
        risk, action, color = 'MEDIUM', 'Monitor closely — consider loyalty incentive', 'medium'
    else:
        risk, action, color = 'LOW',    'No immediate action needed', 'low'
    return {
        'probability': round(float(proba), 3),
        'prediction':  'Will Churn' if proba >= 0.4 else 'Will Not Churn',
        'risk':        risk,
        'action':      action,
        'color':       color
    }

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 20px 0 30px 0;'>
        <div style='font-family: Space Mono, monospace; font-size: 1.2rem; 
                    color: #38bdf8; font-weight: 700; letter-spacing: 2px;'>
            📡 CHURN<br>PREDICTOR
        </div>
        <div style='font-size: 0.75rem; color: #475569; margin-top: 6px;'>
            Telco Customer Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🔮 Predict", "📊 Dashboard", "📋 History"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size: 0.75rem; color: #475569;'>
        <div style='margin-bottom: 6px;'>MODEL INFO</div>
        <div style='color: #94a3b8;'>Random Forest</div>
        <div style='color: #94a3b8;'>29 features</div>
        <div style='color: #94a3b8;'>ROC-AUC: 0.8568</div>
        <div style='color: #94a3b8;'>Accuracy: 76.4%</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    total = len(st.session_state.history)
    high  = sum(1 for h in st.session_state.history if h['risk'] == 'HIGH')
    st.markdown(f"""
    <div style='font-size: 0.75rem; color: #475569;'>
        <div style='margin-bottom: 6px;'>SESSION STATS</div>
        <div style='color: #94a3b8;'>Predictions: {total}</div>
        <div style='color: #ef4444;'>High Risk: {high}</div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 1 — PREDICT
# ══════════════════════════════════════════════════════════════
if page == "🔮 Predict":
    st.markdown("""
    <div style='margin-bottom: 32px;'>
        <h1 style='font-family: Space Mono, monospace; font-size: 1.8rem; 
                   color: #f1f5f9; margin: 0; letter-spacing: -1px;'>
            Customer Churn Prediction
        </h1>
        <p style='color: #64748b; margin-top: 8px; font-size: 0.95rem;'>
            Enter customer details below to predict churn probability
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_form, col_result = st.columns([1.2, 1], gap="large")

    with col_form:
        # ── Account Info ──
        st.markdown('<div class="section-title">Account Information</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            tenure          = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
            contract        = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment_method  = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
        with c2:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
            paperless       = st.selectbox("Paperless Billing", ["Yes", "No"])
            senior          = st.selectbox("Senior Citizen", ["No", "Yes"])

        st.markdown('<div class="section-title" style="margin-top:20px;">Demographics</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            gender     = st.selectbox("Gender", ["Male", "Female"])
            partner    = st.selectbox("Partner", ["Yes", "No"])
        with c4:
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            phone      = st.selectbox("Phone Service", ["Yes", "No"])

        st.markdown('<div class="section-title" style="margin-top:20px;">Internet Services</div>', unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        with c5:
            internet        = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup   = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_prot     = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        with c6:
            tech_support    = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv    = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies= st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            multiple_lines  = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("⚡ PREDICT CHURN", use_container_width=True)

    with col_result:
        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)

        if predict_btn:
            customer = {
                'gender':           gender,
                'SeniorCitizen':    1 if senior == "Yes" else 0,
                'Partner':          partner,
                'Dependents':       dependents,
                'tenure':           tenure,
                'PhoneService':     phone,
                'MultipleLines':    multiple_lines,
                'InternetService':  internet,
                'OnlineSecurity':   online_security,
                'OnlineBackup':     online_backup,
                'DeviceProtection': device_prot,
                'TechSupport':      tech_support,
                'StreamingTV':      streaming_tv,
                'StreamingMovies':  streaming_movies,
                'Contract':         contract,
                'PaperlessBilling': paperless,
                'PaymentMethod':    payment_method,
                'MonthlyCharges':   monthly_charges
            }

            result = predict_churn(customer)
            prob_pct = int(result['probability'] * 100)

            # Save to history
            st.session_state.history.append({
                'time':        datetime.now().strftime("%H:%M:%S"),
                'tenure':      tenure,
                'contract':    contract,
                'monthly':     monthly_charges,
                'probability': result['probability'],
                'prediction':  result['prediction'],
                'risk':        result['risk'],
                'action':      result['action']
            })

            # ── Result display ──
            risk_class = f"risk-{result['color']}"
            st.markdown(f"""
            <div class="result-box">
                <div style='font-size: 0.75rem; color: #475569; 
                            letter-spacing: 2px; text-transform: uppercase; margin-bottom: 16px;'>
                    Churn Probability
                </div>
                <div style='font-family: Space Mono, monospace; font-size: 4rem; 
                            font-weight: 700; color: {"#ef4444" if prob_pct >= 60 else "#f59e0b" if prob_pct >= 40 else "#10b981"};
                            line-height: 1;'>
                    {prob_pct}%
                </div>
                <div class="prob-bar-container" style="margin: 20px 0;">
                    <div style="width: {prob_pct}%; height: 100%; 
                                background: {"linear-gradient(90deg,#ef4444,#dc2626)" if prob_pct >= 60 else "linear-gradient(90deg,#f59e0b,#d97706)" if prob_pct >= 40 else "linear-gradient(90deg,#10b981,#059669)"};
                                border-radius: 999px; transition: width 0.5s;"></div>
                </div>
                <div style='margin: 16px 0;'>
                    <span class="{risk_class}">{result['risk']} RISK</span>
                </div>
                <div style='font-size: 0.9rem; color: #94a3b8; margin-top: 16px;'>
                    {result['prediction']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Recommended action ──
            st.markdown(f"""
            <div style='background: #0f1628; border: 1px solid #1e3a5f; 
                        border-radius: 10px; padding: 16px;'>
                <div style='font-size: 0.7rem; color: #475569; 
                            letter-spacing: 2px; text-transform: uppercase; margin-bottom: 8px;'>
                    Recommended Action
                </div>
                <div style='color: #e2e8f0; font-size: 0.9rem;'>
                    {result['action']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Key risk factors gauge ──
            st.markdown('<div class="section-title">Key Risk Signals</div>', unsafe_allow_html=True)

            factors = []
            if contract == "Month-to-month": factors.append(("Month-to-month contract", 90))
            if tenure < 12:                  factors.append(("New customer (<1 year)", 80))
            if internet == "Fiber optic":    factors.append(("Fiber optic service", 65))
            if monthly_charges > 70:         factors.append(("High monthly charges", 60))
            if payment_method == "Electronic check": factors.append(("Electronic check payment", 55))
            if online_security == "No":      factors.append(("No online security", 45))
            if not factors:
                factors.append(("Long tenure — loyal customer", 15))
                factors.append(("Stable contract type", 10))

            for label, score in factors[:4]:
                color = "#ef4444" if score >= 70 else "#f59e0b" if score >= 50 else "#10b981"
                st.markdown(f"""
                <div style='margin-bottom: 10px;'>
                    <div style='display: flex; justify-content: space-between; 
                                font-size: 0.8rem; color: #94a3b8; margin-bottom: 4px;'>
                        <span>{label}</span>
                        <span style='color: {color};'>{score}%</span>
                    </div>
                    <div style='background: #1e2d4a; border-radius: 999px; height: 6px;'>
                        <div style='width: {score}%; height: 100%; background: {color}; 
                                    border-radius: 999px;'></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-box" style='padding: 60px 30px;'>
                <div style='font-size: 3rem; margin-bottom: 16px;'>📡</div>
                <div style='color: #475569; font-size: 0.9rem;'>
                    Fill in customer details and click<br>
                    <strong style='color: #38bdf8;'>PREDICT CHURN</strong> to see results
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 2 — DASHBOARD
# ══════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.markdown("""
    <div style='margin-bottom: 32px;'>
        <h1 style='font-family: Space Mono, monospace; font-size: 1.8rem; 
                   color: #f1f5f9; margin: 0; letter-spacing: -1px;'>
            Model Dashboard
        </h1>
        <p style='color: #64748b; margin-top: 8px; font-size: 0.95rem;'>
            Model performance metrics and dataset insights
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Top metrics ──
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">0.857</div>
            <div class="metric-label">ROC-AUC Score</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">76.4%</div>
            <div class="metric-label">Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">7,043</div>
            <div class="metric-label">Training Samples</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">26.5%</div>
            <div class="metric-label">Dataset Churn Rate</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        # ── Model comparison chart ──
        st.markdown('<div class="section-title">Model Comparison — ROC-AUC</div>', unsafe_allow_html=True)
        models_data = {
            'Model': ['Decision Tree', 'XGBoost', 'Random Forest', 'Logistic Reg.', 'Tuned RF'],
            'CV AUC': [0.7773, 0.9055, 0.9188, 0.8787, 0.9165],
            'Test AUC': [0.6465, 0.8100, 0.8197, 0.8322, 0.8568]
        }
        fig1 = go.Figure()
        fig1.add_trace(go.Bar(
            name='CV ROC-AUC', x=models_data['Model'], y=models_data['CV AUC'],
            marker_color='#0ea5e9', opacity=0.7
        ))
        fig1.add_trace(go.Bar(
            name='Test ROC-AUC', x=models_data['Model'], y=models_data['Test AUC'],
            marker_color='#38bdf8'
        ))
        fig1.update_layout(
            barmode='group', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8', size=11), height=300,
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8')),
            xaxis=dict(gridcolor='#1e2d4a'), yaxis=dict(gridcolor='#1e2d4a', range=[0.5, 1.0]),
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig1, use_container_width=True)

        # ── Confusion matrix ──
        st.markdown('<div class="section-title">Confusion Matrix — Best Model</div>', unsafe_allow_html=True)
        cm_values = [[798, 247], [100, 274]]
        fig3 = go.Figure(go.Heatmap(
            z=cm_values,
            x=['Predicted No Churn', 'Predicted Churn'],
            y=['Actual No Churn', 'Actual Churn'],
            colorscale=[[0, '#0f172a'], [1, '#0ea5e9']],
            text=[[str(v) for v in row] for row in cm_values],
            texttemplate='<b>%{text}</b>',
            textfont=dict(size=20, color='white'),
            showscale=False
        ))
        fig3.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8', size=11), height=280,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_r:
        # ── Feature importance ──
        st.markdown('<div class="section-title">Top 10 Feature Importances</div>', unsafe_allow_html=True)
        features = {
            'tenure': 0.2141, 'MonthlyCharges': 0.1918,
            'Contract_Two year': 0.0646, 'OnlineSecurity_Yes': 0.0457,
            'InternetService_Fiber optic': 0.0439, 'Contract_One year': 0.0398,
            'TechSupport_Yes': 0.0312, 'PaymentMethod_Electronic check': 0.0287,
            'gender_Male': 0.0265, 'OnlineBackup_Yes': 0.0241
        }
        fig2 = go.Figure(go.Bar(
            x=list(features.values()),
            y=list(features.keys()),
            orientation='h',
            marker=dict(
                color=list(features.values()),
                colorscale=[[0, '#1e3a5f'], [1, '#38bdf8']],
                showscale=False
            )
        ))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8', size=10), height=340,
            xaxis=dict(gridcolor='#1e2d4a'),
            yaxis=dict(gridcolor='rgba(0,0,0,0)'),
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig2, use_container_width=True)

        # ── Churn by contract ──
        st.markdown('<div class="section-title">Churn Rate by Contract Type</div>', unsafe_allow_html=True)
        fig4 = go.Figure(go.Bar(
            x=['Month-to-month', 'One year', 'Two year'],
            y=[42.7, 11.3, 2.8],
            marker=dict(color=['#ef4444', '#f59e0b', '#10b981']),
            text=['42.7%', '11.3%', '2.8%'],
            textposition='outside',
            textfont=dict(color='#94a3b8')
        ))
        fig4.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8', size=11), height=260,
            xaxis=dict(gridcolor='rgba(0,0,0,0)'),
            yaxis=dict(gridcolor='#1e2d4a', title='Churn Rate (%)'),
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=False
        )
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE 3 — HISTORY
# ══════════════════════════════════════════════════════════════
elif page == "📋 History":
    st.markdown("""
    <div style='margin-bottom: 32px;'>
        <h1 style='font-family: Space Mono, monospace; font-size: 1.8rem; 
                   color: #f1f5f9; margin: 0; letter-spacing: -1px;'>
            Prediction History
        </h1>
        <p style='color: #64748b; margin-top: 8px; font-size: 0.95rem;'>
            All predictions made in this session
        </p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown("""
        <div style='text-align: center; padding: 80px 0; color: #475569;'>
            <div style='font-size: 3rem; margin-bottom: 16px;'>📋</div>
            <div>No predictions yet. Go to <strong style='color: #38bdf8;'>Predict</strong> to get started.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Summary stats ──
        history = st.session_state.history
        total  = len(history)
        high   = sum(1 for h in history if h['risk'] == 'HIGH')
        medium = sum(1 for h in history if h['risk'] == 'MEDIUM')
        low    = sum(1 for h in history if h['risk'] == 'LOW')
        avg_prob = np.mean([h['probability'] for h in history])

        s1, s2, s3, s4, s5 = st.columns(5)
        for col, val, label in zip(
            [s1, s2, s3, s4, s5],
            [total, high, medium, low, f"{avg_prob:.1%}"],
            ["Total", "High Risk", "Medium Risk", "Low Risk", "Avg Probability"]
        ):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="font-size: 1.6rem;">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Risk distribution pie ──
        col_pie, col_table = st.columns([1, 2], gap="large")
        with col_pie:
            st.markdown('<div class="section-title">Risk Distribution</div>', unsafe_allow_html=True)
            fig_pie = go.Figure(go.Pie(
                labels=['High Risk', 'Medium Risk', 'Low Risk'],
                values=[high, medium, low],
                marker=dict(colors=['#ef4444', '#f59e0b', '#10b981']),
                hole=0.5,
                textfont=dict(color='white')
            ))
            fig_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8'), height=250,
                legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8')),
                margin=dict(l=0, r=0, t=10, b=0)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_table:
            st.markdown('<div class="section-title">All Predictions</div>', unsafe_allow_html=True)
            for i, h in enumerate(reversed(history)):
                risk_colors = {'HIGH': '#ef4444', 'MEDIUM': '#f59e0b', 'LOW': '#10b981'}
                color = risk_colors.get(h['risk'], '#94a3b8')
                st.markdown(f"""
                <div style='background: #111827; border: 1px solid #1e2d4a; border-radius: 8px; 
                            padding: 12px 16px; margin-bottom: 8px;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div>
                            <span style='font-family: Space Mono, monospace; font-size: 0.8rem; 
                                         color: #475569;'>#{total - i} · {h['time']}</span>
                            <div style='color: #e2e8f0; font-size: 0.9rem; margin-top: 4px;'>
                                Tenure: <b>{h['tenure']}mo</b> · 
                                Contract: <b>{h['contract']}</b> · 
                                Monthly: <b>${h['monthly']}</b>
                            </div>
                        </div>
                        <div style='text-align: right;'>
                            <div style='font-family: Space Mono, monospace; font-size: 1.2rem; 
                                        font-weight: 700; color: {color};'>
                                {int(h['probability']*100)}%
                            </div>
                            <div style='font-size: 0.75rem; color: {color}; 
                                        letter-spacing: 1px;'>{h['risk']}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Clear history ──
        if st.button("🗑️ Clear History", use_container_width=False):
            st.session_state.history = []
            st.rerun()