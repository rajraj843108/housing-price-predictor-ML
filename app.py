import pickle
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="USA Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CUSTOM CSS (Glassmorphism, Animations & Modern Dark/Clean Cards)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Animated gradient hero banner */
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(18px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .hero-banner {
        background: linear-gradient(-45deg, #0f172a, #1e3a8a, #2563eb, #0d9488);
        background-size: 400% 400%;
        animation: gradientShift 12s ease infinite;
        padding: 2rem 2.5rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
    }

    .hero-banner h1 {
        font-size: 2.3rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .hero-banner p {
        font-size: 1.05rem;
        opacity: 0.9;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        text-align: center;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        animation: fadeInUp 0.6s ease both;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px rgba(37, 99, 235, 0.18);
        border-color: #3b82f6;
    }

    .metric-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }

    .metric-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: #3b82f6;
        margin-top: 0.3rem;
    }

    .price-highlight {
        background: linear-gradient(135deg, #1d4ed8 0%, #0d9488 100%);
        border-radius: 18px;
        padding: 1.8rem;
        color: white;
        text-align: center;
        box-shadow: 0 12px 28px rgba(13, 148, 136, 0.28);
        animation: fadeInUp 0.5s ease both;
    }

    .price-highlight .label {
        font-size: 0.95rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.88;
    }

    .price-highlight .amount {
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0.35rem 0;
    }

    .price-highlight .sub {
        font-size: 0.9rem;
        opacity: 0.85;
    }

    div.stButton > button:first-child {
        background: linear-gradient(90deg, #2563eb, #0d9488);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    div.stButton > button:first-child:hover {
        transform: scale(1.02);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------------------------------
MODEL_PATH = "usa_house_price_model.pkl"  # <-- Change this to your exact .pkl filename

FEATURES = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Avg. Area Number of Bedrooms",
    "Area Population",
]


@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"Could not find `{MODEL_PATH}` in this directory. "
        "Place your pickle file next to `app.py` and update `MODEL_PATH` if needed."
    )
    st.stop()

# -----------------------------------------------------------------------------
# HERO HEADER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🏠 USA Housing Price Predictor</h1>
        <p>Powered by Tuned Linear Regression (Ridge) — Real-time valuation, feature impact breakdown & what-if simulator.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SIDEBAR INPUTS
# -----------------------------------------------------------------------------
st.sidebar.header("🎛️ Property Parameters")
st.sidebar.caption("Adjust the sliders to estimate a house price instantly.")

income = st.sidebar.slider(
    "Avg. Area Income ($)",
    min_value=17000,
    max_value=110000,
    value=68583,
    step=500,
)
house_age = st.sidebar.slider(
    "Avg. Area House Age (Years)",
    min_value=2.0,
    max_value=10.0,
    value=5.98,
    step=0.1,
)
rooms = st.sidebar.slider(
    "Avg. Area Number of Rooms",
    min_value=3.0,
    max_value=11.0,
    value=6.99,
    step=0.1,
)
bedrooms = st.sidebar.slider(
    "Avg. Area Number of Bedrooms",
    min_value=2.0,
    max_value=7.0,
    value=3.98,
    step=0.1,
)
population = st.sidebar.slider(
    "Area Population",
    min_value=500,
    max_value=70000,
    value=36164,
    step=500,
)

usd_to_inr = st.sidebar.number_input(
    "USD → INR Rate (Optional Display)",
    min_value=50.0,
    max_value=120.0,
    value=85.0,
    step=0.5,
)

predict_clicked = st.sidebar.button("✨ Animate Prediction")

# Build input DataFrame matching exact feature names from the pickle model
input_df = pd.DataFrame(
    [[income, house_age, rooms, bedrooms, population]],
    columns=FEATURES,
)

# Compute prediction & individual feature contributions
predicted_price = float(model.predict(input_df)[0])
coefs = np.asarray(model.coef_, dtype=float)
intercept = float(model.intercept_)
contributions = coefs * input_df.values[0]

# Baseline average market reference (from USA_Housing.csv describe stats)
AVG_PRICE = 1_232_073.0
diff_vs_avg = predicted_price - AVG_PRICE
pct_vs_avg = (diff_vs_avg / AVG_PRICE) * 100

if predict_clicked:
    progress = st.progress(0, text="Running Ridge Regression model...")
    for pct in range(0, 101, 20):
        time.sleep(0.06)
        progress.progress(pct, text=f"Calculating valuation... {pct}%")
    progress.empty()
    st.balloons()

# -----------------------------------------------------------------------------
# TOP PREDICTION BANNER & KPI CARDS
# -----------------------------------------------------------------------------
col_main, col_kpi1, col_kpi2, col_kpi3 = st.columns([2.2, 1, 1, 1])

with col_main:
    inr_crores = (predicted_price * usd_to_inr) / 1e7
    st.markdown(
        f"""
        <div class="price-highlight">
            <div class="label">Estimated House Price</div>
            <div class="amount">${predicted_price:,.0f}</div>
            <div class="sub">≈ ₹{inr_crores:.2f} Crores &nbsp;|&nbsp; {pct_vs_avg:+.1f}% vs market avg</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_kpi1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Market Average</div>
            <div class="metric-value">${AVG_PRICE/1e6:.2f}M</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_kpi2:
    price_per_room = predicted_price / max(rooms, 1)
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Value / Room</div>
            <div class="metric-value">${price_per_room/1e3:.0f}K</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_kpi3:
    tier = (
        "Luxury"
        if predicted_price >= 1_600_000
        else "Upper Mid"
        if predicted_price >= 1_250_000
        else "Standard"
        if predicted_price >= 900_000
        else "Budget"
    )
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Segment</div>
            <div class="metric-value">{tier}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# -----------------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["📊 Visual Breakdown", "📈 What-If Simulator", "🧠 Model Insights"]
)

# --- TAB 1: GAUGE + WATERFALL CONTRIBUTION ---
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Price Positioning Gauge")
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=predicted_price,
                number={"prefix": "$", "valueformat": ",.0f"},
                delta={
                    "reference": AVG_PRICE,
                    "prefix": "$",
                    "valueformat": ",.0f",
                },
                gauge={
                    "axis": {"range": [0, 2_500_000], "tickprefix": "$"},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {"range": [0, 900_000], "color": "rgba(148,163,184,0.25)"},
                        {"range": [900_000, 1_500_000], "color": "rgba(59,130,246,0.2)"},
                        {"range": [1_500_000, 2_500_000], "color": "rgba(13,148,136,0.25)"},
                    ],
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 4},
                        "thickness": 0.75,
                        "value": AVG_PRICE,
                    },
                },
            )
        )
        gauge.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(gauge, use_container_width=True)

    with c2:
        st.subheader("How Each Feature Builds the Price")
        waterfall = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute"] + ["relative"] * len(FEATURES) + ["total"],
                x=["Intercept"]
                + [f.replace("Avg. Area ", "") for f in FEATURES]
                + ["Predicted"],
                y=[intercept] + contributions.tolist() + [0],
                text=[f"${intercept/1e6:.2f}M"]
                + [f"{'+' if v >= 0 else ''}${v/1e3:,.0f}K" for v in contributions]
                + [f"${predicted_price/1e6:.2f}M"],
                textposition="outside",
                increasing={"marker": {"color": "#10b981"}},
                decreasing={"marker": {"color": "#ef4444"}},
                totals={"marker": {"color": "#2563eb"}},
            )
        )
        waterfall.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=40, b=20),
            yaxis_title="Price Impact ($)",
            showlegend=False,
        )
        st.plotly_chart(waterfall, use_container_width=True)

    # Radar comparison against dataset averages
    st.subheader("Property Profile vs. Dataset Average")
    averages = {
        "Avg. Area Income": 68583.0,
        "Avg. Area House Age": 5.98,
        "Avg. Area Number of Rooms": 6.99,
        "Avg. Area Number of Bedrooms": 3.98,
        "Area Population": 36164.0,
    }
    max_vals = {
        "Avg. Area Income": 110000.0,
        "Avg. Area House Age": 10.0,
        "Avg. Area Number of Rooms": 11.0,
        "Avg. Area Number of Bedrooms": 7.0,
        "Area Population": 70000.0,
    }
    short_labels = [f.replace("Avg. Area ", "") for f in FEATURES]
    user_norm = [input_df[f].iloc[0] / max_vals[f] * 100 for f in FEATURES]
    avg_norm = [averages[f] / max_vals[f] * 100 for f in FEATURES]

    radar = go.Figure()
    radar.add_trace(
        go.Scatterpolar(
            r=user_norm + [user_norm[0]],
            theta=short_labels + [short_labels[0]],
            fill="toself",
            name="Your Property",
            line_color="#2563eb",
        )
    )
    radar.add_trace(
        go.Scatterpolar(
            r=avg_norm + [avg_norm[0]],
            theta=short_labels + [short_labels[0]],
            fill="toself",
            name="Market Average",
            line_color="#0d9488",
        )
    )
    radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=380,
        margin=dict(l=40, r=40, t=30, b=30),
    )
    st.plotly_chart(radar, use_container_width=True)

# --- TAB 2: WHAT-IF SENSITIVITY SIMULATOR ---
with tab2:
    st.subheader("Interactive Sensitivity Curve")
    selected_feature = st.selectbox("Select a feature to vary:", FEATURES)

    ranges = {
        "Avg. Area Income": np.linspace(17000, 110000, 50),
        "Avg. Area House Age": np.linspace(2.0, 10.0, 50),
        "Avg. Area Number of Rooms": np.linspace(3.0, 11.0, 50),
        "Avg. Area Number of Bedrooms": np.linspace(2.0, 7.0, 50),
        "Area Population": np.linspace(500, 70000, 50),
    }

    sweep_df = pd.concat([input_df] * 50, ignore_index=True)
    sweep_df[selected_feature] = ranges[selected_feature]
    sweep_prices = model.predict(sweep_df)

    line_fig = px.line(
        x=ranges[selected_feature],
        y=sweep_prices,
        labels={"x": selected_feature, "y": "Predicted Price ($)"},
        title=f"Effect of {selected_feature} on Price (Holding Other Inputs Constant)",
    )
    line_fig.update_traces(line=dict(color="#2563eb", width=3))
    line_fig.add_scatter(
        x=[input_df[selected_feature].iloc[0]],
        y=[predicted_price],
        mode="markers+text",
        marker=dict(size=14, color="#ef4444"),
        text=["Current"],
        textposition="top center",
        name="Your Input",
    )
    line_fig.update_layout(height=420, hovermode="x unified")
    st.plotly_chart(line_fig, use_container_width=True)

    # Downloadable summary
    result_df = input_df.copy()
    result_df["Predicted Price ($)"] = round(predicted_price, 2)
    st.download_button(
        label="📥 Download Prediction as CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="housing_prediction.csv",
        mime="text/csv",
    )

# --- TAB 3: MODEL INSIGHTS ---
with tab3:
    st.subheader("Ridge Regression Coefficients")
    coef_df = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Coefficient ($ per 1 unit)": coefs,
            "Current Contribution ($)": contributions,
        }
    )

    bar_fig = px.bar(
        coef_df,
        x="Current Contribution ($)",
        y="Feature",
        orientation="h",
        color="Current Contribution ($)",
        color_continuous_scale="Tealgrn",
        title="Current Dollar Contribution by Feature",
    )
    bar_fig.update_layout(height=360, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(bar_fig, use_container_width=True)

    st.dataframe(
        coef_df.style.format(
            {
                "Coefficient ($ per 1 unit)": "${:,.2f}",
                "Current Contribution ($)": "${:,.2f}",
            }
        ),
        use_container_width=True,
    )

    st.info(
        f"**Model Details:** `Ridge(alpha={getattr(model, 'alpha', 'N/A')})` | "
        f"**Intercept:** `${intercept:,.2f}` | "
        f"**Features:** `{len(FEATURES)}`"
    )