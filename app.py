from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(
    page_title="Mobile Price Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_FILE = Path(__file__).with_name("Mobile Price Prediction Datatset.csv")
TARGET = "Price"
BRAND_SOURCE = "Brand me"
NUMERIC_FEATURES = [
    "Ratings",
    "RAM",
    "ROM",
    "Mobile_Size",
    "Primary_Cam",
    "Selfi_Cam",
    "Battery_Power",
]
CATEGORICAL_FEATURES = ["Brand"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def normalize_brand(value: object) -> str:
    """Keep a stable manufacturer label from the dataset's product-name field."""
    name = str(value).strip()
    words = name.split()
    if not words:
        return "unknown"
    if len(words) > 1 and " ".join(words[:2]).casefold() == "i kall":
        return "i kall"
    return words[0].casefold()


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {BRAND_SOURCE, TARGET, *NUMERIC_FEATURES}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError("The CSV is missing required columns: " + ", ".join(missing))

    clean = frame.copy()
    clean["Brand"] = clean[BRAND_SOURCE].map(normalize_brand)
    for column in NUMERIC_FEATURES + [TARGET]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.loc[clean[TARGET].notna() & (clean[TARGET] >= 0)].copy()
    if clean.empty:
        raise ValueError("No usable rows with a numeric, non-negative Price were found.")
    return clean


@st.cache_resource(show_spinner="Training the price model from the supplied dataset...")
def train_model(csv_bytes: bytes):
    raw = pd.read_csv(BytesIO(csv_bytes))
    frame = prepare_frame(raw)
    x = frame[FEATURES]
    y = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
            (
                "brand",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    regressor = Pipeline(
        [
            ("prepare", preprocessor),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=500,
                    min_samples_leaf=2,
                    max_features=0.9,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model = TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1
    )
    model.fit(x_train, y_train)
    predictions = np.maximum(model.predict(x_test), 0)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "median_ae": float(median_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "test_rows": int(len(y_test)),
        "rows": int(len(frame)),
        "missing_cells": int(frame[FEATURES].isna().sum().sum()),
        "median_price": float(frame[TARGET].median()),
        "max_price": float(frame[TARGET].max()),
    }
    return model, metrics, frame


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def predict_price(model, values: dict[str, object]) -> float:
    sample = pd.DataFrame([{key: values[key] for key in FEATURES}])
    return float(max(model.predict(sample)[0], 0))


st.markdown(
    """
    <style>
      .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }
      [data-testid="stSidebar"] {
        border-right: 1px solid var(--st-border-color, var(--border-color, rgba(128, 128, 128, .25)));
      }
      .hero-kicker {
        color: var(--st-primary-color, var(--primary-color, inherit));
        font-weight: 750;
        letter-spacing: .14em;
        font-size: .74rem;
        text-transform: uppercase;
      }
      .hero-subtitle {
        color: inherit;
        opacity: .76;
        font-size: 1.05rem;
        line-height: 1.5;
        margin-top: -.55rem;
      }
      div[data-testid="stMetric"] {
        border: 1px solid var(--st-border-color, var(--border-color, rgba(128, 128, 128, .25)));
        padding: 1rem 1.1rem;
        border-radius: 16px;
        min-height: 6rem;
      }
      div[data-testid="stForm"] {
        border: 1px solid var(--st-border-color, var(--border-color, rgba(128, 128, 128, .25)));
        border-radius: 18px;
        padding: 1.15rem 1.2rem .9rem;
      }
      [data-baseweb="tab-list"] { gap: .35rem; }
      [data-baseweb="tab"] { font-weight: 650; }
      .stButton > button {
        border-radius: 12px;
        font-weight: 650;
        min-height: 2.8rem;
        transition: transform .15s ease, box-shadow .15s ease;
      }
      .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(0, 0, 0, .12);
      }
      .small-note {
        color: inherit;
        opacity: .76;
        font-size: .9rem;
      }
      @media (max-width: 760px) {
        .block-container { padding: 1.3rem 1rem 2rem; }
        div[data-testid="stMetric"] { padding: .8rem; min-height: 5.4rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📱 Mobile Price Predictor")
    st.caption("The supplied phone dataset loads automatically.")
    st.markdown("**Dataset**")
    st.caption(DATA_FILE.name)
    try:
        source_bytes = DATA_FILE.read_bytes()
    except OSError:
        st.error(f"Keep {DATA_FILE.name} in the same folder as app.py.")
        st.stop()

try:
    model, metrics, data = train_model(source_bytes)
except Exception as exc:
    st.error(f"Could not load or train from the selected dataset. {exc}")
    st.stop()

st.markdown('<div class="hero-kicker">Machine learning project</div>', unsafe_allow_html=True)
st.title("Mobile price prediction")
st.markdown(
    '<div class="hero-subtitle">Estimate a phone price in Indian rupees from its brand and specifications.</div>',
    unsafe_allow_html=True,
)
st.write("")

predict_tab, overview_tab = st.tabs(["🔮 Predict a price", "📊 Dataset & model"])

with predict_tab:
    left, right = st.columns([1.15, 0.85], gap="large")
    brand_display = {}
    for raw_name in data[BRAND_SOURCE].dropna().astype(str):
        normalized = normalize_brand(raw_name)
        brand_display.setdefault(normalized, raw_name.split()[0] if normalized != "i kall" else "I Kall")
    brands = sorted(brand_display, key=lambda item: brand_display[item].casefold())
    default_brand = "samsung" if "samsung" in brands else brands[0]

    with left:
        st.subheader("Phone specifications")
        st.caption("Adjust the values, then select Estimate price.")
        with st.form("prediction_form"):
            brand_options = brands + ["other / unlisted"]
            brand_choice = st.selectbox(
                "Brand", brand_options,
                index=brands.index(default_brand),
                format_func=lambda value: "Other / unlisted" if value == "other / unlisted" else brand_display.get(value, value.title()),
            )
            if brand_choice == "other / unlisted":
                typed_brand = st.text_input("Manufacturer name", value="New brand")
                brand_value = normalize_brand(typed_brand)
            else:
                brand_value = brand_choice

            one, two = st.columns(2)
            with one:
                rating = st.number_input("Rating (out of 5)", min_value=0.0, max_value=5.0, value=4.1, step=0.1)
                ram = st.number_input("RAM (GB)", min_value=0.0, max_value=64.0, value=6.0, step=1.0)
                rom = st.number_input("Storage (GB)", min_value=0.0, max_value=1024.0, value=64.0, step=8.0)
                screen = st.number_input("Screen size (inches)", min_value=1.0, max_value=20.0, value=6.2, step=0.1)
            with two:
                rear_camera = st.number_input("Rear camera (MP)", min_value=0.0, max_value=250.0, value=48.0, step=1.0)
                selfie_camera = st.number_input("Selfie camera (MP)", min_value=0.0, max_value=150.0, value=8.0, step=1.0)
                battery = st.number_input("Battery (mAh)", min_value=500.0, max_value=15000.0, value=4000.0, step=100.0)
            submitted = st.form_submit_button("Estimate price", type="primary", use_container_width=True)

        if submitted:
            user_values = {
                "Brand": brand_value,
                "Ratings": rating,
                "RAM": ram,
                "ROM": rom,
                "Mobile_Size": screen,
                "Primary_Cam": rear_camera,
                "Selfi_Cam": selfie_camera,
                "Battery_Power": battery,
            }
            st.session_state["last_prediction"] = predict_price(model, user_values)
            st.session_state["last_inputs"] = user_values

    with right:
        st.subheader("Estimated market price")
        if "last_prediction" not in st.session_state:
            st.session_state["last_prediction"] = predict_price(
                model,
                {
                    "Brand": default_brand,
                    "Ratings": 4.1,
                    "RAM": 6.0,
                    "ROM": 64.0,
                    "Mobile_Size": 6.2,
                    "Primary_Cam": 48.0,
                    "Selfi_Cam": 8.0,
                    "Battery_Power": 4000.0,
                },
            )
        with st.container(border=True):
            st.markdown("#### Your prediction")
            st.metric("Predicted price", format_inr(st.session_state["last_prediction"]))
            st.markdown(
                "The estimate is generated by an Extra Trees regression model trained on the selected CSV."
            )
            st.caption("Use as a data science estimate, not a live retail quote.")
        st.markdown(" ")
        st.markdown("#### Held-out model performance")
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Mean absolute error", format_inr(metrics["mae"]))
        metric_b.metric("R² score", f"{metrics['r2']:.2f}")
        st.caption(
            f"Evaluated on {metrics['test_rows']} held-out rows. Median absolute error: {format_inr(metrics['median_ae'])}."
        )

with overview_tab:
    st.subheader("Dataset overview")
    a, b, c, d = st.columns(4)
    a.metric("Phone records", f"{metrics['rows']:,}")
    b.metric("Brand groups", f"{len(brands):,}")
    c.metric("Median listed price", format_inr(metrics["median_price"]))
    d.metric("Missing feature values", f"{metrics['missing_cells']:,}")

    chart_col, text_col = st.columns([1.15, 0.85], gap="large")
    with chart_col:
        st.markdown("#### Price distribution")
        bins = [0, 2_000, 10_000, 25_000, 50_000, np.inf]
        labels = ["≤ ₹2k", "₹2k–10k", "₹10k–25k", "₹25k–50k", "> ₹50k"]
        distribution = pd.cut(data[TARGET], bins=bins, labels=labels, include_lowest=True).value_counts(sort=False)
        st.bar_chart(distribution.rename("Phone records"))
    with text_col:
        st.markdown("#### How the model works")
        st.markdown(
            """
            - **Target:** listed price in rupees.
            - **Inputs:** brand, rating, RAM, storage, screen size, cameras, and battery.
            - **Model:** Extra Trees regression with median imputation and one-hot brand encoding.
            - **Validation:** fixed 80/20 random holdout; target prices are log-scaled during training.
            """
        )
        st.info(
            f"Prices are strongly skewed: the median is {format_inr(metrics['median_price'])}, while the highest listed value is {format_inr(metrics['max_price'])}. This affects the rupee-sized error metric."
        )
    with st.expander("Preview dataset"):
        st.dataframe(data.drop(columns=["Brand"], errors="ignore").head(12), use_container_width=True)

with st.sidebar:
    st.divider()
    st.caption("Model validation uses a fixed 80/20 split (random state 42).")
