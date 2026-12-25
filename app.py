
import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier


# ============================================================
# MILESTONE 1: PROJECT CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

DATA_PATH = os.path.join(DATA_DIR, "creditcard.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "fraudshield_model.joblib")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

st.markdown(
    """
    <style>
    :root {
        --ink: #12243a;
        --muted: #64758b;
        --navy: #0c1d32;
        --blue: #2874f0;
        --teal: #18a999;
        --gold: #f0b35a;
        --line: #e2eaf2;
        --paper: #ffffff;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(40, 116, 240, 0.08), transparent 34%),
            linear-gradient(180deg, #f5f8fc 0%, #f0f4f9 100%);
        color: var(--ink);
    }

    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1440px;
        padding: 2rem 3rem 3rem;
    }

    [data-testid="stHeader"] {
        background: rgba(245, 248, 252, 0.82);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1c31 0%, #102b46 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #e8f0fa;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #aebed0;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        margin: 0.18rem 0;
        padding: 0.55rem 0.7rem;
        border-radius: 10px;
        transition: background 0.15s ease;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.08);
    }

    .brand-mark {
        margin: 0.25rem 0 1.25rem;
        padding: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(40, 116, 240, 0.2), rgba(24, 169, 153, 0.12));
    }

    .brand-mark strong {
        display: block;
        color: #fff;
        font-size: 1.12rem;
        letter-spacing: 0.01em;
    }

    .brand-mark span {
        color: #afc2d8;
        font-size: 0.78rem;
    }

    .page-hero {
        position: relative;
        overflow: hidden;
        margin: 0.25rem 0 1.7rem;
        padding: 2rem 2.2rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 22px;
        background: linear-gradient(115deg, #0b1c31 0%, #123a5a 65%, #17615f 115%);
        box-shadow: 0 18px 44px rgba(13, 35, 59, 0.15);
        color: white;
    }

    .page-hero::after {
        content: "";
        position: absolute;
        top: -105px;
        right: -45px;
        width: 250px;
        height: 250px;
        border: 1px solid rgba(255, 255, 255, 0.13);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255, 255, 255, 0.035), 0 0 0 58px rgba(255, 255, 255, 0.025);
    }

    .page-hero .eyebrow {
        margin-bottom: 0.45rem;
        color: #8de0d1;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }

    .page-hero h1 {
        position: relative;
        z-index: 1;
        margin: 0;
        color: #fff;
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        font-weight: 800;
        letter-spacing: -0.035em;
    }

    .page-hero p {
        position: relative;
        z-index: 1;
        max-width: 760px;
        margin: 0.55rem 0 0;
        color: #cad9e8;
        font-size: 1rem;
    }

    h2, h3 {
        color: var(--ink) !important;
        letter-spacing: -0.025em;
    }

    h2 {
        margin-top: 1rem;
        font-weight: 800;
    }

    [data-testid="stMetric"] {
        min-height: 120px;
        padding: 1.15rem 1.25rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: var(--paper);
        box-shadow: 0 8px 24px rgba(22, 43, 69, 0.055);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-weight: 700;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-weight: 800;
        letter-spacing: -0.035em;
    }

    .stButton > button, .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {
        min-height: 44px;
        border: 0;
        border-radius: 11px;
        background: linear-gradient(110deg, #2369df, #18a999);
        color: #fff;
        font-weight: 750;
        box-shadow: 0 8px 18px rgba(35, 105, 223, 0.18);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        border: 0;
        color: #fff;
        transform: translateY(-1px);
        box-shadow: 0 11px 22px rgba(35, 105, 223, 0.26);
    }

    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 15px;
        background: #fff;
        box-shadow: 0 7px 22px rgba(22, 43, 69, 0.045);
    }

    [data-testid="stPlotlyChart"] {
        padding: 0.4rem;
    }

    [data-testid="stAlert"], [data-testid="stExpander"] {
        border-radius: 13px;
    }

    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
        border-radius: 10px;
    }

    hr {
        border-color: var(--line);
    }

    @media (max-width: 800px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding: 1.2rem 1rem 2rem;
        }

        .page-hero {
            padding: 1.5rem;
            border-radius: 17px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def render_page_header(title, description, section="FRAUDSHIELD AI"):
    st.markdown(
        f"""
        <div class="page-hero">
            <div class="eyebrow">{section}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_chart(fig):
    fig.update_layout(
        template="plotly_white",
        colorway=["#2874f0", "#18a999", "#f0b35a", "#7c5ce7", "#e26d5a"],
        paper_bgcolor="#ffffff",
        plot_bgcolor="#fbfdff",
        font=dict(family="Arial, sans-serif", color="#26384d"),
        margin=dict(l=35, r=25, t=65, b=40),
        title=dict(font=dict(size=17, color="#12243a"))
    )
    fig.update_xaxes(gridcolor="#e8eef5", zerolinecolor="#d9e3ed")
    fig.update_yaxes(gridcolor="#e8eef5", zerolinecolor="#d9e3ed")
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def calculate_metrics(y_true, y_pred, y_prob):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob)
    }


def show_confusion_matrix(y_true, y_pred, title):

    cm = confusion_matrix(y_true, y_pred)

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Transactions"
        },
        color_continuous_scale="Blues",
        title=title
    )

    show_chart(fig)


def create_excel_report(prediction_df, summary_df):

    output = io.BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        prediction_df.to_excel(
            writer,
            sheet_name="Predictions",
            index=False
        )

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

    output.seek(0)

    return output


def load_saved_model():

    if not os.path.exists(MODEL_PATH):
        return None

    try:
        return joblib.load(MODEL_PATH)

    except Exception as error:
        st.error(f"Could not load saved model: {error}")
        return None


def get_feature_importance(model_bundle):

    pipeline = model_bundle["model"]

    classifier = pipeline.named_steps["classifier"]

    feature_columns = model_bundle["feature_columns"]

    ordered_features = ["Time", "Amount"] + [
        feature for feature in feature_columns
        if feature not in ["Time", "Amount"]
    ]

    if hasattr(classifier, "feature_importances_"):

        importance = classifier.feature_importances_

    elif hasattr(classifier, "coef_"):

        importance = np.abs(classifier.coef_[0])

    else:
        return None

    if len(importance) != len(ordered_features):
        return None

    importance_df = pd.DataFrame({
        "Feature": ordered_features,
        "Importance": importance
    })

    return importance_df.sort_values(
        by="Importance",
        ascending=False
    )


# ============================================================
# MILESTONE 3 AND 5: DATA PREPROCESSING AND MODEL TRAINING
# ============================================================

@st.cache_resource(show_spinner="Training machine learning models...")

def train_models(df):

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # 60% training, 20% validation, 20% testing.

    X_train_validation, X_test, y_train_validation, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    X_train, X_validation, y_train, y_validation = (
        train_test_split(
            X_train_validation,
            y_train_validation,
            test_size=0.25,
            random_state=42,
            stratify=y_train_validation
        )
    )

    # Scale Time and Amount only.

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "scale",
                StandardScaler(),
                ["Time", "Amount"]
            )
        ],
        remainder="passthrough"
    )

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        )
    }

    trained_models = {}
    results = {}

    for name, classifier in models.items():

        pipeline = ImbPipeline(
            steps=[
                ("preprocessing", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("classifier", classifier)
            ]
        )

        # Train only on the training set.

        pipeline.fit(X_train, y_train)

        # Validation predictions.

        validation_probabilities = (
            pipeline.predict_proba(X_validation)[:, 1]
        )

        validation_predictions = (
            validation_probabilities >= 0.50
        ).astype(int)

        validation_metrics = calculate_metrics(
            y_validation,
            validation_predictions,
            validation_probabilities
        )

        trained_models[name] = pipeline

        results[name] = {
            "validation_metrics": validation_metrics,
            "validation_probabilities": validation_probabilities,
            "validation_predictions": validation_predictions
        }

    return {
        "trained_models": trained_models,
        "results": results,
        "X_validation": X_validation,
        "y_validation": y_validation,
        "X_test": X_test,
        "y_test": y_test,
        "feature_columns": list(X.columns),
        "train_fraud_count": int(y_train.sum()),
        "train_normal_count": int((y_train == 0).sum()),
        "validation_fraud_count": int(y_validation.sum()),
        "test_fraud_count": int(y_test.sum())
    }


# ============================================================
# LOAD DATASET
# ============================================================

if not os.path.exists(DATA_PATH):

    st.title("🛡️ FraudShield AI")

    st.warning(
        "Dataset not found. Please put creditcard.csv "
        "inside the data folder."
    )

    uploaded_dataset = st.file_uploader(
        "Upload creditcard.csv",
        type=["csv"]
    )

    if uploaded_dataset is not None:

        with open(DATA_PATH, "wb") as file:
            file.write(uploaded_dataset.getbuffer())

        st.cache_data.clear()

        st.success("Dataset uploaded successfully. Refresh the app.")

    st.stop()


try:

    df = load_data()

except Exception as error:

    st.error(f"Dataset loading failed: {error}")
    st.stop()


if "Class" not in df.columns:

    st.error("Dataset must contain a Class column.")
    st.stop()


if df["Class"].isnull().any():

    st.error("The Class column contains missing values.")
    st.stop()


if not set(df["Class"].unique()).issubset({0, 1}):

    st.error("Class must contain only 0 and 1.")
    st.stop()


feature_columns = [
    column for column in df.columns
    if column != "Class"
]


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div class="brand-mark">
        <strong>🛡️ FraudShield AI</strong>
        <span>Intelligent transaction monitoring</span>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Exploration",
        "Model Evaluation",
        "Transaction Prediction",
        "Reports & Explainability"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Project:** FraudShield AI")
st.sidebar.write("**Dataset:** Credit Card Fraud Detection")

if os.path.exists(MODEL_PATH):
    st.sidebar.success("Saved model available")
else:
    st.sidebar.warning("No saved model available")


# ============================================================
# MILESTONE 2: DASHBOARD AND DATASET OVERVIEW
# ============================================================

if page == "Dashboard":

    render_page_header(
        "FraudShield AI Dashboard",
        "An intelligent machine learning application that "
        "identifies potentially fraudulent credit card transactions.",
        "OVERVIEW"
    )

    total = len(df)

    fraud = int((df["Class"] == 1).sum())

    legitimate = int((df["Class"] == 0).sum())

    fraud_percentage = fraud / total * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total:,}")

    col2.metric("Fraud Transactions", f"{fraud:,}")

    col3.metric("Legitimate Transactions", f"{legitimate:,}")

    col4.metric("Fraud Percentage", f"{fraud_percentage:.3f}%")

    st.divider()

    st.subheader("Transaction Distribution")

    class_df = pd.DataFrame({
        "Transaction Type": ["Legitimate", "Fraud"],
        "Count": [legitimate, fraud]
    })

    fig = px.pie(
        class_df,
        names="Transaction Type",
        values="Count",
        hole=0.4,
        title="Legitimate vs Fraud Transactions"
    )

    show_chart(fig)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.write(f"**Rows:** {df.shape[0]:,}")
    col1.write(f"**Columns:** {df.shape[1]}")

    col2.write(f"**Missing values:** {df.isnull().sum().sum()}")
    col2.write(f"**Duplicate rows:** {df.duplicated().sum()}")

    st.caption(
        "Educational project only. A model prediction is not "
        "confirmation of actual financial fraud."
    )


# ============================================================
# MILESTONE 2 AND 4: DATA QUALITY AND EXPLORATORY DATA ANALYSIS
# ============================================================

elif page == "Data Exploration":

    render_page_header(
        "Data Exploration",
        "Explore data quality, transaction patterns, and the strongest signals in the dataset.",
        "DISCOVER THE DATA"
    )

    st.header("1. Data Quality Checks")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    col2.metric(
        "Duplicate Rows",
        int(df.duplicated().sum())
    )

    col3.metric(
        "Number of Features",
        len(feature_columns)
    )

    with st.expander("Missing values by column"):

        missing_df = df.isnull().sum().reset_index()

        missing_df.columns = ["Column", "Missing Values"]

        st.dataframe(
            missing_df,
            use_container_width=True
        )

    with st.expander("Statistical Summary"):

        st.dataframe(
            df.describe().T,
            use_container_width=True
        )

    st.divider()

    st.header("2. Class Distribution")

    class_counts = df["Class"].value_counts().reset_index()

    class_counts.columns = ["Class", "Count"]

    class_counts["Type"] = class_counts["Class"].map({
        0: "Legitimate",
        1: "Fraud"
    })

    fig = px.bar(
        class_counts,
        x="Type",
        y="Count",
        color="Type",
        title="Transaction Class Distribution"
    )

    show_chart(fig)

    st.divider()

    st.header("3. Transaction Amount Analysis")

    amount_fig = px.histogram(
        df,
        x="Amount",
        nbins=50,
        title="Transaction Amount Distribution"
    )

    show_chart(amount_fig)

    amount_box = px.box(
        df,
        x="Class",
        y="Amount",
        title="Transaction Amount by Class"
    )

    show_chart(amount_box)

    st.divider()

    st.header("4. Transaction Time Analysis")

    time_fig = px.histogram(
        df,
        x="Time",
        nbins=50,
        title="Transaction Time Distribution"
    )

    show_chart(time_fig)

    st.caption(
        "Time represents seconds elapsed since the first "
        "transaction in this dataset."
    )

    st.divider()

    st.header("5. Feature Correlation")

    correlation = df.corr(numeric_only=True)

    correlation_fig = px.imshow(
        correlation,
        title="Feature Correlation Heatmap",
        aspect="auto",
        color_continuous_scale="RdBu_r"
    )

    show_chart(correlation_fig)

    st.subheader("Top 10 Features Correlated with Class")

    top_features = (
        correlation["Class"]
        .drop("Class")
        .abs()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    top_features.columns = [
        "Feature",
        "Absolute Correlation"
    ]

    top_fig = px.bar(
        top_features,
        x="Absolute Correlation",
        y="Feature",
        orientation="h",
        title="Top 10 Correlated Features"
    )

    show_chart(top_fig)


# ============================================================
# MILESTONE 3, 5, 6 AND 7: MODEL TRAINING AND SAVING
# ============================================================

elif page == "Model Evaluation":

    render_page_header(
        "Model Training & Evaluation",
        "Train and compare three machine learning algorithms, "
        "tune the fraud threshold and save your final model.",
        "BUILD & VALIDATE"
    )

    st.info(
        "The dataset is divided into 60% training, 20% validation "
        "and 20% testing. SMOTE is applied only to the training data."
    )

    if st.button(
        "🚀 Train All Models",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Training all three models..."):

                training_results = train_models(df)

                st.session_state["training_results"] = training_results

                st.session_state.pop(
                    "final_model_bundle",
                    None
                )

            st.success("All models trained successfully!")

        except Exception as error:

            st.error(f"Training failed: {error}")
            st.stop()

    if "training_results" not in st.session_state:

        st.warning(
            "Click Train All Models to begin."
        )

        st.stop()

    training_results = st.session_state["training_results"]

    trained_models = training_results["trained_models"]

    results = training_results["results"]

    # --------------------------------------------------------
    # TRAINING DATA DISTRIBUTION
    # --------------------------------------------------------

    st.header("1. Training Data Distribution")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Fraud",
        training_results["train_fraud_count"]
    )

    col2.metric(
        "Training Legitimate",
        f'{training_results["train_normal_count"]:,}'
    )

    col3.metric(
        "Validation Fraud",
        training_results["validation_fraud_count"]
    )

    st.divider()

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    st.header("2. Model Performance Comparison")

    comparison_data = []

    for name, result in results.items():

        comparison_data.append({
            "Model": name,
            **result["validation_metrics"]
        })

    results_df = pd.DataFrame(comparison_data)

    st.dataframe(
        results_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "PR-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    comparison_fig = px.bar(
        results_df.melt(
            id_vars="Model",
            value_vars=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
                "PR-AUC"
            ],
            var_name="Metric",
            value_name="Score"
        ),
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Machine Learning Model Comparison"
    )

    show_chart(comparison_fig)

    best_model_name = results_df.sort_values(
        "PR-AUC",
        ascending=False
    ).iloc[0]["Model"]

    st.success(
        f"Highest validation PR-AUC: {best_model_name}"
    )

    st.divider()

    # --------------------------------------------------------
    # THRESHOLD TUNING
    # --------------------------------------------------------

    st.header("3. Threshold Tuning")

    selected_model_name = st.selectbox(
        "Select a model",
        list(trained_models.keys()),
        key="threshold_model"
    )

    threshold = st.slider(
        "Fraud Detection Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )

    selected_model = trained_models[selected_model_name]

    X_validation = training_results["X_validation"]

    y_validation = training_results["y_validation"]

    validation_probability = selected_model.predict_proba(
        X_validation
    )[:, 1]

    validation_prediction = (
        validation_probability >= threshold
    ).astype(int)

    tuned_metrics = calculate_metrics(
        y_validation,
        validation_prediction,
        validation_probability
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Precision",
        f'{tuned_metrics["Precision"]:.2%}'
    )

    col2.metric(
        "Recall",
        f'{tuned_metrics["Recall"]:.2%}'
    )

    col3.metric(
        "F1 Score",
        f'{tuned_metrics["F1 Score"]:.2%}'
    )

    col4.metric(
        "Accuracy",
        f'{tuned_metrics["Accuracy"]:.2%}'
    )

    st.write("**Validation Confusion Matrix**")

    show_confusion_matrix(
        y_validation,
        validation_prediction,
        "Validation Confusion Matrix"
    )

    st.info(
        "A lower threshold generally detects more fraud but can "
        "increase false alarms. A higher threshold can reduce "
        "false alarms but may miss more fraudulent transactions."
    )

    st.divider()

    # --------------------------------------------------------
    # ROC AND PRECISION-RECALL CURVES
    # --------------------------------------------------------

    st.header("4. ROC and Precision-Recall Curves")

    roc_fig = go.Figure()

    fpr, tpr, _ = roc_curve(
        y_validation,
        validation_probability
    )

    roc_fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=selected_model_name
        )
    )

    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(dash="dash")
        )
    )

    roc_fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    show_chart(roc_fig)

    precision_values, recall_values, _ = precision_recall_curve(
        y_validation,
        validation_probability
    )

    pr_fig = go.Figure()

    pr_fig.add_trace(
        go.Scatter(
            x=recall_values,
            y=precision_values,
            mode="lines",
            name=selected_model_name
        )
    )

    pr_fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision"
    )

    show_chart(pr_fig)

    st.divider()

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    st.header("5. Final Test Set Evaluation")

    X_test = training_results["X_test"]

    y_test = training_results["y_test"]

    test_probability = selected_model.predict_proba(
        X_test
    )[:, 1]

    test_prediction = (
        test_probability >= threshold
    ).astype(int)

    test_metrics = calculate_metrics(
        y_test,
        test_prediction,
        test_probability
    )

    st.dataframe(
        pd.DataFrame(
            [test_metrics],
            index=[selected_model_name]
        ).style.format("{:.4f}"),
        use_container_width=True
    )

    show_confusion_matrix(
        y_test,
        test_prediction,
        "Final Test Confusion Matrix"
    )

    st.divider()

    # --------------------------------------------------------
    # MILESTONE 7: SAVE FINAL MODEL
    # --------------------------------------------------------

    st.header("6. Save Final Model")

    st.write(
        "Save your selected trained model, preprocessing pipeline, "
        "threshold and feature names."
    )

    st.write("**Selected model:**", selected_model_name)

    st.write("**Selected threshold:**", threshold)

    if st.button(
        "💾 Save Final Model",
        type="primary",
        use_container_width=True
    ):

        try:

            os.makedirs(MODEL_DIR, exist_ok=True)

            final_model_bundle = {
                "model": selected_model,
                "model_name": selected_model_name,
                "threshold": float(threshold),
                "feature_columns": training_results["feature_columns"],
                "validation_metrics": tuned_metrics,
                "test_metrics": test_metrics
            }

            # Save to the exact absolute file path.
            joblib.dump(
                final_model_bundle,
                MODEL_PATH
            )

            # Verify that the file exists.
            if not os.path.isfile(MODEL_PATH):

                st.error("Model file was not created.")

            else:

                # Verify that the saved file can be loaded.
                loaded_bundle = joblib.load(MODEL_PATH)

                if loaded_bundle["model_name"] == selected_model_name:

                    st.session_state["final_model_bundle"] = loaded_bundle

                    st.success(
                        "Final model saved and verified successfully!"
                    )

                    st.write("**Saved location:**")

                    st.code(MODEL_PATH)

                    st.write(
                        "**File size:** "
                        f"{os.path.getsize(MODEL_PATH) / (1024 * 1024):.2f} MB"
                    )

                else:

                    st.error("Model verification failed.")

        except Exception as error:

            st.error(f"Model saving failed: {error}")

    if os.path.exists(MODEL_PATH):

        st.success("A saved model exists in the models folder.")

        st.code(MODEL_PATH)


# ============================================================
# MILESTONE 8: SINGLE AND BATCH TRANSACTION PREDICTION
# ============================================================

elif page == "Transaction Prediction":

    render_page_header(
        "Transaction Prediction",
        "Score a single transaction or analyze a batch with your saved fraud detection model.",
        "LIVE ANALYSIS"
    )

    model_bundle = load_saved_model()

    if model_bundle is None:

        st.warning(
            "No saved model found. Go to Model Evaluation, "
            "train the models and click Save Final Model."
        )

        st.stop()

    model = model_bundle["model"]

    threshold = model_bundle["threshold"]

    saved_features = model_bundle["feature_columns"]

    st.success(
        f"Loaded model: {model_bundle['model_name']}"
    )

    st.write(
        f"Fraud threshold: **{threshold:.2f}**"
    )

    st.divider()

    prediction_type = st.radio(
        "Select prediction type",
        [
            "Single Transaction",
            "Batch CSV Prediction"
        ],
        horizontal=True
    )

    # --------------------------------------------------------
    # SINGLE TRANSACTION PREDICTION
    # --------------------------------------------------------

    if prediction_type == "Single Transaction":

        st.header("Single Transaction Analysis")

        st.write(
            "Enter transaction feature values to predict "
            "whether the transaction is potentially fraudulent."
        )

        input_values = {}

        with st.form("single_prediction_form"):

            columns = st.columns(3)

            for index, feature in enumerate(saved_features):

                default_value = float(
                    df[feature].median()
                )

                with columns[index % 3]:

                    input_values[feature] = st.number_input(
                        feature,
                        value=default_value,
                        format="%.6f",
                        key=f"single_input_{feature}"
                    )

            submitted = st.form_submit_button(
                "Predict Transaction",
                use_container_width=True
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_values],
                columns=saved_features
            )

            try:

                probability = model.predict_proba(
                    input_df
                )[0][1]

                prediction = int(probability >= threshold)

                st.divider()

                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

                col2.metric(
                    "Decision Threshold",
                    f"{threshold * 100:.2f}%"
                )

                if prediction == 1:

                    st.error(
                        "⚠️ Potential Fraud Detected"
                    )

                    st.write(
                        "The model classified this transaction "
                        "as potentially fraudulent."
                    )

                else:

                    st.success(
                        "✅ Legitimate Transaction Prediction"
                    )

                    st.write(
                        "The model classified this transaction "
                        "as likely legitimate."
                    )

            except Exception as error:

                st.error(f"Prediction failed: {error}")

    # --------------------------------------------------------
    # BATCH CSV PREDICTION
    # --------------------------------------------------------

    else:

        st.header("Batch Transaction Analysis")

        st.write(
            "Upload a CSV containing the same feature columns "
            "as the training dataset. The Class column is optional."
        )

        uploaded_file = st.file_uploader(
            "Upload transaction CSV",
            type=["csv"],
            key="batch_upload"
        )

        if uploaded_file is not None:

            try:

                batch_df = pd.read_csv(uploaded_file)

                st.subheader("Uploaded Data Preview")

                st.dataframe(
                    batch_df.head(),
                    use_container_width=True
                )

                missing_columns = [
                    feature for feature in saved_features
                    if feature not in batch_df.columns
                ]

                if missing_columns:

                    st.error(
                        "Missing columns: "
                        + ", ".join(missing_columns)
                    )

                elif batch_df.empty:

                    st.error("The uploaded CSV is empty.")

                else:

                    prediction_input = batch_df[
                        saved_features
                    ].copy()

                    if prediction_input.isnull().any().any():

                        st.error(
                            "The CSV contains missing feature values."
                        )

                    else:

                        try:

                            prediction_input = (
                                prediction_input.astype(float)
                            )

                        except ValueError:

                            st.error(
                                "All feature columns must contain numeric values."
                            )

                            st.stop()

                        if not np.isfinite(
                            prediction_input.to_numpy()
                        ).all():

                            st.error(
                                "The CSV contains infinite or invalid numeric values."
                            )

                        else:

                            if st.button(
                                "Analyze Transactions",
                                type="primary"
                            ):

                                probabilities = model.predict_proba(
                                    prediction_input
                                )[:, 1]

                                predictions = (
                                    probabilities >= threshold
                                ).astype(int)

                                report_df = batch_df.copy()

                                report_df["Fraud Probability"] = probabilities

                                report_df["Prediction"] = predictions

                                report_df["Prediction Label"] = (
                                    report_df["Prediction"].map({
                                        0: "Legitimate",
                                        1: "Potential Fraud"
                                    })
                                )

                                st.session_state["batch_report"] = report_df

            except Exception as error:

                st.error(f"Batch prediction failed: {error}")

        if "batch_report" in st.session_state:

            report_df = st.session_state["batch_report"]

            st.divider()

            st.subheader("Batch Prediction Results")

            fraud_count = int(
                (report_df["Prediction"] == 1).sum()
            )

            legitimate_count = int(
                (report_df["Prediction"] == 0).sum()
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                len(report_df)
            )

            col2.metric(
                "Potential Fraud",
                fraud_count
            )

            col3.metric(
                "Legitimate",
                legitimate_count
            )

            st.dataframe(
                report_df,
                use_container_width=True
            )

            batch_fig = px.pie(
                names=["Legitimate", "Potential Fraud"],
                values=[legitimate_count, fraud_count],
                title="Batch Prediction Distribution",
                hole=0.4
            )

            show_chart(batch_fig)

            csv_data = report_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download CSV Report",
                data=csv_data,
                file_name="fraudshield_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

            summary_df = pd.DataFrame({
                "Metric": [
                    "Total Transactions",
                    "Potential Fraud",
                    "Legitimate",
                    "Fraud Percentage"
                ],
                "Value": [
                    len(report_df),
                    fraud_count,
                    legitimate_count,
                    f"{fraud_count / len(report_df) * 100:.2f}%"
                ]
            })

            excel_data = create_excel_report(
                report_df,
                summary_df
            )

            st.download_button(
                "⬇️ Download Excel Report",
                data=excel_data,
                file_name="fraudshield_predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )


# ============================================================
# MILESTONE 9: REPORTS AND EXPLAINABILITY
# ============================================================

elif page == "Reports & Explainability":

    render_page_header(
        "Reports & Explainability",
        "Review the selected model, understand its strongest features, and export useful reports.",
        "MODEL INSIGHTS"
    )

    model_bundle = load_saved_model()

    if model_bundle is None:

        st.warning(
            "No saved model found. Save your final model first."
        )

        st.stop()

    st.header("1. Saved Model Information")

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Model",
        model_bundle["model_name"]
    )

    col2.metric(
        "Fraud Threshold",
        f'{model_bundle["threshold"]:.2f}'
    )

    st.write("**Saved Model Location:**")

    st.code(MODEL_PATH)

    st.write(
        "**File Size:** "
        f"{os.path.getsize(MODEL_PATH) / (1024 * 1024):.2f} MB"
    )

    st.divider()

    # --------------------------------------------------------
    # MODEL PERFORMANCE REPORT
    # --------------------------------------------------------

    st.header("2. Model Performance Report")

    if "test_metrics" in model_bundle:

        metrics_df = pd.DataFrame(
            [model_bundle["test_metrics"]],
            index=[model_bundle["model_name"]]
        )

        st.dataframe(
            metrics_df.style.format("{:.4f}"),
            use_container_width=True
        )

        metrics_csv = metrics_df.to_csv().encode("utf-8")

        st.download_button(
            "⬇️ Download Performance Report",
            data=metrics_csv,
            file_name="fraudshield_performance.csv",
            mime="text/csv"
        )

    st.divider()

    # --------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    st.header("3. Feature Importance")

    importance_df = get_feature_importance(
        model_bundle
    )

    if importance_df is not None:

        st.write(
            "Feature importance shows which input features "
            "have the greatest influence according to the "
            "selected model's importance measure."
        )

        importance_fig = px.bar(
            importance_df.head(15).sort_values(
                "Importance",
                ascending=True
            ),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Important Features"
        )

        show_chart(importance_fig)

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        importance_csv = importance_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Feature Importance",
            data=importance_csv,
            file_name="fraudshield_feature_importance.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Feature importance is not available for this model."
        )

    st.divider()

    # --------------------------------------------------------
    # RELOAD MODEL
    # --------------------------------------------------------

    st.header("4. Reload Saved Model")

    if st.button(
        "Reload Model",
        use_container_width=True
    ):

        try:

            reloaded_bundle = joblib.load(MODEL_PATH)

            st.session_state["final_model_bundle"] = reloaded_bundle

            st.success(
                f"Successfully loaded {reloaded_bundle['model_name']}."
            )

        except Exception as error:

            st.error(f"Model reload failed: {error}")

    st.divider()

    st.header("5. Project File Locations")

    st.write("**Dataset:**")
    st.code(DATA_PATH)

    st.write("**Model:**")
    st.code(MODEL_PATH)

    st.write("**Reports:**")
    st.code(REPORT_DIR)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "FraudShield AI | Machine Learning Portfolio Project | "
    "Educational use only. Predictions do not confirm fraud."
)
