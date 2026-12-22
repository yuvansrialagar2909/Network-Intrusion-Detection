
import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

# Page configuration
st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)
st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #F4F7FC;
    color: #263445;
}

/* All Text */
.stApp p,
.stApp label,
.stApp span,
.stApp li {
    color: #263445;
}

/* Main Title */
h1 {
    color: #173B67 !important;
    text-align: center;
    font-weight: bold;
}

/* Subheadings */
h2, h3 {
    color: #24527A !important;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE5F0;
}

/* Metric Values */
[data-testid="stMetricValue"] {
    color: #173B67 !important;
}

/* Buttons */
.stButton > button {
    background-color: #24527A !important;
    color: white !important;
    border-radius: 8px;
    border: none;
    padding: 8px 20px;
}

.stButton > button p {
    color: white !important;
}

.stButton > button:hover {
    background-color: #173B67 !important;
    color: white !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E7EEF7;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li {
    color: #263445 !important;
}

</style>
""", unsafe_allow_html=True)

st.title("🛡️ Network Intrusion Detection System")
# Sidebar
st.sidebar.title("Project Information")

st.sidebar.write("**Project:** Network Intrusion Detection")

st.sidebar.write("**Dataset:** UNSW-NB15")

st.sidebar.write("**Algorithms Used:**")
st.sidebar.write("- Logistic Regression")
st.sidebar.write("- Decision Tree")
st.sidebar.write("- Random Forest")
st.sidebar.write("- KNN")
st.sidebar.write("- SVM")

st.sidebar.write("**Technologies:**")
st.sidebar.write("- Python")
st.sidebar.write("- Scikit-learn")
st.sidebar.write("- Streamlit")
st.sidebar.write("- Pandas")

st.write("Detect whether network traffic is Normal or an Attack.")


# Load preprocessing objects
@st.cache_resource
def load_preprocessor():
    return joblib.load("preprocessor.pkl")


@st.cache_data
def load_reference_data():
    data = pd.read_csv("dataset/UNSW_NB15_training-set.csv")
    return data.drop(["id", "attack_cat", "label"], axis=1)


@st.cache_data
def load_test_data():
    return pd.read_csv("dataset/UNSW_NB15_testing-set.csv")


preprocessor = load_preprocessor()
reference_data = load_reference_data()
test_data = load_test_data()


# Dataset Dashboard
total_records = len(test_data)

normal_records = len(test_data[test_data["label"] == 0])

attack_records = len(test_data[test_data["label"] == 1])

st.subheader("📊 Dataset Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", total_records)
col2.metric("Normal Traffic", normal_records)
col3.metric("Attack Traffic", attack_records)


# Available ML Models
models = {
    "Logistic Regression": "logistic_model.pkl",
    "Decision Tree": "decision_tree_model.pkl",
    "Random Forest": "random_forest_model.pkl",
    "KNN": "knn_model.pkl",
    "SVM": "svm_model.pkl"
}


# Calculate model accuracy
@st.cache_data
def get_accuracy(model_name):

    X_test = joblib.load("X_test.pkl")
    y_test = joblib.load("y_test.pkl")

    model = joblib.load(models[model_name])

    # KNN uses 5000 records
    if model_name == "KNN":
        X_test = X_test[:5000]
        y_test = y_test[:5000]

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    return accuracy * 100


# Model Selection
selected_model = st.selectbox(
    "Select Machine Learning Algorithm",
    list(models.keys()),
    index=2
)

accuracy = get_accuracy(selected_model)

st.metric(
    "Selected Model Accuracy",
    f"{accuracy:.2f}%"
)
# Model Performance Comparison
st.subheader("📊 Model Performance Comparison")

model_names = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "SVM"
]

accuracies = []

for model_name in model_names:
    acc = get_accuracy(model_name)
    accuracies.append(acc)

comparison_data = pd.DataFrame({
    "Model": model_names,
    "Accuracy": accuracies
})

st.bar_chart(
    comparison_data.set_index("Model")
)
st.subheader("Confusion Matrix - Random Forest")

X_test = joblib.load("X_test.pkl")
y_test = joblib.load("y_test.pkl")

rf_model = joblib.load("random_forest_model.pkl")

y_pred = rf_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

st.write("0 = Normal Traffic | 1 = Attack Traffic")

st.write(pd.DataFrame(
    cm,
    index=["Actual Normal", "Actual Attack"],
    columns=["Predicted Normal", "Predicted Attack"]
))


# Manual Prediction
st.subheader("📝 Manual Network Traffic Prediction")

st.write("Enter network traffic details to detect an attack.")

categorical_columns = ["proto", "service", "state"]

numerical_columns = [
    col for col in reference_data.columns
    if col not in categorical_columns
]

user_data = {}

with st.form("prediction_form"):

    st.write("### Numerical Features")

    columns = st.columns(3)

    for i, col in enumerate(numerical_columns):

        default_value = float(reference_data[col].median())

        with columns[i % 3]:

            user_data[col] = st.number_input(
                col,
                value=default_value,
                key=col
            )

    st.write("### Categorical Features")

    columns = st.columns(3)

    for i, col in enumerate(categorical_columns):

        options = sorted(
            reference_data[col].astype(str).unique()
        )

        with columns[i % 3]:

            user_data[col] = st.selectbox(
                col,
                options,
                key=col
            )

    submitted = st.form_submit_button("Predict Traffic")


if submitted:

    input_df = pd.DataFrame([user_data])

    input_df = input_df[reference_data.columns]

    processed_input = preprocessor.transform(input_df)

    model = joblib.load(models[selected_model])

    prediction = model.predict(processed_input)[0]

    st.subheader("Manual Prediction Result")

    if prediction == 1:
        st.error("⚠️ Attack Detected!")
        st.write("The network traffic is classified as malicious.")

    else:
        st.success("✅ Normal Traffic")
        st.write("The network traffic is classified as normal.")


# Automatic Dataset Testing
st.divider()

st.header("🔍 Automatic Network Traffic Detection")

st.write(
    "Select a network traffic record to automatically detect "
    "whether it is Normal or an Attack."
)

row_index = st.number_input(
    "Enter Test Record Number",
    min_value=0,
    max_value=len(test_data) - 1,
    value=0,
    step=1
)

# Get selected record
selected_record = test_data.iloc[int(row_index)]

st.write(
    "Actual Traffic Category:",
    selected_record["attack_cat"]
)


# Test selected record
if st.button("Test Real Network Traffic"):

    input_data = selected_record.drop(
        ["id", "attack_cat", "label"]
    )

    input_df = pd.DataFrame([input_data])

    processed_input = preprocessor.transform(input_df)

    model = joblib.load(models[selected_model])

    prediction = model.predict(processed_input)[0]

    actual = selected_record["label"]

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Actual Result",
            "Attack" if actual == 1 else "Normal"
        )

    with col2:

        st.metric(
            "Predicted Result",
            "Attack Detected" if prediction == 1
            else "Normal Traffic"
        )

    if prediction == actual:

        st.success("✅ Correct Prediction!")

    else:

        st.error("❌ Incorrect Prediction!")

st.divider()

st.subheader("📌 About Project")

st.write("""
Network Intrusion Detection System is a Machine Learning-based
project that identifies normal network traffic and potential
cyber attacks.

Our system uses the UNSW-NB15 dataset to train and evaluate
different Machine Learning algorithms.

It helps detect suspicious network activities and supports
basic network security monitoring.
""")

st.subheader("⚙️ How It Works")

st.write("""
1. Load network traffic dataset.
2. Preprocess the data.
3. Train Machine Learning models.
4. Predict whether traffic is Normal or Attack.
5. Evaluate model performance.
""")
