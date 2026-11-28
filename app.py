
import streamlit as st
import pandas as pd
import joblib

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="StayGuard | Hotel Booking",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("Hotelmodel.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load Hotelmodel.pkl: {e}")
    st.stop()


# =====================================================
# 3. COLOR PALETTE AND CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #F8F5EC;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #183D35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] hr {
    border-color: #617A6B;
}

/* Header */
.stayguard-header {
    background: linear-gradient(120deg, #183D35, #386B52);
    padding: 38px 35px;
    border-radius: 16px;
    margin-bottom: 32px;
    box-shadow: 0 5px 16px rgba(24,61,53,0.12);
}

.stayguard-header h1 {
    color: #FFFFFF;
    font-size: 31px;
    font-weight: 750;
    margin: 0 0 12px 0;
}

.stayguard-header p {
    color: #E8EFE4;
    font-size: 15px;
    margin: 0;
}

/* Section heading */
.section-heading {
    color: #234E3D;
    font-size: 23px;
    font-weight: 700;
}

/* Form container */
div[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 26px;
    border: 1px solid #E8E1D1;
    border-radius: 16px;
}

/* Form headings */
div[data-testid="stForm"] h2 {
    color: #234E3D;
}

div[data-testid="stForm"] h3 {
    color: #386B52;
}

/* Input labels */
.stNumberInput label,
.stSelectbox label {
    color: #315344;
    font-weight: 500;
}

/* Input styling */
.stNumberInput input {
    background-color: #FFFEFA;
}

/* Buttons */
div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background-color: #386B52;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-weight: 700;
}

/* Button hover */
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #234E3D;
    color: #FFFFFF;
    border: none;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E8E1D1;
}

[data-testid="stMetricValue"] {
    color: #386B52;
}

/* Result card */
.result-card {
    background: #E8F1E8;
    border-left: 5px solid #386B52;
    padding: 22px;
    border-radius: 12px;
    margin: 15px 0;
}

.result-card h3 {
    color: #234E3D;
    margin-top: 0;
}

.result-card p {
    color: #315344;
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 0;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🏨 StayGuard")

    st.markdown(
        "HOTEL BOOKING INTELLIGENCE PLATFORM"
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Navigation",
        [
            "Hotel Booking Prediction",
            "Model Overview"
        ],
        format_func=lambda x: (
            "🏨 " + x if x == "Hotel Booking Prediction"
            else "📊 " + x
        ),
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Model Information")

    st.caption("Model: Logistic Regression")
    st.caption("Task: Classification")
    st.caption("Target: Booking Status")
    st.caption("Features: 12")
    st.caption("Version: 1.0")

    st.divider()

    st.markdown("### Platform")

    st.caption("Machine Learning")
    st.caption("Python & Streamlit")

    st.divider()

    st.caption("© 2026 StayGuard")


# =====================================================
# 5. MAIN HEADER - HTML RENDERING FIX
# =====================================================

st.html("""
<div class="stayguard-header">
    <h1>Hotel Booking Prediction Dashboard</h1>
    <p>
        Predict hotel booking outcomes using customer
        information and reservation details.
    </p>
</div>
""")


# =====================================================
# 6. HOTEL BOOKING PREDICTION PAGE
# =====================================================

if page == "Hotel Booking Prediction":

    st.markdown(
        '<div class="section-heading">'
        'Enter Booking Information'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Enter the customer's booking details below "
        "and click Predict Booking Status."
    )

    st.write("")

    # -------------------------------------------------
    # BOOKING FORM
    # -------------------------------------------------

    with st.form("hotel_booking_form"):

        st.markdown("## 🏨 Booking Details")

        col1, col2, col3 = st.columns(3)

        # COLUMN 1 - RESERVATION DETAILS

        with col1:

            st.markdown("### Reservation Details")

            lead_time = st.number_input(
                "Lead Time (Days)",
                min_value=0,
                value=30
            )

            weekend_nights = st.number_input(
                "Weekend Nights",
                min_value=0,
                value=1
            )

            week_nights = st.number_input(
                "Week Nights",
                min_value=0,
                value=2
            )

            adults = st.number_input(
                "Number of Adults",
                min_value=0,
                value=2
            )

        # COLUMN 2 - CUSTOMER INFORMATION

        with col2:

            st.markdown("### Customer Information")

            children = st.number_input(
                "Number of Children",
                min_value=0,
                value=0
            )

            previous_cancellations = st.number_input(
                "Previous Cancellations",
                min_value=0,
                value=0
            )

            customer_type = st.selectbox(
                "Customer Type",
                [
                    "Contract",
                    "Group",
                    "Transient",
                    "Transient-Party"
                ]
            )

            market_segment = st.selectbox(
                "Market Segment",
                [
                    "Aviation",
                    "Complementary",
                    "Corporate",
                    "Direct",
                    "Groups",
                    "Offline TA/TO",
                    "Online TA",
                    "Undefined"
                ]
            )

        # COLUMN 3 - HOTEL INFORMATION

        with col3:

            st.markdown("### Hotel Information")

            hotel = st.selectbox(
                "Hotel Type",
                [
                    "City Hotel",
                    "Resort Hotel"
                ]
            )

            meal = st.selectbox(
                "Meal Plan",
                [
                    "BB",
                    "FB",
                    "HB",
                    "SC",
                    "Undefined"
                ]
            )

            deposit_type = st.selectbox(
                "Deposit Type",
                [
                    "No Deposit",
                    "Non Refund",
                    "Refundable"
                ]
            )

            adr = st.number_input(
                "Average Daily Rate (ADR)",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Booking Status",
            use_container_width=True
        )

    # -------------------------------------------------
    # PREDICTION
    # -------------------------------------------------

    if submitted:

        input_data = pd.DataFrame([{

            "lead_time": lead_time,

            "stays_in_weekend_nights": weekend_nights,

            "stays_in_week_nights": week_nights,

            "adults": adults,

            "children": children,

            "previous_cancellations": previous_cancellations,

            "adr": adr,

            "hotel": hotel,

            "meal": meal,

            "market_segment": market_segment,

            "deposit_type": deposit_type,

            "customer_type": customer_type

        }])

        try:

            prediction = model.predict(input_data)[0]

            st.write("")

            st.markdown("## 📌 Prediction Result")

            # Standard Hotel Booking Demand dataset:
            # is_canceled = 0 means Not Canceled
            # is_canceled = 1 means Canceled

            if prediction == 0:

                st.html("""
                <div class="result-card">
                    <h3>✅ Booking Not Canceled</h3>
                    <p>The model predicts that this booking
                    will not be canceled.</p>
                </div>
                """)

            elif prediction == 1:

                st.html("""
                <div class="result-card">
                    <h3>⚠️ Booking Canceled</h3>
                    <p>The model predicts that this booking
                    may be canceled.</p>
                </div>
                """)

            else:

                st.info(
                    f"Predicted Booking Class: {prediction}"
                )

            # -------------------------------------------------
            # PREDICTION CONFIDENCE
            # -------------------------------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                classes = list(model.classes_)

                predicted_index = classes.index(prediction)

                confidence = probabilities[predicted_index] * 100

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

            # -------------------------------------------------
            # BOOKING SUMMARY
            # -------------------------------------------------

            st.write("")

            st.markdown("### Booking Summary")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Stay Nights",
                weekend_nights + week_nights
            )

            c2.metric(
                "Total Guests",
                adults + children
            )

            c3.metric(
                "Average Daily Rate",
                f"{adr:.2f}"
            )

            # -------------------------------------------------
            # ONLY ONE CHART
            # -------------------------------------------------

            st.write("")

            st.markdown("### 📊 Stay Duration Analysis")

            chart_data = pd.DataFrame({

                "Stay Type": [
                    "Weekend Nights",
                    "Week Nights"
                ],

                "Number of Nights": [
                    weekend_nights,
                    week_nights
                ]

            })

            st.bar_chart(
                chart_data.set_index("Stay Type"),
                horizontal=True,
                color="#386B52"
            )

        except Exception as e:

            st.error(
                f"Prediction Error: {e}"
            )


# =====================================================
# 7. MODEL OVERVIEW PAGE
# =====================================================

elif page == "Model Overview":

    st.markdown(
        '<div class="section-heading">Model Overview</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Explore the machine learning model used "
        "for hotel booking prediction."
    )

    st.write("")

    # MODEL METRICS

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Algorithm",
        "Logistic Regression"
    )

    col2.metric(
        "Input Features",
        "12"
    )

    col3.metric(
        "Task",
        "Classification"
    )

    st.write("")

    # ABOUT PROJECT

    st.markdown("### About StayGuard")

    st.write("""
    StayGuard is a Hotel Booking Prediction System
    developed using Machine Learning.

    The system analyzes hotel reservation details,
    customer information and booking patterns to
    predict whether a hotel booking will be canceled.
    """)

    # FEATURE INFORMATION

    st.markdown("### Features Used")

    feature_data = pd.DataFrame({

        "Feature Category": [
            "Numerical Features",
            "Categorical Features"
        ],

        "Number of Features": [
            7,
            5
        ]

    })

    st.bar_chart(
        feature_data.set_index("Feature Category"),
        color="#386B52"
    )

    # TECHNOLOGIES

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Logistic Regression
    - Streamlit
    """)

    st.info(
        "The model includes numerical preprocessing, "
        "categorical encoding and Logistic Regression."
    )


# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center style='color:#668075;'>"
    "StayGuard | Hotel Booking Intelligence Platform"
    "</center>",
    unsafe_allow_html=True
)
