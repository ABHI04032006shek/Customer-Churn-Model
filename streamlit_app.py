
# import streamlit as st
# import requests
# import pandas as pd

# # =====================================
# # CONFIGURATION
# # =====================================

# API_URL = "http://127.0.0.1:8000"

# st.set_page_config(
#     page_title="Customer Churn AI",
#     page_icon="📊",
#     layout="wide"
# )

# # =====================================
# # CUSTOM CSS
# # =====================================

# st.markdown("""
# <style>
# .stApp {
#     background: #0e1117;
#     color: white;
# }
# .main-title {
#     font-size: 38px;
#     font-weight: 800;
#     color: #60a5fa;
# }
# .subtitle {
#     color: #a1a1aa;
#     font-size: 16px;
# }
# .result-card {
#     background: #1e293b;
#     padding: 22px;
#     border-radius: 14px;
#     text-align: center;
# }
# .metric-value {
#     font-size: 32px;
#     font-weight: bold;
#     color: #60a5fa;
# }
# </style>
# """, unsafe_allow_html=True)


# # =====================================
# # HEADER
# # =====================================

# st.markdown(
#     '<div class="main-title">Customer Churn Intelligence</div>',
#     unsafe_allow_html=True
# )

# st.markdown(
#     '<div class="subtitle">AI-powered customer retention and churn prediction</div>',
#     unsafe_allow_html=True
# )

# st.divider()


# # =====================================
# # API CONNECTION
# # =====================================

# def check_api():

#     try:
#         response = requests.get(
#             f"{API_URL}/health",
#             timeout=5
#         )

#         response.raise_for_status()
#         return response.json()

#     except requests.RequestException:
#         return None


# health = check_api()

# col1, col2 = st.columns(2)

# with col1:

#     if health is not None:
#         if health.get("model_loaded"):
#             st.success("API Connected | Model Loaded")
#         else:
#             st.warning("API Connected | Model Not Loaded")
#     else:
#         st.error("API Disconnected")


# with col2:

#     if health is not None:
#         st.caption("Backend: FastAPI | Port: 8000")
#     else:
#         st.caption("Start the FastAPI server first.")

# st.divider()


# # =====================================
# # CUSTOMER INPUT FORM
# # =====================================

# st.subheader("Customer Information")

# with st.form("customer_form"):

#     col1, col2 = st.columns(2)

#     with col1:

#         age = st.number_input(
#             "Age",
#             min_value=18,
#             max_value=100,
#             value=35
#         )

#         gender = st.text_input(
#             "Gender",
#             value="Male"
#         )

#         tenure = st.number_input(
#             "Tenure",
#             min_value=0,
#             value=12
#         )

#         usage = st.number_input(
#             "Usage Frequency",
#             min_value=0,
#             value=15
#         )

#         support_calls = st.number_input(
#             "Support Calls",
#             min_value=0,
#             value=3
#         )

#     with col2:

#         payment_delay = st.number_input(
#             "Payment Delay",
#             min_value=0,
#             value=5
#         )

#         subscription = st.text_input(
#             "Subscription Type",
#             value="Premium"
#         )

#         contract = st.text_input(
#             "Contract Length",
#             value="Annual"
#         )

#         total_spend = st.number_input(
#             "Total Spend",
#             min_value=0.0,
#             value=1200.0
#         )

#         last_interaction = st.number_input(
#             "Last Interaction",
#             min_value=0,
#             value=10
#         )

#     submitted = st.form_submit_button(
#         "Predict Customer Churn",
#         use_container_width=True
#     )


# # =====================================
# # PREDICTION
# # =====================================

# if submitted:

#     customer_data = {
#         "features": {
#             "Age": age,
#             "Gender": gender,
#             "Tenure": tenure,
#             "Usage Frequency": usage,
#             "Support Calls": support_calls,
#             "Payment Delay": payment_delay,
#             "Subscription Type": subscription,
#             "Contract Length": contract,
#             "Total Spend": total_spend,
#             "Last Interaction": last_interaction
#         }
#     }

#     try:

#         with st.spinner("Analyzing customer data..."):

#             response = requests.post(
#                 f"{API_URL}/predict",
#                 json=customer_data,
#                 timeout=30
#             )

#         if response.status_code == 200:

#             result = response.json()

#             prediction = result["prediction"]
#             probability = result["churn_probability"]

#             st.divider()
#             st.subheader("Prediction Results")

#             col1, col2 = st.columns(2)

#             with col1:

#                 if prediction == 1:
#                     st.error("Customer Likely to Churn")
#                 else:
#                     st.success("Customer Likely to Stay")

#             with col2:

#                 st.metric(
#                     "Churn Probability",
#                     f"{probability:.2%}"
#                 )

#             st.progress(
#                 min(max(probability, 0.0), 1.0)
#             )

#             st.markdown("### Customer Analysis")

#             st.write(
#                 "Prediction:",
#                 result["churn_status"]
#             )

#             st.write(
#                 "Churn Probability:",
#                 f"{probability:.4f}"
#             )

#             st.write(
#                 "Retention Probability:",
#                 f"{1 - probability:.4f}"
#             )

#             if prediction == 1:
#                 st.warning(
#                     "Consider offering a retention incentive "
#                     "or contacting this customer."
#                 )
#             else:
#                 st.info(
#                     "The customer is currently predicted "
#                     "to remain active."
#                 )

#         else:

#             st.error(
#                 f"API Error {response.status_code}: "
#                 f"{response.text}"
#             )

#     except requests.RequestException as e:

#         st.error(f"Could not connect to FastAPI: {e}")


# # =====================================
# # FOOTER
# # =====================================

# st.divider()

# st.caption(
#     "Customer Churn Intelligence | "
#     "Powered by Streamlit, FastAPI and MLflow"
# )

# =====================================
# CUSTOM CSS - WHITE & LIGHT BLUE THEME
# =====================================


import streamlit as st
import requests
import pandas as pd

# =====================================
# 1. CONFIGURATION
# =====================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Customer Churn AI",
    page_icon="📊",
    layout="wide"
)


# =====================================
# 2. CUSTOM CSS - WHITE & LIGHT BLUE
# =====================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #FFFFFF;
    color: #111827;
}

/* Main layout */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Global text */
.stApp p,
.stApp label,
.stApp span,
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #111827;
}

/* Header */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #123B70;
    letter-spacing: -1px;
}

.subtitle {
    color: #52677F;
    font-size: 16px;
    margin-top: 5px;
}

/* Section headings */
.stApp h2,
.stApp h3 {
    color: #123B70;
    font-weight: 700;
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    background-color: #EFF7FF !important;
    color: #111827 !important;
    border: 1px solid #B7D7F7 !important;
    border-radius: 9px !important;
}

/* Input focus */
.stTextInput input:focus,
.stNumberInput input:focus {
    border: 1px solid #318CE7 !important;
    box-shadow: 0 0 0 2px #DBEEFF !important;
}

/* Input labels */
.stTextInput label,
.stNumberInput label {
    color: #17365D !important;
    font-weight: 600;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #318CE7 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 12px !important;
    transition: 0.2s ease;
}

/* Button hover */
.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #176CC0 !important;
    transform: translateY(-2px);
}

/* Form container */
[data-testid="stForm"] {
    background-color: #F0F7FF;
    border: 1px solid #C5E0FA;
    border-radius: 15px;
    padding: 22px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #E5F2FF;
    border: 1px solid #C1DFFA;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #31577E !important;
}

[data-testid="stMetricValue"] {
    color: #123B70 !important;
    font-weight: 800;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #318CE7 !important;
}

/* Alerts */
.stAlert {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #D5E8FA !important;
}

/* Result card */
.result-card {
    background-color: #E5F2FF;
    border: 1px solid #C1DFFA;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
}

.metric-value {
    font-size: 32px;
    font-weight: bold;
    color: #123B70;
}

/* Footer */
.footer {
    background-color: #E5F2FF;
    color: #17365D;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. HEADER
# =====================================

st.markdown(
    '<div class="main-title">📊 Customer Churn Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered customer retention and churn prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================
# 4. API CONNECTION
# =====================================

def check_api():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        return None


health = check_api()

col1, col2 = st.columns(2)

with col1:

    if health is not None:

        if health.get("model_loaded"):

            st.success("API Connected | Model Loaded")

        else:

            st.warning("API Connected | Model Not Loaded")

    else:

        st.error("API Disconnected")


with col2:

    if health is not None:

        st.caption("Backend: FastAPI | Port: 8000")

    else:

        st.caption("Start the FastAPI server first.")


st.divider()


# =====================================
# 5. CUSTOMER INPUT FORM
# =====================================

st.subheader("👥 Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35
        )

        gender = st.text_input(
            "Gender",
            value="Male"
        )

        tenure = st.number_input(
            "Tenure",
            min_value=0,
            value=12
        )

        usage = st.number_input(
            "Usage Frequency",
            min_value=0,
            value=15
        )

        support_calls = st.number_input(
            "Support Calls",
            min_value=0,
            value=3
        )

    with col2:

        payment_delay = st.number_input(
            "Payment Delay",
            min_value=0,
            value=5
        )

        subscription = st.text_input(
            "Subscription Type",
            value="Premium"
        )

        contract = st.text_input(
            "Contract Length",
            value="Annual"
        )

        total_spend = st.number_input(
            "Total Spend",
            min_value=0.0,
            value=1200.0
        )

        last_interaction = st.number_input(
            "Last Interaction",
            min_value=0,
            value=10
        )

    submitted = st.form_submit_button(
        "✨ Predict Customer Churn",
        use_container_width=True
    )


# =====================================
# 6. PREDICTION
# =====================================

if submitted:

    customer_data = {

        "features": {

            "Age": age,
            "Gender": gender,
            "Tenure": tenure,
            "Usage Frequency": usage,
            "Support Calls": support_calls,
            "Payment Delay": payment_delay,
            "Subscription Type": subscription,
            "Contract Length": contract,
            "Total Spend": total_spend,
            "Last Interaction": last_interaction

        }

    }

    try:

        with st.spinner("Analyzing customer data..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=30
            )

        if response.status_code == 200:

            result = response.json()

            prediction = result["prediction"]

            probability = result["churn_probability"]

            st.divider()

            st.subheader("📈 Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 1:

                    st.error(
                        "⚠️ Customer Likely to Churn"
                    )

                else:

                    st.success(
                        "✅ Customer Likely to Stay"
                    )

            with col2:

                st.metric(
                    "Churn Probability",
                    f"{probability:.2%}"
                )

            # Probability progress bar
            st.progress(
                min(max(probability, 0.0), 1.0)
            )

            # Customer analysis
            st.markdown("### 💡 Customer Analysis")

            col1, col2 = st.columns(2)

            with col1:

                st.write(
                    "**Prediction:**",
                    result["churn_status"]
                )

                st.write(
                    "**Churn Probability:**",
                    f"{probability:.4f}"
                )

                st.write(
                    "**Retention Probability:**",
                    f"{1 - probability:.4f}"
                )

            with col2:

                if prediction == 1:

                    st.warning(
                        "Consider offering a retention "
                        "incentive or contacting this customer."
                    )

                else:

                    st.info(
                        "The customer is currently predicted "
                        "to remain active."
                    )

        else:

            st.error(
                f"API Error {response.status_code}: "
                f"{response.text}"
            )

    except requests.RequestException as e:

        st.error(
            f"Could not connect to FastAPI: {e}"
        )


# =====================================
# 7. FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <div class="footer">
        ❤️ Customer Churn Intelligence |
        Powered by Streamlit, FastAPI and MLflow
    </div>
    """,
    unsafe_allow_html=True
)
