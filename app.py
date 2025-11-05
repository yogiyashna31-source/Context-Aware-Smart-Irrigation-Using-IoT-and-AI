import pickle
import numpy as np
import pandas as pd
import streamlit as st
import google.generativeai as genai
from datetime import datetime

# ============================
# 🌱 PAGE CONFIG
# ============================
st.set_page_config(
    page_title="Smart Agriculture Irrigation System",
    page_icon="💧",
    layout="wide",
)

# ============================
# 🎨 CUSTOM CSS
# ============================
st.markdown("""
<style>
    body {
        background-color: #F9FFF8;
    }
    .main-header {
        font-size: 3rem;
        color: #1E5631;
        text-align: center;
        margin-bottom: 1rem;
        animation: fadeInDown 1.2s ease-in-out;
    }
    @keyframes fadeInDown {
        from {opacity: 0; transform: translateY(-30px);}
        to {opacity: 1; transform: translateY(0);}
    }
    .section {
        background-color: #FFFFFF;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        margin-bottom: 25px;
    }
    .prediction-card {
        padding: 15px;
        border-radius: 12px;
        color: #fff;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.15);
        font-size: 1.2rem;
    }
    .low { background: linear-gradient(135deg, #56ab2f, #a8e063); }
    .medium { background: linear-gradient(135deg, #f7971e, #ffd200); }
    .high { background: linear-gradient(135deg, #cb2d3e, #ef473a); }
    .footer {
        text-align: center;
        color: gray;
        font-size: 0.9rem;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# ============================
# 🤖 GEMINI CHATBOT CLASS
# ============================
class AgricultureGeminiChatbot:
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')

        self.system_prompt = """
        You are an agriculture expert specializing in irrigation, soil, crops, and sustainable farming.
        Provide practical, region-agnostic, actionable advice on irrigation scheduling and crop management.
        """

    def get_response(self, question, context=None):
        try:
            context_info = ""
            if context:
                context_info = "\nFIELD CONTEXT:\n" + "\n".join([f"- {k}: {v}" for k, v in context.items()])
            prompt = f"{self.system_prompt}\n{context_info}\n\nUser Question: {question}\nAnswer:"
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"⚠️ Error: {e}"

# ============================
# 📦 MODEL LOADING
# ============================
@st.cache_resource
def load_model():
    try:
        with open("rf_irrigation_model.pkl", "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

# ============================
# 💧 PREDICTION FUNCTIONS
# ============================
def predict_irrigation(model, input_data):
    try:
        return model.predict(input_data)[0]
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

def irrigation_level(pred):
    if pred < 50000:
        return "Low", "🟢", "Minimal irrigation needed", "low"
    elif pred < 120000:
        return "Moderate", "🟡", "Standard irrigation recommended", "medium"
    else:
        return "High", "🔴", "Substantial irrigation required", "high"

# ============================
# 🚀 MAIN APP
# ============================
def main():
    st.markdown('<div class="main-header">🌾 Smart Agriculture Irrigation System 💧</div>', unsafe_allow_html=True)

    # Sidebar controls
    st.sidebar.header("⚙️ Settings")
    st.sidebar.info("Use this panel to configure or connect AI.")
    api_key = st.sidebar.text_input("🔑 Gemini API Key:", type="password")

    # Tabs
    tab1, tab2 = st.tabs(["💧 Irrigation Prediction", "🤖 AI Agriculture Advisor"])

    # Load model
    model = load_model()

    # ============================
    # TAB 1: Prediction
    # ============================
    with tab1:
        st.markdown("### 🌿 Enter Field Details")

        if model:
            with st.form("prediction_form"):
                col1, col2 = st.columns(2)
                with col1:
                    soil_moisture = st.slider("Soil Moisture (%)", 0.0, 100.0, 35.0)
                    temperature = st.slider("Temperature (°C)", 0.0, 50.0, 28.0)
                    humidity = st.slider("Humidity (%)", 0.0, 100.0, 60.0)
                with col2:
                    soil_type = st.selectbox("Soil Type", ["Clay", "Loam", "Sandy", "Silt"])
                    crop_type = st.selectbox("Crop Type", ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton", "Millet", "Pulses", "Soybean", "Groundnut"])
                submitted = st.form_submit_button("🚀 Predict Water Requirement")

                if submitted:
                    input_df = pd.DataFrame({
                        "Soil_Type": [soil_type],
                        "Soil_Moisture": [soil_moisture],
                        "Temperature": [temperature],
                        "Humidity": [humidity],
                        "Crop_Type": [crop_type],
                    })
                    with st.spinner("Analyzing field data..."):
                        pred = predict_irrigation(model, input_df)

                    if pred is not None:
                        level, emoji, advice, css_class = irrigation_level(pred)
                        st.markdown("### 💧 Prediction Results")
                        st.markdown(f'<div class="prediction-card {css_class}">', unsafe_allow_html=True)
                        st.markdown(f"**{emoji} Irrigation Level:** {level}")
                        st.markdown(f"**💦 Water Needed:** {pred:,.2f} litres/acre")
                        st.markdown(f"**🧭 Recommendation:** {advice}")
                        st.markdown("</div>", unsafe_allow_html=True)

                        # Store for AI context
                        st.session_state.context = {
                            "Soil Type": soil_type,
                            "Soil Moisture": f"{soil_moisture}%",
                            "Temperature": f"{temperature}°C",
                            "Humidity": f"{humidity}%",
                            "Crop Type": crop_type,
                            "Predicted Water Need": f"{pred:,.2f} litres/acre",
                            "Irrigation Level": level
                        }

                        st.success("✅ Prediction generated successfully!")

        else:
            st.error("Model not loaded. Ensure rf_irrigation_model.pkl is in the same folder.")

    # ============================
    # TAB 2: Gemini AI Advisor
    # ============================
    with tab2:
        st.markdown("### 🤖 Ask the AI Agriculture Expert")

        if api_key:
            chatbot = AgricultureGeminiChatbot(api_key)
            st.success("✅ Gemini connected successfully!")

            question = st.text_area("Ask your question (e.g. 'How much should I water my rice field this week?')")

            if st.button("💬 Get Expert Advice"):
                with st.spinner("Generating expert response..."):
                    context = st.session_state.get("context", {})
                    answer = chatbot.get_response(question, context)
                with st.expander("🌾 AI Expert’s Answer", expanded=True):
                    st.write(answer)
        else:
            st.warning("Please enter your Gemini API key in the sidebar to activate AI Assistant.")

    # ============================
    # FOOTER
    # ============================
    st.markdown('<div class="footer">Developed by <b>Pawan Agrawal</b> 🌱 | Smart Irrigation System using RandomForest + Gemini AI</div>', unsafe_allow_html=True)


# ============================
# RUN APP
# ============================
if __name__ == "__main__":
    main()
