import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- 页面设置 ---
st.set_page_config(page_title="Climate Fake News Detector", page_icon="🌍")
st.title("🌍 Climate Change Misinformation Detector")
st.markdown(
    "Enter a tweet or news headline below to check if it's supported by scientific facts or if it's misinformation.")


# --- 后台逻辑：缓存加载模型，避免每次刷新页面都重新加载 ---
@st.cache_resource
def load_models():
    vec = joblib.load('saved_models/tfidf_vectorizer.pkl')
    models = {
        "Logistic Regression": joblib.load('saved_models/logistic_regression.pkl'),
        "Naive Bayes": joblib.load('saved_models/naive_bayes.pkl'),
        "Linear SVC": joblib.load('saved_models/linear_svc.pkl')
    }
    return vec, models


vectorizer, models = load_models()


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    return " ".join([lemmatizer.lemmatize(word) for word in tokens if word not in stop_words])


# --- 前端交互界面 ---
# 1. 文本输入框
user_input = st.text_area("✍️ Input text here:", height=100)

# 2. 模型选择下拉菜单
selected_model_name = st.selectbox("🤖 Choose a Model:", list(models.keys()))

# 3. 预测按钮
if st.button("Detect Misinformation"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        with st.spinner('Analyzing...'):
            # 处理与预测
            cleaned = preprocess_text(user_input)
            vec_input = vectorizer.transform([cleaned])
            model = models[selected_model_name]
            prediction = model.predict(vec_input)[0]

            # 展示结果
            if prediction == 1:
                st.error("🚨 **Result:** This statement is likely **Misinformation / Fake News**.")
            else:
                st.success("✅ **Result:** This statement is likely a **Supported Scientific Fact**.")