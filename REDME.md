# AI-Powered E-commerce Customer Support System (ML + LLM + RAG)

An end-to-end machine learning and LLM-powered system that analyzes e-commerce customer support tickets to:
- predict escalation risk using classical ML
- generate professional, human-like support responses using an LLM
- ground responses in company policies using lightweight Retrieval-Augmented Generation (RAG)

This project demonstrates a realistic production-style workflow combining **data science, machine learning, and modern LLM systems**.

---

## 🚀 Project Overview

### Problem
E-commerce platforms receive thousands of customer support tickets daily.  
Manual handling is slow, inconsistent, and expensive — especially for high-risk escalations.

### Solution
This system:
1. **Predicts escalation risk** using a supervised ML model  
2. **Generates support replies** using an LLM  
3. **Grounds responses in policy knowledge** using RAG to prevent hallucinations  

---

## 🧠 Architecture


Customer Ticket
↓
EDA & Feature Engineering
↓
ML Model (Escalation Prediction)
↓
Policy Retrieval (RAG)
↓
LLM-Generated Support Response





---

## 📂 Project Structure

ecom-llm-support-bot/
├── data/
│ ├── customers.csv
│ ├── products.csv
│ ├── orders.csv
│ ├── support_tickets.csv
│ ├── escalation_model.joblib
│ ├── tfidf_vectorizer.joblib
│ └── cat_columns.joblib
│
├── notebooks/
│ ├── 01_generate_data.ipynb
│ ├── 02_eda_insights.ipynb
│ ├── 03_ml_escalation_model.ipynb
│ ├── 04_llm_response_generator.ipynb
│ └── 05_rag_policy_grounding.ipynb
│
├── .env # ignored (API keys)
├── .gitignore
└── README.md



---

## 🛠️ Tech Stack

- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **TF-IDF (NLP)**
- **Logistic Regression**
- **OpenAI LLM**
- **Lightweight RAG (TF-IDF + cosine similarity)**
- **Jupyter / VS Code**

---

## 🔑 Key Features

- Classical ML + LLM hybrid system
- Escalation risk prediction
- Policy-aware response generation
- Explainable ML features
- Enterprise-style separation of training, inference, and retrieval

---

## 📈 Example Use Cases

- Automated customer support replies
- Early detection of high-risk escalations
- Policy-compliant response generation
- Support agent decision assistance

---

## ⚠️ Notes

- API keys are **never committed**
- `.env` file is excluded via `.gitignore`
- Project is notebook-based for easy experimentation

---

## 📌 Author
Built as a learning & portfolio project to demonstrate real-world ML + LLM system design.



## ▶️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/ecom-llm-support-bot.git
cd ecom-llm-support-bot


2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

3. Install dependencies
pip install pandas numpy scikit-learn openai python-dotenv


4. Set environment variables
OPENAI_API_KEY=your_api_key_here

5. Run notebooks in order
Open VS Code and run notebooks sequentially:
01_generate_data.ipynb
02_eda_insights.ipynb
03_ml_escalation_model.ipynb
04_llm_response_generator.ipynb
05_rag_policy_grounding.ipynb