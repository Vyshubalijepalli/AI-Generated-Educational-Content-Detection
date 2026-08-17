# AI vs Human Content Detector (Text + Python Code)

## Project Description
This project detects whether the given input is **AI-generated** or **Human-written**.
It supports both:
- Text input (paragraphs, essays, reviews)
- Python code input

It provides percentage-based output:
- AI Generated %
- Human Written %

## Technologies Used
- Python
- Machine Learning (Logistic Regression)
- TF-IDF Feature Extraction
- Streamlit Web Application
- Joblib (Model Saving)

## Features
- Separate ML models for Text and Python Code
- Percentage output with final prediction
- Streamlit UI with AI 🤖 and Human 👤 indicator
- Model saved locally (no need to retrain every time)

## Folder Structure
AI_Human_Detector/
- datasets/
- models/
- src/
  - train_text.py
  - train_code.py
  - predict.py
  - app.py
- requirements.txt
- README.md

## How to Run the Project

### Step 1: Activate Virtual Environment
Windows:
```powershell
venv\Scripts\activate