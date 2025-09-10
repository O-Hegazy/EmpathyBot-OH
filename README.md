# EmpathyBot: Sentiment-Driven Chat with Advanced RAG and Few-Shot Prompt Engineering

## Project Overview
EmpathyBot is a chatbot prototype designed to detect user emotions from text inputs and respond with kind, contextually appropriate, and empathetic replies. It leverages a combination of a pre-trained emotion detection model, a Retrieval-Augmented Generation (RAG) system built with Sentence-Transformers and FAISS, and few-shot prompt engineering using a small generative LLM (Phi-2) for response synthesis.

## Key Features
*   **Emotion Detection:** Utilizes `bhadresh-savani/distilbert-base-uncased-emotion` to identify granular emotions (joy, sadness, anger, fear, surprise, disgust, neutral) from user input.
*   **Advanced RAG System:** Queries a curated corpus of empathetic responses (`corpus.json`) using embeddings from `sentence-transformers/all-MiniLM-L6-v2` and FAISS for efficient retrieval. Prioritizes responses aligned with the detected emotion.
*   **Few-Shot Prompt Engineering with LLM:** Integrates `microsoft/phi-2` as a generative LLM. A carefully crafted prompt, including a persona and retrieved templates, guides the LLM to synthesize natural, empathetic, and safe responses.
*   **Safety Measures:** Includes a hard-coded disclaimer in every response and an override for self-harm mentions to provide crisis support information.
*   **Web Interface:** A user-friendly chat interface built with Streamlit for real-time interaction.

## Setup and Installation

### 1. Google Colab Environment
This project is developed and intended to run in Google Colab, utilizing its free GPU runtime.

### 2. Dependencies
All required Python packages can be installed using `pip`. The `requirements.txt` file lists exact versions, including `datasets==3.6.0` to avoid loading issues.

```bash
# Install Python packages
!pip install -r requirements.txt
# OR (if you want to install specific versions mentioned during development):
# !pip install transformers sentence-transformers faiss-cpu streamlit fastapi uvicorn pandas nltk datasets==3.6.0 accelerate bitsandbytes pyngrok
