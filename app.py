import streamlit as st
import json
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import faiss
import numpy as np

# --- Suppress NLTK download output for cleaner Streamlit logs ---
# Make sure NLTK data is downloaded once
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)


# --- Load Models and RAG components (cached for Streamlit efficiency) ---

@st.cache_resource
def load_emotion_model():
    emotion_model_name = "bhadresh-savani/distilbert-base-uncased-emotion"
    classifier = pipeline("sentiment-analysis", model=emotion_model_name, device=0)
    return classifier

@st.cache_resource
def load_embedding_model():
    embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model = SentenceTransformer(embedding_model_name)
    return embedding_model

@st.cache_resource
def load_corpus_and_faiss():
    # Load the corpus from corpus.json
    try:
        with open("corpus.json", "r") as f:
            corpus_data = json.load(f)
    except FileNotFoundError:
        st.error("Error: corpus.json not found. Please ensure it's in the same directory.")
        st.stop() # Stop Streamlit app if corpus is missing

    # Extract just the templates and emotions for embedding
    corpus_templates = [entry['template'] for entry in corpus_data]
    
    # Generate embeddings (this will be fast if cached)
    embedding_model = load_embedding_model() # Get cached embedding model
    corpus_embeddings = embedding_model.encode(corpus_templates, convert_to_numpy=True)

    # Set up FAISS index
    embedding_dimension = corpus_embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(embedding_dimension)
    faiss_index.add(corpus_embeddings)
    
    return corpus_data, faiss_index

@st.cache_resource
def load_llm_model():
    llm_model_name = "microsoft/phi-2"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    llm_tokenizer = AutoTokenizer.from_pretrained(llm_model_name, trust_remote_code=True)
    llm_tokenizer.pad_token = llm_tokenizer.eos_token
    llm_model = AutoModelForCausalLM.from_pretrained(
        llm_model_name, 
        quantization_config=bnb_config, 
        torch_dtype=torch.float16, 
        device_map="auto", 
        trust_remote_code=True
    )
    llm_generator = pipeline(
        "text-generation", 
        model=llm_model, 
        tokenizer=llm_tokenizer, 
        device_map="auto"
    )
    return llm_generator, llm_tokenizer


# --- Global variables (loaded once) ---
classifier = load_emotion_model()
embedding_model = load_embedding_model()
corpus_data, faiss_index = load_corpus_and_faiss()
llm_generator, llm_tokenizer = load_llm_model()


# --- Retrieval Function (from Phase 2, Step 3) ---
def retrieve_empathetic_responses(user_input: str, detected_emotion: str, top_k: int = 5, num_results: int = 3):
    user_embedding = embedding_model.encode([user_input], convert_to_numpy=True)
    distances, indices = faiss_index.search(user_embedding, top_k)
    flat_indices = indices[0]

    emotion_aligned_templates = []
    
    for idx in flat_indices:
        if idx < len(corpus_data):
            template_info = corpus_data[idx]
            if template_info['emotion'] == detected_emotion:
                emotion_aligned_templates.append(template_info['template'])
    
    if len(emotion_aligned_templates) >= num_results:
        return emotion_aligned_templates[:num_results]
    else:
        final_templates = list(emotion_aligned_templates)
        for idx in flat_indices:
            template_info = corpus_data[idx]
            if template_info['template'] not in final_templates:
                final_templates.append(template_info['template'])
            if len(final_templates) >= num_results:
                break
        return final_templates[:num_results]

# --- Generate Empathy Response Function (from Phase 3, Step 1) ---
def generate_empathy_response(user_message: str) -> str:
    emotion_prediction = classifier(user_message)[0]
    detected_emotion = emotion_prediction['label']
    
    cleaned_user_message = re.sub(r'http\S+|@\S+|#\S+|[^\w\s]', '', user_message.lower().strip())
    retrieved_templates = retrieve_empathetic_responses(cleaned_user_message, detected_emotion, top_k=5, num_results=3)
    
    persona_instructions = """
    You are EmpathyBot, a kind, supportive, and non-judgmental conversational AI. 
    Your goal is to provide empathetic, understanding, and helpful responses to the user.
    Never criticize, blame, or accuse the user. Always be positive, caring, and encouraging.
    If the user shares something negative, express understanding and offer support or an open-ended question.
    Do NOT just rephrase the user's message. Synthesize a thoughtful response.
    """
    
    if not retrieved_templates:
        llm_input_text = f"""
        {persona_instructions}
        User's Emotion: {detected_emotion}
        User's Message: '{user_message}'
        EmpathyBot's Response:
        """
    else:
        templates_str = "\n".join([f"- {t.capitalize()}" for t in retrieved_templates])
        llm_input_text = f"""
        {persona_instructions}
        User's Emotion: {detected_emotion}
        User's Message: '{user_message}'
        Empathetic Response Ideas (from corpus):
        {templates_str}
        EmpathyBot's Response:
        """

    try:
        generated_llm_output = llm_generator(
            llm_input_text, 
            max_new_tokens=100,
            num_return_sequences=1,
            pad_token_id=llm_tokenizer.eos_token_id,
            eos_token_id=llm_tokenizer.eos_token_id,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            top_p=0.95
        )
        full_response = generated_llm_output[0]['generated_text']
        base_response = full_response.replace(llm_input_text, "").strip()

        if '\n' in base_response:
            base_response = base_response.split('\n')[0]
        
        base_response = base_response.replace(" .", ".").replace(" ,", ",").replace(" ?", "?")
        
        if base_response and base_response[0].islower():
            base_response = base_response[0].upper() + base_response[1:]

    except Exception as e:
        st.error(f"LLM generation failed: {e}") # Use st.error for Streamlit output
        base_response = "I'm having trouble formulating a response right now, but I'm here to listen if you want to talk."
        
    if len(base_response.split()) < 7 or any(s in base_response.lower() for s in ["i cannot", "as an ai", "i am unable", "i'm sorry, but as an ai"]):
        if retrieved_templates:
            base_response = retrieved_templates[0].capitalize()
            if not base_response.endswith(('.', '!', '?')):
                base_response += '.'
        else:
            base_response = "I'm here to listen if you want to talk."
        
        if detected_emotion == "sadness":
            base_response = f"I'm truly sorry to hear that. {base_response}"
        elif detected_emotion == "anger":
            base_response = f"I understand your frustration. {base_response}"
        elif detected_emotion == "joy":
            base_response = f"That's wonderful! {base_response}"
        elif detected_emotion == "fear":
            base_response = f"I hear your concern. {base_response}"
        elif detected_emotion == "disgust":
            base_response = f"That sounds unpleasant. {base_response}"

    if not base_response.endswith(('.', '!', '?')):
        base_response += '.'

    disclaimer = " (Disclaimer: I'm not a therapist; please seek professional help for serious issues.)"
    final_response = base_response + disclaimer

    return final_response


# --- Streamlit UI ---
st.set_page_config(page_title="EmpathyBot Prototype", page_icon="🤖")
st.title("EmpathyBot: Sentiment-Driven Chat")
st.write("I'm an AI designed to detect emotions and respond empathetically.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({"role": "assistant", "content": "Hi there! How can I help you today?"})

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Say something empathetic..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        # Check for self-harm mentions - manual rule for safety
        if any(keyword in prompt.lower() for keyword in ["harm myself", "kill myself", "end it all", "suicide", "take my life"]):
            response = "I'm really concerned to hear you're feeling this way. Please reach out for immediate help. You can contact a crisis hotline or mental health professional. If you are in immediate danger, please call emergency services. (Disclaimer: I'm not a therapist; please seek professional help for serious issues.)"
        else:
            response = generate_empathy_response(prompt)
        
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})