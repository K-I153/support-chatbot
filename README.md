# Specialized Customer Support Chatbot

A Gradio chatbot that classifies user messages into support intents using a
pre-trained DistilBERT model (zero-shot classification) and returns the
matching response.

## Features
- Intent classification with DistilBERT 
- Domain-specific knowledge defined in intents.json
- Conversational Gradio interface
- Low-confidence fallback for unclear messages

## Setup
1. python -m venv venv
2. venv\Scripts\activate
3. pip install torch --index-url https://download.pytorch.org/whl/cpu
4. pip install transformers gradio
5. python app.py

## Customization
Edit intents.json to change the bot's domain (banking, healthcare, university, etc.).