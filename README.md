# Specialized Customer Support Chatbot (EN / FR)

A Gradio chatbot that classifies user messages into support intents using
multilingual sentence embeddings (paraphrase-multilingual-MiniLM-L12-v2)
and returns the matching answer in English or French.

## Features
- Intent classification with multilingual sentence embeddings
- Domain knowledge defined in intents.json
- Automatic English / French reply language
- Low-confidence fallback for unclear messages

## Setup
1. python -m venv venv
2. venv\Scripts\activate
3. pip install torch --index-url https://download.pytorch.org/whl/cpu
4. pip install transformers gradio sentence-transformers
5. python app.py

## Customization
Edit intents.json and the EXAMPLES dictionary in app.py to change the bot's domain.