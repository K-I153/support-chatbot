import json
import random
from transformers import pipeline
import gradio as gr

with open("intents.json", "r", encoding="utf-8") as f:
    data = json.load(f)

tag_to_responses = {intent["tag"]: intent["responses"] for intent in data["intents"]}
candidate_labels = list(tag_to_responses.keys())

print("Loading model... (first run downloads ~250 MB)")
classifier = pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)
print("Model loaded.")

def classify_intent(text):
    result = classifier(text, candidate_labels)
    return result["labels"][0], result["scores"][0]

def respond(message):
    if not message.strip():
        return "Please type a message."
    intent, confidence = classify_intent(message)
    if confidence < 0.3:
        return "I'm not sure I understand. Could you rephrase that?"
    return random.choice(tag_to_responses.get(intent, ["I'm not sure how to help with that."]))

with gr.Blocks(title="Support Chatbot") as demo:
    gr.Markdown("# 🤖 Specialized Customer Support Chatbot")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Your message")
    clear = gr.Button("Clear")

    def user(user_message, history):
        return "", history + [{"role": "user", "content": user_message}]

    def bot(history):
        user_message = history[-1]["content"]
        bot_response = respond(user_message)
        history.append({"role": "assistant", "content": bot_response})
        return history

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(bot, chatbot, chatbot)
    clear.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch()