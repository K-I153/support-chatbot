import json
import random
from transformers import pipeline
import gradio as gr

with open("intents.json", "r", encoding="utf-8") as f:
    data = json.load(f)

tag_to_responses = {intent["tag"]: intent["responses"] for intent in data["intents"]}

LABEL_DESCRIPTIONS = {
    "greeting": "the user is saying hello or starting a conversation with words like hi, hello, hey, good morning, good evening",
    "password_reset": "the user forgot their password, cannot log in, cannot sign in, or wants to reset their password",
    "shipping_status": "the user asks where their order is, did not receive their order, how to track a package, when delivery will arrive, or reports a missing delivery",
    "return_request": "the user wants to return an item, get a refund, or asks about the return policy",
    "product_issue": "the user reports that a product is broken, defective, damaged, or not working",
    "address_change": "the user wants to change the delivery address, update their shipping address, or says they moved recently",
    "goodbye": "the user is ending the conversation with words like bye, goodbye, thanks, thank you, or that is all"
}


label_to_description = LABEL_DESCRIPTIONS
candidate_labels = list(label_to_description.keys())

print("Loading model... (first run downloads ~250 MB)")
classifier = pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)
print("Model loaded.")


def classify_intent(text):
    descriptions = list(label_to_description.values())
    result = classifier(text, descriptions)
    top_description = result["labels"][0]
    top_score = result["scores"][0]
    for tag, desc in label_to_description.items():
        if desc == top_description:
            return tag, top_score
    return "greeting", top_score


def respond(message):
    text = str(message).strip().lower()
    if not text:
        return "Please type a message."

    if text in {"hi", "hello", "hey", "good morning", "good evening"}:
        return random.choice(tag_to_responses["greeting"])
    if text in {"bye", "goodbye", "thanks", "thank you", "that's all"}:
        return random.choice(tag_to_responses["goodbye"])

    intent, confidence = classify_intent(text)
    if confidence < 0.50:
        return "I'm not sure I understand. I can help with: password reset, order tracking, changing your address, returns and refunds, or product issues. Which one is it?"
    return random.choice(tag_to_responses.get(intent, ["I'm not sure how to help with that."]))

with gr.Blocks(title="Support Chatbot") as demo:
    gr.Markdown("# 🤖 Specialized Customer Support Chatbot")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Your message")
    clear = gr.Button("Clear")

    def user(user_message, history):
        return "", history + [{"role": "user", "content": user_message}]

    def bot(history):
        raw = history[-1]["content"]
        if isinstance(raw, list):
            user_message = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in raw
            )
        else:
            user_message = str(raw)
        bot_response = respond(user_message)
        history.append({"role": "assistant", "content": bot_response})
        return history

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(bot, chatbot, chatbot)
    clear.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch()