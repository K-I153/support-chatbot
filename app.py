import json
import random
from transformers import pipeline
from langdetect import detect, LangDetectException, DetectorFactory
import gradio as gr

# Make language detection deterministic across runs
DetectorFactory.seed = 0

# --- Load intents ---
with open("intents.json", "r", encoding="utf-8") as f:
    data = json.load(f)

tag_to_responses = {intent["tag"]: intent["responses"] for intent in data["intents"]}

# --- Intent descriptions (English; the multilingual model matches French too) ---
LABEL_DESCRIPTIONS = {
    "greeting": "the user is saying hello or starting a conversation",
    "password_reset": "the user forgot their password, cannot log in, or wants to reset their password",
    "shipping_status": "the user asks where their order is, how to track a package, or reports a missing delivery",
    "return_request": "the user wants to return an item, get a refund, or asks about the return policy",
    "product_issue": "the user reports that a product is broken, defective, damaged, or not working",
    "address_change": "the user wants to change the delivery address or says they moved recently",
    "order_cancel": "the user wants to cancel their order",
    "payment_issue": "the user has a problem with payment, a card, or a transaction",
    "account_issue": "the user has a problem with their account or profile",
    "warranty_claim": "the user wants to make a warranty claim or asks about warranty",
    "invoice_request": "the user asks for an invoice or receipt",
    "delivery_delay": "the user complains about a late delivery or delay",
    "promo_code": "the user asks about a promo code or coupon",
    "contact_human": "the user wants to speak to a human agent",
    "goodbye": "the user is ending the conversation with bye, thanks, or that is all"
}

print("Loading multilingual model... (first run downloads ~560 MB)")
classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
)
print("Model loaded.")


def get_lang(text):
    try:
        lang = detect(text)
        return lang if lang in {"en", "fr"} else "en"
    except LangDetectException:
        return "en"


def classify_intent(text):
    descriptions = list(LABEL_DESCRIPTIONS.values())
    result = classifier(text, descriptions)
    top_desc = result["labels"][0]
    score = result["scores"][0]
    for tag, desc in LABEL_DESCRIPTIONS.items():
        if desc == top_desc:
            return tag, score
    return "greeting", score


KEYWORD_MAP = {
    "password_reset": ["password", "reset", "login", "mot de passe", "réinitialiser"],
    "shipping_status": ["shipping", "order", "track", "livraison", "commande", "suivi"],
    "return_request": ["return", "refund", "retour", "remboursement"],
    "address_change": ["address", "adresse"],
    "order_cancel": ["cancel", "annuler"],
    "payment_issue": ["payment", "paiement"],
    "invoice_request": ["invoice", "facture"],
    "contact_human": ["human", "agent", "humain"],
}


def respond(message, prev_user_msg=None):
    text = str(message).strip()
    if not text:
        return "Please type a message. / Veuillez taper un message."

    lang = get_lang(text)

    # Fast path: keyword matching (English + French)
    text_lower = text.lower()
    for intent, keywords in KEYWORD_MAP.items():
        if any(kw in text_lower for kw in keywords):
            return random.choice(tag_to_responses[intent][lang])

    # Short follow-up: prepend previous user message for context
    query = text
    if prev_user_msg and len(text.split()) <= 3:
        query = f"{prev_user_msg} {text}"

    intent, confidence = classify_intent(query)

    if confidence < 0.35:
        if lang == "fr":
            return "Je ne suis pas sûr de comprendre. Je peux aider avec : mot de passe, livraison, retours, problèmes de produit, ou changement d'adresse. Pouvez-vous reformuler ?"
        return "I'm not sure I understand. I can help with: password, shipping, returns, product issues, or address changes. Could you rephrase?"

    return random.choice(tag_to_responses[intent][lang])


with gr.Blocks(title="Support Chatbot") as demo:
    gr.Markdown("# 🤖 Specialized Customer Support Chatbot (EN / FR)")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Your message / Votre message")
    clear = gr.Button("Clear")

    def user(user_message, history):
        return "", history + [{"role": "user", "content": user_message}]

    def bot(history):
        raw = history[-1]["content"]
        if isinstance(raw, list):
            user_message = " ".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in raw
            )
        else:
            user_message = str(raw)

        prev = None
        for m in reversed(history[:-1]):
            if m["role"] == "user":
                prev = m["content"]
                break

        bot_response = respond(user_message, prev)
        history.append({"role": "assistant", "content": bot_response})
        return history

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, chatbot, chatbot
    )
    clear.click(lambda: None, None, chatbot, queue=False)


if __name__ == "__main__":
    demo.launch()