##Specialized customer support chatbot (EN / FR) 
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import random
import re
import threading

import gradio as gr

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
THRESHOLD = 0.40   # below this score -> "I don't understand". Tune it (0.35 - 0.50)
DEBUG = True       # prints the top 3 intents in the terminal

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
with open("intents.json", "r", encoding="utf-8") as f:
    DATA = json.load(f)

RESPONSES = {i["tag"]: i["responses"] for i in DATA["intents"]}
PATTERNS = {i["tag"]: i["patterns"] for i in DATA["intents"]}

# Full example sentences (EN + FR). Add more here to improve understanding.
EXAMPLES = {
    "greeting": ["hello there", "good evening", "bonjour, vous pouvez m'aider ?", "salut"],
    "goodbye": ["thank you, that is all", "thanks a lot, bye", "merci beaucoup, au revoir", "c'est tout, merci"],
    "password_reset": ["I forgot my password", "I cannot log in to my account", "j'ai oublié mon mot de passe", "je n'arrive pas à me connecter"],
    "shipping_status": [
        "where is my order", "how long will my package take to arrive",
        "how long would it take for the product to arrive", "when will I receive my order",
        "où est ma commande", "combien de temps pour la livraison", "quand vais-je recevoir mon colis",
    ],
    "return_request": ["I want to return this item", "I want a refund", "je veux un remboursement", "comment retourner un article"],
    "product_issue": ["my product is broken", "the item I received does not work", "mon produit est cassé", "l'article reçu est défectueux"],
    "address_change": ["I moved and want to change my delivery address", "change the shipping address", "j'ai déménagé, je veux changer l'adresse de livraison"],
    "order_cancel": ["I want to cancel my order", "please cancel it", "je veux annuler ma commande"],
    "payment_issue": ["my card was declined", "I have a problem with the payment", "mon paiement a échoué", "ma carte est refusée"],
    "account_issue": ["I have a problem with my account", "I cannot access my profile", "j'ai un problème avec mon compte"],
    "warranty_claim": ["how does the warranty work", "I want to make a warranty claim", "comment fonctionne la garantie", "je veux faire une réclamation de garantie"],
    "invoice_request": ["I need an invoice", "can I get a receipt", "j'ai besoin d'une facture", "où trouver mon reçu"],
    "delivery_delay": ["my order is late", "my package has not arrived yet", "ma commande est en retard", "mon colis n'est toujours pas arrivé"],
    "promo_code": ["my promo code does not work", "where do I enter a coupon", "mon code promo ne marche pas", "comment utiliser un code de réduction"],
    "contact_human": ["I want to talk to a human", "let me speak to an agent", "je veux parler à un agent", "passez-moi un conseiller"],
}

SMALL_TALK = {
    "greeting": ["hello", "hi", "hey", "good morning", "good evening", "bonjour", "salut", "bonsoir", "coucou"],
    "goodbye": ["bye", "goodbye", "thanks", "thank you", "merci", "au revoir", "c'est tout"],
}
SMALL_TALK_RE = {
    tag: re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in kws) + r")(?!\w)")
    for tag, kws in SMALL_TALK.items()
}

FALLBACK = {
    "en": "I'm not sure I understand. I can help with: password, shipping, returns, product issues, "
          "payments, invoices or address changes. Could you rephrase?",
    "fr": "Je ne suis pas sûr de comprendre. Je peux aider avec : mot de passe, livraison, retours, "
          "problèmes de produit, paiement, factures ou changement d'adresse. Pouvez-vous reformuler ?",
}
LOADING = {
    "en": "The model is still loading, please try again in a few seconds.",
    "fr": "Le modèle est encore en cours de chargement, réessayez dans quelques secondes.",
}
ERROR = {
    "en": "Sorry, the model could not be loaded. Check the terminal for details.",
    "fr": "Désolé, le modèle n'a pas pu être chargé. Regardez le terminal pour les détails.",
}

# --------------------------------------------------------------------------
# Language detection (word lists, no extra library)
# --------------------------------------------------------------------------
FR_WORDS = {
    "je", "tu", "il", "nous", "vous", "un", "une", "le", "la", "les", "des", "du", "de", "mon", "ma",
    "mes", "ton", "votre", "est", "suis", "ai", "veux", "voudrais", "peux", "puis", "pas", "ne", "pour",
    "avec", "sans", "que", "qui", "quand", "comment", "où", "ou", "et", "merci", "bonjour", "salut",
    "bonsoir", "commande", "remboursement", "livraison", "colis", "produit", "mot", "passe", "compte",
    "facture", "retour", "annuler", "adresse", "aide", "svp", "oui", "non", "au", "revoir", "combien",
    "temps", "arriver", "cassé", "reçu", "toujours", "encore",
}
EN_WORDS = {
    "i", "my", "me", "the", "a", "an", "is", "are", "was", "to", "for", "and", "of", "with", "you",
    "your", "it", "this", "that", "want", "need", "how", "where", "when", "what", "can", "do", "does",
    "not", "have", "has", "hello", "hi", "hey", "thanks", "thank", "bye", "order", "refund", "password",
    "delivery", "product", "account", "invoice", "please", "help", "long", "would", "take", "arrive",
    "cancel", "return", "payment", "card", "yet", "still",
}


def detect_lang(text):
    """Return 'fr', 'en' or None when it cannot be decided."""
    t = text.lower()
    words = re.findall(r"\w+(?:'\w+)?", t)
    fr = sum(1 for w in words if w in FR_WORDS)
    en = sum(1 for w in words if w in EN_WORDS)
    fr += sum(1 for w in words if re.match(r"(j|l|d|qu|c|n|m|s)'", w))
    if re.search(r"[àâçéèêëîïôûùüÿœ]", t):
        fr += 1
    if fr > en:
        return "fr"
    if en > fr:
        return "en"
    return None


# --------------------------------------------------------------------------
# Model (loaded in a background thread)
# --------------------------------------------------------------------------
STATE = {"model": None, "emb": None, "tags": None, "error": None}
READY = threading.Event()


def load_model():
    try:
        from sentence_transformers import SentenceTransformer

        try:  # use the local cache first: no network, fast start
            model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
        except Exception:  # first run: download once
            model = SentenceTransformer(MODEL_NAME, device="cpu")

        sentences, tags = [], []
        for tag in RESPONSES:
            for s in PATTERNS.get(tag, []) + EXAMPLES.get(tag, []):
                sentences.append(s)
                tags.append(tag)
        emb = model.encode(sentences, convert_to_tensor=True, normalize_embeddings=True)
        STATE.update(model=model, emb=emb, tags=tags)
        print("Model ready.")
    except Exception as e:  # noqa: BLE001
        STATE["error"] = repr(e)
        print("MODEL ERROR:", e)
    finally:
        READY.set()


threading.Thread(target=load_model, daemon=True).start()


def classify(text):
    q = STATE["model"].encode(text, convert_to_tensor=True, normalize_embeddings=True)
    sims = (STATE["emb"] @ q).tolist()
    best = {}
    for tag, s in zip(STATE["tags"], sims):
        if s > best.get(tag, -1.0):
            best[tag] = s
    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
    if DEBUG:
        print(f"[debug] {text!r} -> {[(t, round(s, 2)) for t, s in ranked[:3]]}")
    return ranked[0]


# --------------------------------------------------------------------------
# Bot logic
# --------------------------------------------------------------------------
def to_text(content):
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def respond(text, prev_user_msg=None, conv_lang=None):
    text = text.strip()
    if not text:
        return "Please type a message. / Veuillez taper un message."

    lang = detect_lang(text) or conv_lang or "en"
    low = text.lower()
    n_words = len(low.split())

    # 1) short greetings / thanks (whole words only)
    if n_words <= 3:
        for tag, rx in SMALL_TALK_RE.items():
            if rx.search(low):
                return random.choice(RESPONSES[tag][lang])

    # 2) intent classification with embeddings
    if not READY.wait(timeout=180):
        return LOADING[lang]
    if STATE["error"]:
        return ERROR[lang]

    intent, score = classify(text)

    # 3) short follow-up ("and the refund?"): retry with the previous message
    if score < THRESHOLD and prev_user_msg and n_words <= 3:
        intent, score = classify(f"{prev_user_msg} {text}")

    if score < THRESHOLD:
        return FALLBACK[lang]
    return random.choice(RESPONSES[intent][lang])


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
with gr.Blocks(title="Support Chatbot", analytics_enabled=False) as demo:
    gr.Markdown("# 🤖 Specialized Customer Support Chatbot (EN / FR)")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Your message / Votre message")
    clear = gr.Button("Clear")

    def user(user_message, history):
        return "", history + [{"role": "user", "content": user_message}]

    def bot(history):
        user_message = to_text(history[-1]["content"])

        prev, conv_lang = None, None
        for m in reversed(history[:-1]):
            if m["role"] == "user":
                t = to_text(m["content"])
                prev = prev or t
                conv_lang = conv_lang or detect_lang(t)
                if prev and conv_lang:
                    break

        history.append({"role": "assistant", "content": respond(user_message, prev, conv_lang)})
        return history

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(bot, chatbot, chatbot)
    clear.click(lambda: None, None, chatbot, queue=False)


if __name__ == "__main__":
    try:
        demo.launch()
    except KeyboardInterrupt:
        demo.close()
