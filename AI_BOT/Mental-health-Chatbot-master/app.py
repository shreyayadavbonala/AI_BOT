#pip install --upgrade transformers

import nltk
nltk.download('popular')
nltk.download('punkt')
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
import pickle
import numpy as np
from keras.models import load_model
model = load_model('model.h5')
import json
import random

from transformers import pipeline
import spacy

nlp = spacy.load("en_core_web_sm")

def chatbot_response(msg):
    # Force language to English
    lang = "en"
    print(f"Detected language chatbot_response: {lang}")

    res = getResponse(predict_class(msg, model), intents)
    return res

from flask import Flask, render_template, request
app = Flask(__name__)
app.static_folder = 'static'

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def get_bot_response():
    userText = request.args.get('msg')
    print("get_bot_response: " + userText)

    # Force language to English
    lang = "en"
    print(f"Detected language get_bot_response: {lang}")

    response = chatbot_response(userText)
    return response

# The rest of the code remains unchanged

intents = json.loads(open('intents.json').read())
words = pickle.load(open('texts.pkl', 'rb'))
classes = pickle.load(open('labels.pkl', 'rb'))

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words, show_details=True):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
                if show_details:
                    print("found in bag: %s" % w)
    return np.array(bag)

def predict_class(sentence, model):
    p = bow(sentence, words, show_details=False)
    res = model.predict(np.array([p]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

def getResponse(ints, intents_json):
    if ints:
        tag = ints[0]['intent']
        for intent in intents_json['intents']:
            if intent['tag'] == tag:
                return random.choice(intent['responses'])
    return "I'm not sure I understood that. Could you rephrase?"

def chatbot_response(msg):
    # Force language to English
    lang = "en"
    print(f"Detected language chatbot_response: {lang}")

    res = getResponse(predict_class(msg, model), intents)
    return res

from flask import Flask, render_template, request
app = Flask(__name__)
app.static_folder = 'static'

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def get_bot_response():
    userText = request.args.get('msg')
    print("get_bot_response: " + userText)

    # Force language to English
    lang = "en"
    print(f"Detected language get_bot_response: {lang}")

    response = chatbot_response(userText)
    return response

if __name__ == "__main__":
    app.run(debug=True)
