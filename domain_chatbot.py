import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Domain Specific Knowledge-base (Questions & Answers)
conversations = [
    ("hello", "Hi there! How can I help you today?"),
    ("what is your name", "I am an AI assistant specialized in University Admissions."),
    ("admission test date", "The international student admission tests start in July."),
    ("how to apply", "You can submit your application via the official online portal.")
]

questions = [pair[0] for pair in conversations]
answers = [pair[1] for pair in conversations]

# 2. Natural Language Processing - Text Tokenization & Padding
tokenizer = Tokenizer()
tokenizer.fit_on_texts(questions)
word_index = tokenizer.word_index

sequences = tokenizer.texts_to_sequences(questions)
padded_sequences = pad_sequences(sequences, padding='post')

print("Project 04: Domain Specific Chatbot Pipeline")
print("---------------------------------------------")
print("Vocabulary Size:", len(word_index))
print("Word Index Dictionary:\n", word_index)
print("\nTokenized and Padded Matrix:\n", padded_sequences)
print("\nNLP Data Preprocessing Completed Successfully!")

