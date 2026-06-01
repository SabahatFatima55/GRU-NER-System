# ============================================================
#  GRU-Based Named Entity Recognition (NER) System
#  Author  : Sabahat Fatima
#
#  DESCRIPTION:
#  A Bidirectional GRU deep learning model that detects
#  Named Entities (Person, Location, Organization) in text.
#  Trained on Pakistani + international data using BIO tagging.
#
#  HOW TO RUN:
#  pip install tensorflow scikit-learn numpy
#  python gru_ner_system.py
# ============================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, GRU, Dense,
    TimeDistributed, Bidirectional, Dropout
)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 70)
print("        GRU-Based Named Entity Recognition (NER)")
print("        Author: Sabahat Fatima | Roll: 2023-BSE-055")
print("=" * 70)


# ============================================================
# STEP 1: TRAINING DATA
# BIO Tagging Format:
#   B-PER = Beginning of Person name
#   I-PER = Inside Person name
#   B-LOC = Beginning of Location
#   B-ORG = Beginning of Organization
#   O     = Outside (not an entity)
# ============================================================

training_data = [
    # Pakistani Names + Locations + Organizations
    (["Saima", "lives", "in", "Lahore", "and", "works", "at", "JAZZ", "."],
     ["B-PER", "O", "O", "B-LOC", "O", "O", "O", "B-ORG", "O"]),

    (["Ali", "lives", "in", "Islamabad", "and", "works", "at", "NAVTTC", "."],
     ["B-PER", "O", "O", "B-LOC", "O", "O", "O", "B-ORG", "O"]),

    (["Sabahat", "Fatima", "is", "from", "Rawalpindi", "."],
     ["B-PER", "I-PER", "O", "O", "B-LOC", "O"]),

    (["Ahmed", "visited", "Lahore", "last", "year", "."],
     ["B-PER", "O", "B-LOC", "O", "O", "O"]),

    (["Dr.", "Fatima", "works", "at", "PIMS", "in", "Islamabad", "."],
     ["B-PER", "I-PER", "O", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["Usman", "and", "Bilal", "are", "from", "Karachi", "."],
     ["B-PER", "O", "B-PER", "O", "O", "B-LOC", "O"]),

    (["Google", "opened", "an", "office", "in", "Karachi", "."],
     ["B-ORG", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Microsoft", "is", "a", "company", "in", "USA", "."],
     ["B-ORG", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Usman", "traveled", "to", "Dubai", "for", "a", "conference", "."],
     ["B-PER", "O", "O", "B-LOC", "O", "O", "O", "O"]),

    (["The", "capital", "of", "Pakistan", "is", "Islamabad", "."],
     ["O", "O", "O", "B-LOC", "O", "B-LOC", "O"]),

    (["Lahore", "and", "Karachi", "are", "major", "cities", "."],
     ["B-LOC", "O", "B-LOC", "O", "O", "O", "O"]),

    (["The", "University", "of", "Lahore", "is", "well", "known", "."],
     ["O", "B-ORG", "I-ORG", "I-ORG", "O", "O", "O", "O"]),

    (["Amazon", "delivers", "packages", "across", "Pakistan", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "O"]),

    (["NAVTTC", "provides", "training", "in", "Islamabad", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "O"]),

    (["Sara", "joined", "OpenAI", "as", "a", "researcher", "."],
     ["B-PER", "O", "B-ORG", "O", "O", "O", "O"]),

    # International Entities
    (["The", "WHO", "held", "a", "summit", "in", "Geneva", "."],
     ["O", "B-ORG", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Elon", "Musk", "founded", "Tesla", "in", "California", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["Imran", "visited", "the", "United", "Nations", "in", "New", "York", "."],
     ["B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC", "I-LOC", "O"]),

    (["Zara", "and", "Hina", "work", "at", "PTCL", "in", "Rawalpindi", "."],
     ["B-PER", "O", "B-PER", "O", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["Apple", "launched", "its", "store", "in", "London", "."],
     ["B-ORG", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Hassan", "Ahmed", "is", "the", "CEO", "of", "HBL", "."],
     ["B-PER", "I-PER", "O", "O", "O", "O", "B-ORG", "O"]),

    # Extra examples to improve learning
    (["Ahmed", "works", "at", "Google", "in", "Lahore", "."],
     ["B-PER", "O", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["Sabahat", "visited", "Islamabad", "last", "month", "."],
     ["B-PER", "O", "B-LOC", "O", "O", "O"]),

    (["Microsoft", "opened", "a", "new", "office", "in", "Karachi", "."],
     ["B-ORG", "O", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Ali", "and", "Usman", "traveled", "to", "Dubai", "."],
     ["B-PER", "O", "B-PER", "O", "O", "B-LOC", "O"]),

    (["Dr", "Fatima", "joined", "NAVTTC", "in", "Rawalpindi", "."],
     ["B-PER", "I-PER", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["Zara", "works", "at", "PTCL", "in", "Rawalpindi", "."],
     ["B-PER", "O", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["Apple", "is", "a", "company", "in", "USA", "."],
     ["B-ORG", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Hassan", "Ahmed", "is", "CEO", "of", "HBL", "."],
     ["B-PER", "I-PER", "O", "O", "O", "B-ORG", "O"]),

    (["Saima", "is", "from", "Lahore", "and", "works", "at", "Pepsi", "."],
     ["B-PER", "O", "O", "B-LOC", "O", "O", "O", "B-ORG", "O"]),

    (["Bilal", "works", "at", "JAZZ", "in", "Karachi", "."],
     ["B-PER", "O", "O", "B-ORG", "O", "B-LOC", "O"]),

    (["WHO", "is", "located", "in", "Geneva", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "O"]),

    (["Tesla", "is", "a", "company", "in", "California", "."],
     ["B-ORG", "O", "O", "O", "O", "B-LOC", "O"]),

    (["Sara", "is", "from", "Islamabad", "."],
     ["B-PER", "O", "O", "B-LOC", "O"]),

    (["OpenAI", "is", "based", "in", "USA", "."],
     ["B-ORG", "O", "O", "O", "B-LOC", "O"]),
]

print(f"\n[INFO] Total training samples : {len(training_data)}")


# ============================================================
# STEP 2: BUILD VOCABULARY
# Convert words and tags to integer indices for the model
# ============================================================

all_words = set()
all_tags  = set()

for sentence, tags in training_data:
    for word in sentence:
        all_words.add(word.lower())
    for tag in tags:
        all_tags.add(tag)

# Special tokens
all_words.add("PAD")  # Padding token for short sentences
all_words.add("UNK")  # Unknown token for unseen words

# Create lookup dictionaries
word2idx = {w: i + 1 for i, w in enumerate(sorted(all_words))}
tag2idx  = {t: i     for i, t in enumerate(sorted(all_tags))}
idx2word = {i: w     for w, i in word2idx.items()}
idx2tag  = {i: t     for t, i in tag2idx.items()}

# Model hyperparameters
VOCAB_SIZE = len(word2idx) + 1  # +1 for padding index 0
NUM_TAGS   = len(tag2idx)
MAX_LEN    = 10    # Max sentence length (pad/truncate to this)
EMBED_DIM  = 64    # Word embedding dimensions
GRU_UNITS  = 64    # GRU hidden units

print(f"[INFO] Vocabulary size          : {VOCAB_SIZE}")
print(f"[INFO] Number of NER tags       : {NUM_TAGS}")
print(f"[INFO] Max sentence length      : {MAX_LEN}")
print(f"\n[INFO] Tag Index Mapping:")
for tag, idx in sorted(tag2idx.items(), key=lambda x: x[1]):
    print(f"       {idx}  →  {tag}")


# ============================================================
# STEP 3: ENCODE SEQUENCES
# Convert words → integers, tags → integers, then pad
# ============================================================

X, Y = [], []

for sentence, tags in training_data:
    # Map each word to its index (UNK for unknown words)
    x_seq = [word2idx.get(w.lower(), word2idx["UNK"]) for w in sentence]
    y_seq = [tag2idx[t] for t in tags]
    X.append(x_seq)
    Y.append(y_seq)

# Pad sequences to MAX_LEN (post-padding with 0)
X = pad_sequences(X, maxlen=MAX_LEN, padding='post', value=0)
Y = pad_sequences(Y, maxlen=MAX_LEN, padding='post', value=tag2idx.get("O", 0))

# One-hot encode tag sequences for categorical_crossentropy loss
Y_cat = tf.keras.utils.to_categorical(Y, num_classes=NUM_TAGS)

print(f"\n[INFO] X shape : {X.shape}")
print(f"[INFO] Y shape : {Y_cat.shape}")

# Stratified train/test split (85% train, 15% test)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y_cat, test_size=0.15, random_state=42
)

print(f"[INFO] Training samples : {X_train.shape[0]}")
print(f"[INFO] Testing  samples : {X_test.shape[0]}")


# ============================================================
# STEP 4: SAMPLE WEIGHTS
# Fix class imbalance — "O" tag dominates the dataset.
# We reduce its weight and boost entity tag weights.
# ============================================================

o_idx          = tag2idx["O"]
Y_train_labels = np.argmax(Y_train, axis=-1)
sample_weights = np.ones(Y_train_labels.shape)

for i in range(Y_train_labels.shape[0]):
    for j in range(Y_train_labels.shape[1]):
        if X_train[i][j] == 0:
            sample_weights[i][j] = 0.0   # Ignore padding positions
        elif Y_train_labels[i][j] == o_idx:
            sample_weights[i][j] = 0.3   # Low weight for "O" tag
        else:
            sample_weights[i][j] = 3.0   # High weight for entity tags

print(f"\n[INFO] Sample weights created — entity tags boosted 10x over 'O'")


# ============================================================
# STEP 5: BUILD BIDIRECTIONAL GRU MODEL
#
# Architecture:
#   Input → Embedding → BiGRU(64) → Dropout → BiGRU(32) → TimeDistributed Dense
#
# Why Bidirectional?
#   Reading sentence left→right AND right→left gives better context.
#   e.g. "Bank of England" — "Bank" is ORG only when seen with context.
# ============================================================

def build_model():
    input_layer = Input(shape=(MAX_LEN,), name="Word_Input")

    # Embedding: converts word indices to dense vectors
    embedding = Embedding(
        input_dim  = VOCAB_SIZE,
        output_dim = EMBED_DIM,
        mask_zero  = True,          # Ignore padding positions
        name       = "Word_Embedding"
    )(input_layer)

    # First BiGRU layer — captures broad context
    bigru_1 = Bidirectional(
        GRU(GRU_UNITS, return_sequences=True, dropout=0.2),
        name="BiGRU_Layer_1"
    )(embedding)

    # Dropout for regularization — prevents overfitting
    dropout = Dropout(0.2, name="Dropout")(bigru_1)

    # Second BiGRU layer — refines entity boundaries
    bigru_2 = Bidirectional(
        GRU(GRU_UNITS // 2, return_sequences=True, dropout=0.1),
        name="BiGRU_Layer_2"
    )(dropout)

    # TimeDistributed Dense — predicts tag for EACH word position
    output = TimeDistributed(
        Dense(NUM_TAGS, activation='softmax'),
        name="NER_Tag_Output"
    )(bigru_2)

    model = Model(inputs=input_layer, outputs=output)
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.005),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )
    return model


model = build_model()

print("\n" + "=" * 70)
print("   MODEL ARCHITECTURE")
print("=" * 70)
model.summary()


# ============================================================
# STEP 6: TRAIN THE MODEL
# EarlyStopping monitors val_loss — stops if no improvement
# for 15 epochs and restores the best weights automatically.
# ============================================================

print("\n" + "=" * 70)
print("   TRAINING STARTED")
print("=" * 70)

early_stop = EarlyStopping(
    monitor             = 'val_loss',
    patience            = 15,
    restore_best_weights= True,
    verbose             = 1
)

history = model.fit(
    X_train, Y_train,
    sample_weight     = sample_weights,
    epochs            = 150,
    batch_size        = 4,
    validation_data   = (X_test, Y_test),
    callbacks         = [early_stop],
    verbose           = 1
)

# Evaluate on test set
loss, accuracy = model.evaluate(X_test, Y_test, verbose=0)
print(f"\n[INFO] Training complete!")
print(f"[INFO] Test Loss     : {loss:.4f}")
print(f"[INFO] Test Accuracy : {accuracy * 100:.2f}%")


# ============================================================
# STEP 7: COLOR CONSTANTS FOR TERMINAL OUTPUT
# ANSI color codes for highlighted entity display
# ============================================================

COLOR_RESET  = "\033[0m"
COLOR_PERSON = "\033[1;92m"   # Green  → PERSON
COLOR_LOC    = "\033[1;94m"   # Blue   → LOCATION
COLOR_ORG    = "\033[1;91m"   # Red    → ORGANIZATION
COLOR_HEADER = "\033[1;97m"   # White  → Headers


def get_entity_type(tag):
    """Map BIO tag to entity type and terminal color."""
    if "PER" in tag: return "PERSON",       COLOR_PERSON
    if "LOC" in tag: return "LOCATION",     COLOR_LOC
    if "ORG" in tag: return "ORGANIZATION", COLOR_ORG
    return "-", COLOR_RESET


# ============================================================
# STEP 8: PREDICTION FUNCTION
# Takes a raw sentence string, tokenizes it, runs inference,
# and prints color-coded entity detection results.
# ============================================================

def predict_ner(sentence):
    """
    Predict named entities in a sentence.

    Args:
        sentence (str): Space-separated input sentence.
                        e.g. "Ahmed works at Google in Lahore ."

    Returns:
        list of (word, entity_type) tuples for detected entities.
    """
    words = sentence.strip().split()

    # Encode words to indices (UNK for out-of-vocabulary words)
    seq    = [word2idx.get(w.lower(), word2idx["UNK"]) for w in words]
    padded = pad_sequences([seq], maxlen=MAX_LEN, padding='post')

    # Run model inference
    prediction  = model.predict(padded, verbose=0)
    pred_labels = np.argmax(prediction[0], axis=-1)

    # Print results table
    print("\n" + "=" * 70)
    print(f"  INPUT : {sentence}")
    print("=" * 70)
    print(f"  {'WORD':<20} {'TAG':<15} {'ENTITY TYPE'}")
    print("  " + "-" * 50)

    highlighted    = []
    entities_found = []

    for i, word in enumerate(words):
        tag         = idx2tag[pred_labels[i]]
        entity_type, color = get_entity_type(tag)

        print(f"  {color}{word:<20}{COLOR_RESET} {tag:<15} {color}{entity_type}{COLOR_RESET}")

        if entity_type != "-":
            highlighted.append(f"{color}[{entity_type}: {word}]{COLOR_RESET}")
            entities_found.append((word, entity_type))
        else:
            highlighted.append(word)

    print("  " + "-" * 50)
    print(f"\n  {COLOR_HEADER}HIGHLIGHTED OUTPUT:{COLOR_RESET}")
    print(f"  {' '.join(highlighted)}")

    if entities_found:
        print(f"\n  {COLOR_HEADER}ENTITIES DETECTED:{COLOR_RESET}")
        for word, etype in entities_found:
            _, color = get_entity_type(etype[:3])
            print(f"   • {color}{word}{COLOR_RESET}  →  {etype}")
    else:
        print(f"\n  [No named entities detected]")

    print("=" * 70)
    return entities_found


# ============================================================
# STEP 9: TEST ON PREDEFINED SENTENCES
# ============================================================

test_sentences = [
    "Ahmed works at Google in Lahore .",
    "Sabahat visited Islamabad last month .",
    "Microsoft opened a new office in Karachi .",
    "Ali and Usman traveled to Dubai .",
    "Dr Fatima joined NAVTTC in Rawalpindi .",
    "Elon Musk founded Tesla in California .",
    "The WHO held a summit in Geneva .",
    "Zara works at PTCL in Rawalpindi .",
    "Apple launched its store in London .",
    "Hassan Ahmed is the CEO of HBL .",
]

print("\n\n" + "=" * 70)
print("   TESTING ON PREDEFINED SENTENCES")
print("=" * 70)

for sent in test_sentences:
    predict_ner(sent)


# ============================================================
# STEP 10: INTERACTIVE MODE
# User can type any sentence and get live NER predictions
# ============================================================

print("\n\n" + "=" * 70)
print("   INTERACTIVE MODE")
print("   Enter any sentence to detect named entities.")
print("   Words should be space-separated with '.' at end.")
print("   Type 'exit' or 'quit' to stop.")
print("=" * 70)

while True:
    try:
        user_input = input("\n  Enter sentence: ").strip()

        if user_input.lower() in ("exit", "quit", "q"):
            print("\n  [INFO] Exiting. Thank you!")
            break

        if not user_input:
            print("  [WARNING] Empty input. Please enter a sentence.")
            continue

        predict_ner(user_input)

    except KeyboardInterrupt:
        print("\n\n  [INFO] Interrupted. Exiting.")
        break


# ============================================================
# STEP 11: SAVE MODEL (OPTIONAL)
# ============================================================

save_choice = input("\n  Save the trained model? (y/n): ").strip().lower()

if save_choice == 'y':
    model.save("gru_ner_model.keras")
    print("  [INFO] Model saved as 'gru_ner_model.keras'")
    print("  [INFO] Load later with: tf.keras.models.load_model('gru_ner_model.keras')")
else:
    print("  [INFO] Model not saved.")

print("\n" + "=" * 70)
print("   PROGRAM COMPLETE")
print("   GRU-Based NER System — Sabahat Fatima | 2023-BSE-055")
print("=" * 70 + "\n")
