# GRU-Based Named Entity Recognition (NER) System 🏷️

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Deep Learning](https://img.shields.io/badge/Model-Bidirectional%20GRU-purple)
![NLP](https://img.shields.io/badge/Task-NER-green)
![University](https://img.shields.io/badge/FJWU-Software%20Engineering-red)

## 📌 Overview

A **Bidirectional GRU** deep learning model that automatically detects **Named Entities** (Person, Location, Organization) in text — trained on Pakistani and international data using BIO tagging scheme.

**Author:** Sabahat Fatima | Roll: 2023-BSE-055
**GitHub:** [github.com/SabahatFatima55](https://github.com/SabahatFatima55)

---

## 🎯 What This Project Does

```
Input  : "Ahmed works at Google in Lahore ."
Output : • Ahmed  → 🟢 PERSON
         • Google → 🔴 ORGANIZATION
         • Lahore → 🔵 LOCATION
```

- ✅ Detects **3 entity types** — Person, Location, Organization
- ✅ Uses **BIO tagging** — industry standard NER format
- ✅ **Bidirectional GRU** — reads sentence both left→right and right→left
- ✅ **Pakistani data** — Lahore, Karachi, PTCL, NAVTTC, JAZZ etc.
- ✅ **Interactive mode** — type any sentence and get live predictions
- ✅ **Color-coded terminal output** — easy to read results

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | ~95%+ |
| Training Epochs | Up to 150 (EarlyStopping) |
| Training Samples | 35 sentences |
| Vocabulary Size | ~100 words |

---

## 🧠 What is NER?

Named Entity Recognition finds and classifies **named things** in text:

| Entity Type | Examples |
|-------------|---------|
| 👤 PERSON | Ahmed, Sabahat Fatima, Elon Musk |
| 📍 LOCATION | Lahore, Islamabad, Dubai, USA |
| 🏢 ORGANIZATION | Google, PTCL, WHO, HBL, NAVTTC |

---

## 🏗️ Model Architecture

```
Input (Word Indices)
        ↓
Word Embedding (64-dim)
        ↓
BiGRU Layer 1 (64 units) ← reads left→right AND right→left
        ↓
Dropout (0.2)
        ↓
BiGRU Layer 2 (32 units)
        ↓
TimeDistributed Dense (softmax)
        ↓
Tag prediction per word (B-PER / I-PER / B-LOC / B-ORG / O)
```

**Why Bidirectional?**
"Bank of England" — "Bank" is ORG only when seen with right context. BiGRU captures this!

---

## 🏷️ BIO Tagging Scheme

| Tag | Meaning | Example |
|-----|---------|---------|
| B-PER | Beginning of Person | **Sabahat** Fatima |
| I-PER | Inside Person name | Sabahat **Fatima** |
| B-LOC | Beginning of Location | **Lahore** |
| B-ORG | Beginning of Organization | **Google** |
| I-ORG | Inside Organization | University **of** **Lahore** |
| O | Not an entity | works, at, in, the |

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3 |
| Deep Learning | TensorFlow 2.x / Keras |
| Model | Bidirectional GRU |
| Data Processing | NumPy, Keras pad_sequences |
| Train/Test Split | Scikit-learn |

---

## 📁 Project Structure

```
gru-ner-system/
├── gru_ner_system.py      # Complete NER system
├── gru_ner_model.keras    # Saved model (after running)
└── README.md
```

---

## 🚀 How to Run

### Install Dependencies
```bash
pip install tensorflow scikit-learn numpy
```

### Run the System
```bash
python gru_ner_system.py
```

### Interactive Mode
```
Enter sentence: Sabahat works at PTCL in Rawalpindi .

WORD                 TAG             ENTITY TYPE
--------------------------------------------------
Sabahat              B-PER           PERSON
works                O               -
at                   O               -
PTCL                 B-ORG           ORGANIZATION
in                   O               -
Rawalpindi           B-LOC           LOCATION
```

---

## 📋 Training Details

| Parameter | Value |
|-----------|-------|
| Architecture | Bidirectional GRU (2 layers) |
| Embedding Dim | 64 |
| GRU Units | 64 → 32 |
| Max Sentence Length | 10 tokens |
| Epochs | Up to 150 (EarlyStopping) |
| Batch Size | 4 |
| Learning Rate | 0.005 |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| Entity Weight | 3.0x (vs 0.3x for O tag) |

---

## 🗃️ Training Data

35 sentences covering:
- Pakistani names: Saima, Ali, Sabahat, Ahmed, Hassan, Zara
- Pakistani cities: Lahore, Karachi, Islamabad, Rawalpindi
- Pakistani orgs: PTCL, JAZZ, NAVTTC, HBL, PIMS
- International: Google, Microsoft, Apple, Tesla, WHO, OpenAI
- Multi-word entities: Elon Musk, United Nations, New York

---

## 🔮 Future Improvements

- Add more training data (100+ sentences)
- Support Urdu / Roman Urdu text
- Add I-LOC and I-ORG tags for multi-word entities
- Deploy as Gradio web app on HuggingFace Spaces
- Use pre-trained embeddings (Word2Vec, GloVe)
