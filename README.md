# 📧 Spam Detection using Naive Bayes with Probability Calibration (From Scratch)

## 📚 Overview

This project implements a **Naive Bayes text classification system from scratch** to classify emails as **Spam** or **Not Spam (Ham)** using **probability theory and Bayesian reasoning**.

The primary goal of this project is **conceptual mastery**, not library usage.
Every step — from vocabulary construction to probability calibration — is implemented manually to deeply understand **how probabilistic machine learning models work internally**.

In addition to prediction, the project evaluates **how honest the model’s predicted probabilities are** using **calibration (reliability) analysis**.

---

## 🧠 Key Concepts Demonstrated

| Concept                       | Meaning                                             |
| ----------------------------- | --------------------------------------------------- |
| **Bayes’ Rule**               | Updates belief about a class after seeing data      |
| **Likelihood vs Probability** | Measures how well data supports a model             |
| **Naive Bayes Assumption**    | Words are conditionally independent given the class |
| **Laplace Smoothing**         | Prevents zero probability for unseen words          |
| **Log Probabilities**         | Avoids numerical underflow                          |
| **Loss vs Probability**       | Lower loss ⇒ higher confidence                      |
| **Probability Calibration**   | Checks confidence honesty                           |

---

## 🔁 End-to-End Flow

```
Email Data
 → Vocabulary Construction
 → Class-wise Word Counting
 → Smoothing
 → Likelihood Estimation
 → Log-Space Scoring
 → Probability Normalization
 → Class Probabilities
 → Binning
 → Calibration Analysis
```

---

## 🧩 Methodology (Step-by-Step)

### 1️⃣ Vocabulary Construction

* All unique words are collected **without using class labels**
* Common stopwords are intentionally ignored
* Prevents data leakage and bias

---

### 2️⃣ Class-Conditional Word Counts

Two separate models are built:

* Spam model
* Not-spam (Ham) model

Each model counts **only the words appearing in its own class**.

Unseen words initially have count:
$$
\text{count}(w) = 0
$$
---

### 3️⃣ Smoothing (Zero-Probability Fix)

To avoid zero probabilities:
$$
\text{count}(w) \leftarrow \text{count}(w) + 1
$$

This ensures:

* No undefined probabilities
* Unseen words are allowed but penalized

---

### 4️⃣ Likelihood Estimation

For each word ( w ) and class ( c ):
$$
P(w \mid c) = \frac{\text{count}(w, c)}{\sum_{w' \in V} \text{count}(w', c)}
$$

where ( V ) is the vocabulary.

---

### 5️⃣ Naive Bayes Model

For an email represented as words $( w_1, w_2, \dots, w_n )$:

$$
P(c \mid w_1, \dots, w_n)
\propto
P(c) \prod_{i=1}^{n} P(w_i \mid c)
$$

---

### 6️⃣ Why Log Is Used

Multiplying many small probabilities causes **numerical underflow**.

So computation is done in log space:

$$ \log P(c \mid w_1, \dots, w_n) = \log P(c) + \sum_{i=1}^{n} \log P(w_i \mid c) $$


This:

* prevents underflow
* converts multiplication into addition
* preserves relative evidence

---

### 7️⃣ Scoring an Email (Loss Space)

The negative log-likelihood (loss) for class $c$ is:

$$
\mathcal{L}(c) = -\log P(c) - \sum_{i=1}^{n} \log P(w_i \mid c)
$$


Lower loss ⇒ stronger evidence for the class.

---

### 8️⃣ Converting Loss to Probability (Softmax)

Class confidence is obtained by normalizing:

$$
P(c \mid \text{email})
=
\frac{e^{-\mathcal{L}(c)}}
{\sum_{c^\prime} e^{-\mathcal{L}(c^\prime)}}
$$


This produces:

* valid probabilities in ( [0,1] )
* values that sum to 1

---

## 📊 Probability Calibration (Reliability Analysis)

### Why Calibration?

A model can be accurate but:

* **overconfident**
* **underconfident**

Calibration checks whether:
$$
\text{Predicted Probability} \approx \text{Empirical Accuracy}
$$

---

### Binning Strategy

Predicted probabilities are grouped into bins:

```
[0.00 – 0.33), [0.33 – 0.66), [0.66 – 1.00]
```

For each bin:

* Average predicted probability
* Actual accuracy

---

### Interpretation

* **Underconfident**:
  $$
  \text{Accuracy} > \text{Average Predicted Probability}
  $$

* **Overconfident**:
  $$
  \text{Accuracy} < \text{Average Predicted Probability}
  $$

Empty bins are ignored.

---

## 🎯 What This Project Shows

* Correct Bayesian reasoning
* Proper use of log and exponential functions
* Clear separation between loss and probability
* Confidence is always **conditional on data**
* Calibration is essential for trustworthy ML systems

---

## 🛠️ Tech Stack

* Python
* Core math (`log`, `exp`)
* No ML libraries used for modeling

---

## 📌 Project Status

✔ Implemented fully from scratch
✔ Conceptually verified
✔ Calibration logic validated

---

## 🙋 About This Project

This project is part of my **machine learning learning journey**, focused on **building strong theoretical foundations** before moving to advanced models.

**Learn → Implement → Debug → Understand → Document**

---

## ⭐ Support

If you find this project helpful, consider giving the repository a **star** ⭐
It supports and motivates my ML journey.

GitHub Profile:
👉 [https://github.com/DolaSreecharan](https://github.com/DolaSreecharan)

