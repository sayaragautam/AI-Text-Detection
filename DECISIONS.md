# Our decisions and why

Short answers to questions about our choices. All numbers come from `notebooks/02_modeling.ipynb`.

## Problem and data

**Why this problem?**
AI-written text is now common in essays and articles, and people want a quick way to check. Each text has a clear label (human or AI), so this is a supervised classification problem (Track A).

**Why this dataset?**
- It is public and large (over 110,000 texts).
- It is already labelled and split into train and test.
- It is perfectly balanced: 50% human, 50% AI.

**Why not collect our own data?**
Collecting thousands of reliably labelled human and AI texts ourselves would take weeks. Our project focuses on the ML workflow, not on data collection.

## Cleaning

**Why remove texts under 20 characters?**
A text like "Keep on going" has almost no writing style to learn from. These were less than 0.4% of the data. Our app also asks for at least 20 characters, so training matches how the app is used.

**Why didn't you remove stopwords?**
Small words like "the", "and" and "however" are part of a writing style, and style is what separates AI from human text. TF-IDF already gives less weight to words that appear in almost every text.

**Did you check for data leakage?**
Yes:
- There are no duplicate texts.
- No text appears in both train and test.
- TF-IDF is fitted on the training data only.
- `C` was tuned on a validation set taken from the training data, so the test set was used only once, at the end.

## Features

**Why TF-IDF?**
Models need numbers, not words. TF-IDF gives each word a score:
- high if the word is frequent in this text,
- low if the word appears in almost every text.

Our course data was already numbers (tables), so this is the one extra step we needed because our data is text.

**Why word pairs (`ngram_range=(1, 2)`)?**
Pairs like "in conclusion" capture writing style better than single words.

**Why only 20,000 features?**
Keeping the 20,000 most common words and pairs keeps the model small (under 1 MB) and fast. Very rare words don't help much.

**Why no StandardScaler?**
TF-IDF values are already on the same scale (0 to 1), so there is nothing to scale.

## Models

**Why a baseline?**
It shows what "no learning" scores. Always guessing the most common label gets 49.99%, so our 92.22% shows the model really learned something.

**Why Decision Tree, KNN and Logistic Regression?**
These are the classification models from our course:

| Model | Test accuracy | Notes |
|---|---:|---|
| Decision Tree (max_depth = 20) | 78.10% | Each split looks at one word, so with 20,000 words it can only use a few of them |
| KNN (k = 15) | 85.86% | Must compare each text with all 90,000 training texts, so prediction is very slow |
| Logistic Regression (C = 1) | 91.85% | Uses every word at once (one weight per word), and is fast |

**Why Logistic Regression for the final model?**
1. It has the best accuracy.
2. It gives a **probability** (`predict_proba`), for example "87% AI", which we show in the app.
3. Each word gets a weight (`coef_`), so we can see which words point to AI or to human writing.
4. It is fast to train and to predict.

**Why not a neural network?**
It would be slower and harder to explain. The project guide says deep learning gets no extra marks by itself, and Logistic Regression already reaches about 92%.

**Why max_depth = 20 for the Decision Tree?**
Without a limit, the tree keeps growing until it memorises the training data (overfitting). A limit keeps it smaller.

**Why k = 15 for KNN?**
A small k is noisy, because one odd neighbour can change the answer. A bigger k takes a vote over more neighbours, so it is more stable.

## Tuning

**What is C?**
C is the inverse of regularisation strength:
- small C = strong regularisation = simpler model (may underfit);
- big C = weak regularisation = more complex model (may overfit).

**How did you choose C = 10?**
We split the training data into 80% train and 20% validation, and tried five values:

| C | Train accuracy | Validation accuracy |
|---|---:|---:|
| 0.01 | 80.54% | 80.87% |
| 0.1 | 88.95% | 88.25% |
| 1 | 94.19% | 92.00% |
| **10** | 97.22% | **92.48%** |
| 100 | 97.76% | 91.97% |

- Small C underfits: both scores are low.
- At C = 100, train accuracy goes up but validation accuracy drops, so the model starts to overfit.
- C = 10 has the best validation accuracy.

## Evaluation

**Why accuracy?**
The classes are 50/50, so accuracy is not misleading (no accuracy paradox). Both mistakes (calling a human text AI, or an AI text human) are equally bad for our users. We also report precision, recall and F1, and they all agree (about 0.92).

**Why is the baseline's F1 (0.667) higher than you'd expect?**
The baseline says "AI" for every text, so it finds every AI text (recall = 1) but is wrong half the time. That is why we look at accuracy first.

**What does the model get wrong?**
- **Short texts:** 85% accuracy for texts of 20 words or fewer, 99% for texts over 400 words.
- **Formal human writing** (like research abstracts) can look like AI.
- **Casual or creative AI writing** can look human.

## App

**Why Streamlit?**
It is the simplest way to build a web app in pure Python, it is one of the options in the project guide, and it deploys for free.

**What does the app show?**
- The prediction.
- Both probabilities (human % and AI %).
- A confidence level: High if the stronger probability is 90% or more, Medium if 70% or more, otherwise Low.
- A warning for short texts, because of what our error analysis found.

**Why save the whole pipeline?**
The saved file contains both TF-IDF and the model, so the app turns new text into numbers in exactly the same way as in training.

## Limitations and ethics

- The model learned from one dataset. Newer AI tools may write differently.
- It only looks at which words are used, not at meaning.
- A prediction is not proof. It should never be the only reason to accuse a student or writer of using AI.
