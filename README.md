# Naive Bayes Spam Classifier — MLE vs. MAP

**CS 512 Machine Learning · Homework 1 · Seyed Erfan Kahani**

A **multinomial Naive Bayes** spam filter implemented **from scratch with NumPy**. It compares maximum likelihood (MLE) and MAP (Laplace-smoothed) parameter estimates on a bag-of-words email dataset.

📓 **Notebook:** [`naive_bayes_spam_classifier.ipynb`](naive_bayes_spam_classifier.ipynb)

## Results (validation set, 260 emails)

| Estimator | Accuracy | Errors |
|---|---|---|
| MLE | 50.00% | 130 / 260 |
| **MAP, Laplace α = 1** | **97.31%** | **7 / 260** |

**Why MLE fails:** 278 words never appear in the non-spam training emails, and 378 never appear in the spam ones. Their MLE probability is 0, so $\log 0 = -\infty$. Every validation email contains words from both groups, so both class scores become −∞, the tie goes to non-spam, and the accuracy collapses to 50%. Laplace smoothing adds one pseudo-count per word and removes the problem.

**Most discriminative words:** the 5 vocabulary entries with the largest $|\log(\theta_{spam}/\theta_{non\text{-}spam})|$ (indices 29, 47, 88, 123, 210) all point to **non-spam**.

## What's inside

- **Q3:** a likelihood plot showing that more data (N = 100 vs. N = 10) gives a much sharper likelihood around the same MLE.
- **Q4:**
  - (a) class balance: the training set is 50% spam
  - (c) MLE classifier
  - (d) MAP classifier
  - (e) the most discriminative words

<p align="center"><img src="images/likelihood.png" width="520"></p>

## Data

Bag-of-words counts over a **2,500-word vocabulary**, with labels `1` = spam and `0` = non-spam.

| File | Rows |
|---|---|
| `data/train-features.txt`, `data/train-labels.txt` | 700 emails (350 spam) |
| `data/val-features.txt`, `data/val-labels.txt` | 260 emails |

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook naive_bayes_spam_classifier.ipynb
```

Run all cells. The notebook reads the data from the `data/` folder next to it.
