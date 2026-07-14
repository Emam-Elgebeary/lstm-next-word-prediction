# Next Word Prediction with LSTM

A simple project that builds a **Next Word Prediction** model using an **LSTM** network built with PyTorch, trained on text data from the **WikiText-2** dataset.

## Overview

The core idea: feed the model a sequence of 3 consecutive words, and it tries to predict the 4th word that should come next.

## Project Steps

1. **Load Dataset**
   Downloads the `train.txt` file from the WikiText-2 dataset directly from the internet using `requests`.

2. **Text Cleaning and Preprocessing**
   - Converts the text to lowercase.
   - Removes any characters that aren't letters or whitespace using Regular Expressions.

3. **Tokenization and Build Vocabulary**
   - Splits the text into words.
   - Builds `word2idx` and `idx2word` dictionaries to map each word to an integer and vice versa.

4. **Create Training Sequences**
   - Each training sample = 3 consecutive words (input) + the 4th word (target).

5. **Convert Text Sequences to Numerical Data**
   - Converts the words in each sequence to indices using `word2idx`.
   - Converts them into PyTorch tensors (`X`, `Y`).

6. **Define LSTM Model**
   The model (`NextWordModel`) consists of:
   - **Embedding layer**: maps word indices to dense vectors.
   - **LSTM layer**: captures the sequential relationship between words.
   - **Fully connected layer**: outputs a probability distribution over the vocabulary for the next word.

7. **Initialize Model and Training Loop**
   - Uses `CrossEntropyLoss` as the loss function.
   - Uses the `Adam` optimizer with a learning rate of `0.001`.
   - Trains for 5 epochs.

8. **Next Word Prediction**
   The `predict(text)` function takes a sentence, uses its last 3 words, and predicts the most likely next word. If none of the words are found in the vocabulary, it returns `"unknown"`.

## Requirements

```bash
pip install torch requests
```

## How to Run

1. Run the cells in order from top to bottom (load data → clean → build model → train).
2. After training, try a prediction:

```python
predict("the man")
```

## Notes & Suggested Improvements

- **Training speed**: The model currently trains sample-by-sample in a Python loop, which is slow; using a `DataLoader` with batching would significantly speed up training.
- **Vocabulary size**: There's no cap on vocabulary size, which can make the model large and slow on bigger datasets.
- **No validation**: There's no evaluation/validation step to check whether the model is overfitting or genuinely learning.
- **Out-of-vocabulary (OOV) handling**: Words not found in `word2idx` are currently just skipped instead of being mapped to a special `<unk>` token.
- Adding padding and an `<unk>` token would help the model handle short sentences or unseen words more gracefully.

## File Structure

```
QuizProject_NN.ipynb   # Main notebook containing all the code
README.md              # This file
```
