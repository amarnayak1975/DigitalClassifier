# PyTorch Digit Classifier — Streamlit

A Streamlit app that trains a handwritten-digit classifier using PyTorch.

## Requirements
- Python 3.9+
- A Kaggle-style MNIST `train.csv`: one label column (named `label`, or first column), followed by exactly 784 pixel columns.

## Install and run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL shown in the terminal, then upload `train.csv`.

## Features
- 80/20 training-validation split
- Adjustable learning rate, epochs, batch size, and hidden layer sizes
- PyTorch `nn.Sequential` model with ReLU activations
- Adam optimizer and `CrossEntropyLoss`
- Automatic CUDA use when available, otherwise CPU
- Training/validation loss and accuracy charts
- Selectable validation image with predicted digit and class probabilities
- Download trained model weights as `digit_classifier.pth`

## Architecture
`784 -> hidden layer 1 -> hidden layer 2 -> 10`

The network returns logits. `CrossEntropyLoss` internally applies the appropriate log-softmax calculation, so a softmax layer is not added to the model's final layer.
