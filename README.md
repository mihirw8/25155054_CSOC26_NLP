
# Decoder-Only GPT from Scratch | Neural Scaling Laws

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Project-Completed-success)

This repository contains my implementation of a **Decoder-Only GPT** model built completely from scratch in **PyTorch** as part of the **CSOC'26 NLP Capstone Project**.

The project is divided into two levels:

- **Level 1:** Implementation of a Vanilla Decoder-Only Transformer.
- **Level 2:** Reproduction of Neural Scaling Laws for Language Models (Kaplan et al., 2020).

The implementation focuses on understanding every component of the Transformer architecture instead of using pre-built implementations.

---

# Repository Structure

```
RollNo_CSOC26_NLP/

├── Level_1/
│   ├── data/
│   ├── models.py
│   ├── train.py
│   ├── overfit_single_batch.py
│   ├── tiny_gpt.pt
│   └── ...
│
├── Level_2/
│   ├── checkpoints/
│   ├── plots/
│   │   └── scaling_laws.png
│   ├── results/
│   ├── configs.py
│   ├── models.py
│   ├── train_scaling.py
│   ├── plot_scaling.py
│   └── ...
│
├── requirements.txt
└── README.md
```

---

# Level 1 : Decoder-Only GPT

Implemented a complete Decoder-Only Transformer architecture from scratch using PyTorch.

### Components Implemented

- Token Embedding
- Positional Embedding
- Scaled Dot-Product Attention
- Vanilla Multi-Head Self-Attention
- Causal Masking
- Feed Forward Network (FFN)
- Residual Connections
- Layer Normalization
- Decoder Blocks
- Decoder-Only GPT
- Weight Tying
- Autoregressive Text Generation

The model was trained on the Tiny Shakespeare dataset and successfully generated Shakespeare-style text.

---

# Level 2 : Neural Scaling Laws

This level reproduces the core ideas of **Kaplan et al. (2020)** by studying how language model performance scales with increasing model size and training data.

---

## Parameter Scaling Experiment

Three decoder-only GPT models were trained using different model sizes.

| Model | Non-Embedding Parameters |
|------|-------------------------:|
| Tiny | 99,584 |
| Small | 791,296 |
| Medium | 4,732,928 |

The best validation loss from each model was used to fit the parameter scaling law.

---

## Data Scaling Experiment

The Small model was trained using different fractions of the training dataset.

| Training Data | Tokens |
|--------------|-------:|
| 10% | 21,561 |
| 25% | 53,904 |
| 50% | 107,808 |
| 100% | 215,617 |

The best validation loss from each experiment was used to fit the data scaling law.

---

# Experimental Results

## Scaling Exponents

| Quantity | Value |
|----------|------:|
| α (Parameter Scaling) | **0.0464** |
| β (Data Scaling) | **0.0608** |
| γ = α / β | **0.7620** |

---

## Scaling Law Plots

<p align="center">
<img src="Level_2/plots/scaling_laws.png" width="900">
</p>

---

# Running the Project

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train Decoder-Only GPT

```bash
#From DecodeOnlyGPT level one
python train_scaling.py
```

---

## Run Scaling Law Experiments

```bash
#From level 2
python train_scaling.py
```

---

## Generate Scaling Law Plots

```bash
#From level 2
python plot_scaling.py
```

---

# Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib

---

# References

1. Ashish Vaswani et al.
   **Attention Is All You Need**
   NeurIPS 2017.

2. Jared Kaplan et al.
   **Scaling Laws for Neural Language Models**
   arXiv:2001.08361 (2020).

---

# Learning Outcomes

Through this project, I gained practical experience with:

- Building a Transformer architecture completely from scratch.
- Implementing Vanilla Multi-Head Self-Attention.
- Understanding causal masking and autoregressive language modeling.
- Implementing weight tying.
- Training decoder-only GPT models.
- Performing parameter scaling experiments.
- Performing data scaling experiments.
- Fitting scaling laws using log-log regression.
- Visualizing scaling behaviour using Matplotlib.

---

# Future Improvements

- Larger Transformer models
- Longer training schedules
- Better text generation quality
- Mixed precision training
- Larger datasets
- Additional scaling law experiments