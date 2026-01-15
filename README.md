# Generative Sentinel: VAE for Fraud Detection

![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red) ![Status](https://img.shields.io/badge/Status-Complete-green)

> **A semi-supervised Deep Learning system that uses Variational Autoencoders (VAEs) to detect financial fraud by learning the latent manifold of normal transactions.**

## 📌 Overview
Standard classifiers struggle with fraud detection because fraud examples are rare (class imbalance). This project uses a **Generative Approach**: instead of learning what fraud looks like, the model learns to reconstruct "normal" behavior perfectly. When it encounters fraud, the **Reconstruction Error** spikes, flagging the anomaly.

## 🔧 Tech Stack
* **Framework:** PyTorch
* **Architecture:** Variational Autoencoder (VAE) with Reparameterization Trick
* **Loss Function:** ELBO (MSE + KL Divergence)
* **Data:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## 📊 Results
* **Recall:** ~84% (Successfully identified majority of fraud cases).
* **Method:** Thresholding reconstruction error at >95th percentile of normal data.

## 🚀 How to Run
1.  Clone the repo:
    ```bash
    git clone [https://github.com/YOUR_USERNAME/vae_fraud_detection.git](https://github.com/YOUR_USERNAME/vae_fraud_detection.git)
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Download `creditcard.csv` from Kaggle and place it in a `data/` folder.
4.  Run the training script:
    ```bash
    python train_vae.py
    ```