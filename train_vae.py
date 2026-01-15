import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 20
LATENT_DIM = 2
INPUT_DIM = 29  # The dataset has 30 columns, but we drop Time and Class
SEED = 42

torch.manual_seed(SEED)

def load_and_preprocess_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    # Drop 'Time' as it's not a useful feature for this specific architecture
    data = df.drop(['Time'], axis=1)
    
    # Separate Normal vs Fraud
    # Class 0 = Normal, Class 1 = Fraud
    normal_data = data[data['Class'] == 0].drop(['Class'], axis=1)
    fraud_data = data[data['Class'] == 1].drop(['Class'], axis=1)
    
    # Scale the data (Crucial for VAEs)
    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_data)
    fraud_scaled = scaler.transform(fraud_data)
    
    # Convert to PyTorch Tensors
    train_tensor = torch.FloatTensor(normal_scaled)
    fraud_tensor = torch.FloatTensor(fraud_scaled)
    
    print(f"Normal Data Shape: {train_tensor.shape}")
    print(f"Fraud Data Shape: {fraud_tensor.shape}")
    
    return train_tensor, fraud_tensor

# --- THE VAE MODEL ---
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(VAE, self).__init__()
        
        # Encoder
        self.fc1 = nn.Linear(input_dim, 16)
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)
        
        # Decoder
        self.fc3 = nn.Linear(latent_dim, 16)
        self.fc4 = nn.Linear(16, input_dim)
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h1 = torch.relu(self.fc1(x))
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        z = self.reparameterize(mu, logvar)
        h3 = torch.relu(self.fc3(z))
        recon_x = self.fc4(h3)
        return recon_x, mu, logvar

# --- LOSS FUNCTION (ELBO) ---
def loss_function(recon_x, x, mu, logvar):
    # Reconstruction loss (how bad is the copy?)
    MSE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    
    # KL Divergence (regularization to keep latent space normal)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return MSE + KLD

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Load Data
    train_data, fraud_data = load_and_preprocess_data('data/creditcard.csv')
    
    # Create DataLoader for batching
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Initialize Model
    model = VAE(INPUT_DIM, LATENT_DIM)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 3. Training Loop
    print("\n--- Starting Training (Normal Data Only) ---")
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_idx, data in enumerate(train_loader):
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(data)
            loss = loss_function(recon_batch, data, mu, logvar)
            loss.backward()
            total_loss += loss.item()
            optimizer.step()
            
        if epoch % 5 == 0:
            print(f"Epoch {epoch} | Average Loss: {total_loss / len(train_loader.dataset):.4f}")

    # 4. Evaluation / Anomaly Detection
    print("\n--- Detecting Anomalies ---")
    model.eval()
    
    with torch.no_grad():
        # Get reconstruction error for NORMAL data (to set a baseline)
        recon_norm, _, _ = model(train_data)
        # Calculate error per row (Mean Squared Error)
        error_norm = torch.mean((train_data - recon_norm)**2, dim=1).numpy()
        
        # Get reconstruction error for FRAUD data
        recon_fraud, _, _ = model(fraud_data)
        error_fraud = torch.mean((fraud_data - recon_fraud)**2, dim=1).numpy()

    # 5. Visualization (The "Money Shot")
    plt.figure(figsize=(10, 6))
    
    # Plot histogram of Normal errors (Green)
    sns.histplot(error_norm, bins=50, kde=True, color='green', label='Normal', alpha=0.6)
    
    # Plot histogram of Fraud errors (Red)
    sns.histplot(error_fraud, bins=50, kde=True, color='red', label='Fraud', alpha=0.6)
    
    # Determine a threshold (e.g., 95th percentile of normal data)
    threshold = np.percentile(error_norm, 95)
    plt.axvline(threshold, color='black', linestyle='--', label=f'Threshold ({threshold:.2f})')
    
    plt.title("Reconstruction Error Distribution: VAE Anomaly Detection")
    plt.xlabel("Reconstruction Error (MSE)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.xlim(0, 10) # Zoom in to see the separation
    
    # Save the plot
    plt.savefig('anomaly_detection_results.png')
    print("Plot saved as 'anomaly_detection_results.png'")
    
    # 6. Print Stats
    tp = (error_fraud > threshold).sum()
    fn = (error_fraud <= threshold).sum()
    recall = tp / (tp + fn)
    print(f"\nResults using Threshold {threshold:.4f}:")
    print(f"Fraud Caught (True Positives): {tp}/{len(error_fraud)}")
    print(f"Fraud Missed (False Negatives): {fn}")
    print(f"Recall Rate: {recall:.2%}")