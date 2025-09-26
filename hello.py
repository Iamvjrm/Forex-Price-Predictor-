import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from ta.trend import SMAIndicator, MACD, ADXIndicator
from ta.volatility import BollingerBands
from ta.momentum import RSIIndicator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuration
LOOKBACK = 60  # 15 hours of historical data
PREDICT_STEPS = 16  # 4 hours into future
BATCH_SIZE = 32
EPOCHS = 200
HIDDEN_SIZE = 128
NUM_LAYERS = 3

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load and preprocess data
df = pd.read_csv(r'C:/Users/VIJAY/OneDrive/Documents/Microsoft VS Code/Workspace/EURUSD_2025-04-10-00_00.csv', parse_dates=['date'])
df.set_index('date', inplace=True)

# Calculate technical indicators
df['RSI'] = RSIIndicator(df['close'], window=14).rsi()
macd = MACD(df['close'])
df['MACD'] = macd.macd()
df['MACD_signal'] = macd.macd_signal()
df['SMA20'] = SMAIndicator(df['close'], window=20).sma_indicator()
bb = BollingerBands(df['close'], window=20)
df['BB_upper'] = bb.bollinger_hband()
df['BB_middle'] = bb.bollinger_mavg()
df['BB_lower'] = bb.bollinger_lband()
df['ADX'] = ADXIndicator(df['high'], df['low'], df['close'], window=14).adx()

# Clean data
df = df.dropna()
features = ['open', 'high', 'low', 'close', 'RSI', 'MACD', 'MACD_signal', 
           'SMA20', 'BB_upper', 'BB_middle', 'BB_lower', 'ADX']
df = df[features]

# Normalization
scaler = MinMaxScaler(feature_range=(-1, 1))
scaled_data = scaler.fit_transform(df)

# Sequence creation
def create_sequences(data, lookback, predict_steps):
    X, y = [], []
    for i in range(len(data)-lookback-predict_steps):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback:i+lookback+predict_steps, 3])  # Close price at index 3
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, LOOKBACK, PREDICT_STEPS)

# Train-test split
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Generate test dates
test_sample_indices = np.arange(train_size, len(X))
test_dates = []
for j in test_sample_indices:
    start = j + LOOKBACK
    end = start + PREDICT_STEPS
    test_dates.extend(df.index[start:end])
test_dates = pd.to_datetime(test_dates)

# PyTorch Dataset
class ForexDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = ForexDataset(X_train, y_train)
test_dataset = ForexDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# LSTM Model
class LSTMForex(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_steps):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_steps)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # Last timestep
        return self.fc(out)

model = LSTMForex(input_size=len(features),
                 hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS,
                 output_steps=PREDICT_STEPS).to(device)

# Training setup
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)

# Training loop
best_loss = float('inf')
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    # Validation
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for X_test_batch, y_test_batch in test_loader:
            X_test_batch, y_test_batch = X_test_batch.to(device), y_test_batch.to(device)
            outputs = model(X_test_batch)
            test_loss += criterion(outputs, y_test_batch).item()
    
    avg_train = train_loss / len(train_loader)
    avg_test = test_loss / len(test_loader)
    scheduler.step(avg_test)
    
    if avg_test < best_loss:
        best_loss = avg_test
        torch.save(model.state_dict(), 'best_model.pth')
    
    print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train:.6f} | Test Loss: {avg_test:.6f}')

# Load best model
model.load_state_dict(torch.load('best_model.pth'))

# Prediction functions
def inverse_scale_preds(preds, scaler, feature_index=3):
    n_samples = preds.shape[0]
    n_steps = preds.shape[1] if len(preds.shape) > 1 else 1
    dummy = np.zeros((n_samples * n_steps, len(features)))
    dummy[:, feature_index] = preds.ravel()
    inverted = scaler.inverse_transform(dummy)[:, feature_index]
    return inverted.reshape(n_samples, n_steps)

# Generate predictions
model.eval()
with torch.no_grad():
    test_preds = model(torch.as_tensor(X_test, dtype=torch.float32).to(device)).cpu().numpy()

# Inverse scaling
y_test_actual = inverse_scale_preds(y_test, scaler)
test_preds_actual = inverse_scale_preds(test_preds, scaler)

# Generate predictions
model.eval()
with torch.no_grad():
    test_preds = model(torch.as_tensor(X_test, dtype=torch.float32).to(device)).cpu().numpy()

# Calculate metrics
mae = mean_absolute_error(y_test_actual.ravel(), test_preds_actual.ravel())
rmse = np.sqrt(mean_squared_error(y_test_actual.ravel(), test_preds_actual.ravel()))
r2 = r2_score(y_test_actual.ravel(), test_preds_actual.ravel())

print("\nModel Performance Metrics:")
print(f"Test MAE: {mae:.4f}")
print(f"Test RMSE: {rmse:.4f}")
print(f"Test R²: {r2:.4f}")

# Directional accuracy
close_min = scaler.data_min_[features.index('close')]
close_max = scaler.data_max_[features.index('close')]
last_close_scaled = X_test[:, -1, features.index('close')]
last_close_actual = (last_close_scaled + 1) / 2 * (close_max - close_min) + close_min
last_close_actual = last_close_actual.reshape(-1, 1)

actual_directions = y_test_actual > last_close_actual
predicted_directions = test_preds_actual > last_close_actual
direction_accuracy = np.mean(actual_directions == predicted_directions)

print(f"Directional Accuracy: {direction_accuracy * 100:.2f}%")

# Future predictions
future_preds = []
current_sequence = torch.as_tensor(scaled_data[-LOOKBACK:], dtype=torch.float32).to(device)

for _ in range(PREDICT_STEPS):
    with torch.no_grad():
        pred = model(current_sequence.unsqueeze(0))[0, 0].item()
    
    # Update sequence
    new_seq = current_sequence.cpu().numpy()
    new_seq = np.roll(new_seq, -1, axis=0)
    new_seq[-1] = new_seq[-2]
    new_seq[-1, 3] = pred
    current_sequence = torch.as_tensor(new_seq, dtype=torch.float32, device=device)
    future_preds.append(pred)

future_preds_actual = inverse_scale_preds(np.array(future_preds).reshape(1, -1), scaler)

# Plotting
plt.figure(figsize=(16, 8))
plt.plot(df.index[-200:], df['close'][-200:], label='Historical Prices')
plt.plot(test_dates, y_test_actual.ravel(), label='Actual Prices')
plt.plot(test_dates, test_preds_actual.ravel(), label='Predicted Prices')

# Future dates
last_date = df.index[-1]
future_dates = pd.date_range(start=last_date, periods=PREDICT_STEPS+1, freq='15min')[1:]
plt.plot(future_dates, future_preds_actual.ravel(), 'r--', label='Future Predictions')

plt.title('EURUSD 15min Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()