# Importing necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN

# Load the dataset
dataset = pd.read_csv('Google_Stock_Price.csv')
print(dataset.head())

# Using only the 'Open' column for simplicity
data = dataset[['Open']].values

# Feature scaling (normalizing data between 0 and 1)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Prepare training data
x_train = []
y_train = []
for i in range(60, len(scaled_data)):
    x_train.append(scaled_data[i-60:i, 0])
    y_train.append(scaled_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Building the RNN model
model = Sequential()
model.add(SimpleRNN(units=50, activation='tanh', return_sequences=False, input_shape=(x_train.shape[1], 1)))
model.add(Dense(units=1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Training the model
model.fit(x_train, y_train, epochs=20, batch_size=32, verbose=1)

# Predicting the next day's stock price
last_60_days = scaled_data[-60:]
X_test = np.array([last_60_days])
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

predicted_price = model.predict(X_test)
predicted_price = scaler.inverse_transform(predicted_price)

print("\nPredicted next day stock price:", predicted_price[0][0])

# Compare with last actual price
actual_last_price = data[-1][0]
print("Last actual stock price:", actual_last_price)

if predicted_price[0][0] > actual_last_price:
    print("\n📈 The stock price is expected to INCREASE on the next day.")
else:
    print("\n📉 The stock price is expected to DECREASE on the next day.")

# Plotting the results
plt.plot(data, color='blue', label='Actual Google Stock Price')
plt.axhline(y=predicted_price[0][0], color='red', linestyle='--', label='Predicted Next Day Price')
plt.title('Google Stock Price Prediction using RNN')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.legend()
plt.show()
