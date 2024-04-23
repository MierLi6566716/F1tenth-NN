import matplotlib.pyplot as plt
import json

# Load MSE data from file
with open('mse_data.json', 'r') as f:
    store_mse = json.load(f)

# Prepare data for plotting
model_sizes_kb = {
    1: 24,      # 24 K_bytes
    2: 66,      # 66 K_bytes
    3: 192,     # 192 K_bytes
    4: 326,     # 326 K_bytes
    5: 596,     # 596 K_bytes
    6: 1113,    # 1113 K_bytes
    7: 2193.9   # 2193.90 K_bytes
}

model_sizes = [model_sizes_kb[j] for j in range(1, 8)]
mse_values = {'Model_1': [], 'Model_2': [], 'Model_3': []}

for i in range(1, 4):
    for j in range(1, 8):
        mse_values[f'Model_{i}'].append(store_mse[f'model{i}_{j}'])

# Plotting
plt.figure(figsize=(10, 6))
colors = ['blue', 'red', 'green']  # Colors for each model
for idx, (key, val) in enumerate(mse_values.items()):
    plt.plot(model_sizes, val, label=f'{key}', marker='o', color=colors[idx])

# Adding title and labels
plt.title('Model MSE vs. Model Size')
plt.xlabel('Model Size')
plt.ylabel('Mean Squared Error (MSE)')
plt.legend()

# Show grid
plt.grid(True)

# Save the plot to a file
plt.savefig('./figure/model_mse_vs_size.png')

# Show the plot
plt.show()
