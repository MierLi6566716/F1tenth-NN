import matplotlib.pyplot as plt
import json

# Load MSE data from file
with open('mse_data.json', 'r') as f:
    average_mse = json.load(f)

# Prepare data for plotting
model_sizes_kb = {
    1: 24,      
    2: 66,     
    3: 192,     
    4: 326,     
    5: 596,     
    6: 1113,    
    7: 2193.9   
}



model_sizes = [model_sizes_kb[j] for j in range(1, 8)]
mse_values = {'Model_1': [], 'Model_2': [], 'Model_3': []}

for i in range(1, 4):
    for j in range(1, 8):
        mse_values[f'Model_{i}'].append(average_mse[f'model{i}_{j}'])

# Plotting
plt.figure(figsize=(10, 6))
colors = ['blue', 'red', 'green'] 
for idx, (key, val) in enumerate(mse_values.items()):
    plt.plot(model_sizes, val, label=f'{key}', marker='o', color=colors[idx])

plt.title('Model MSE vs. Model Size')
plt.xlabel('Model Size')
plt.ylabel('Mean Squared Error (MSE)')
plt.legend()

plt.grid(True)
plt.savefig('./figure/model_mse_vs_size.png')
plt.show()