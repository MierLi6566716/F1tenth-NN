import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def filter_and_sort(data, sensitivity_order, sort_by):
    conditions = [
        data[sensitivity_order[0]] >= data[sensitivity_order[1]], 
        data[sensitivity_order[1]] >= data[sensitivity_order[2]],
    ]
    filtered_data = data[conditions[0] & conditions[1]].copy()
    sorted_data = filtered_data.sort_values(by=sort_by).reset_index(drop=True)
    return sorted_data

def visualize_data(data):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(data['w'], data['r'], data['p'], c=data['avg_diff'], cmap='viridis', s=50)
    ax.set_title("3D Scatter Plot of Parameters and Average Deviation")
    ax.set_xlabel("Parameter w")
    ax.set_ylabel("Parameter r")
    ax.set_zlabel("Parameter p")
    cbar = fig.colorbar(scatter, pad=0.1)
    cbar.set_label("Average Deviation (avg_diff)")
    plt.show()

file_path = './data/trajectory_deviations.csv'
trajectory_data = pd.read_csv(file_path)

sensitivity_order = ['w', 'r', 'p'] 
sort_by_column = 'avg_diff'         

filtered_and_sorted_data = filter_and_sort(trajectory_data, sensitivity_order, sort_by_column)

output_file_path_filtered_sorted = 'filtered_sorted_trajectory_deviations.csv'
filtered_and_sorted_data.to_csv(output_file_path_filtered_sorted, index=False)

print(f"Filtered and sorted CSV generated at: {output_file_path_filtered_sorted}")

filtered_sorted_file_path = 'filtered_sorted_trajectory_deviations.csv'
filtered_sorted_data = pd.read_csv(filtered_sorted_file_path)

visualize_data(filtered_sorted_data)