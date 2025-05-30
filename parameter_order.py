import pandas as pd

def reorder_parameters(data, order):
    for col in order:
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in data")

    sorted_data = data.sort_values(by=order).reset_index(drop=True)
    return sorted_data


file_path = './data/trajectory_deviations.csv'
trajectory_data = pd.read_csv(file_path)

parameter_order = ['w', 'p', 'r'] 

sorted_trajectory_data = reorder_parameters(trajectory_data, parameter_order)
output_file_path_ordered = 'sorted_sensitivity_trajectory_deviations.csv'
sorted_trajectory_data.to_csv(output_file_path_ordered, index=False)

sorted_by_avg_diff = trajectory_data.sort_values(by='avg_diff').reset_index(drop=True)
output_file_path_diff = 'sorted_by_avg_diff_trajectory_deviations.csv'
sorted_by_avg_diff.to_csv(output_file_path_diff, index=False)

