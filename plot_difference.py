import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
import pandas as pd

def load_csv_data_ideal(file_path):
    positions_x = []
    positions_y = []
    rotations = []
    with open(file_path, mode='r') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            positions_x.append(float(row['PositionX']))
            positions_y.append(float(row['PositionY']))
            rotations.append(float(row['Rotation']))
    return np.array(positions_x), np.array(positions_y), np.array(rotations)

def load_csv_data(file_path, width, position, rotation):
    positions_x = []
    positions_y = []
    rotations = []
    with open(file_path, mode='r') as file:
        csv_reader = csv.DictReader(file)
        filtered_csv = [row for row in csv_reader if row['WidthModelSize'] == width and row['PositionModelSize'] == position and row['RotationModelSize'] == rotation]
        for row in filtered_csv:
            positions_x.append(float(row['PositionX']))
            positions_y.append(float(row['PositionY']))
            rotations.append(float(row['Rotation']))
    return np.array(positions_x), np.array(positions_y), np.array(rotations)

def get_dev(ideal_file_path, real_file_path, width, position, rotation):
    df_real = pd.read_csv(real_file_path)
    df_ideal = pd.read_csv(ideal_file_path)
    df_real_sorted = df_real[(df_real['WidthModelSize'] == width) & (df_real['PositionModelSize'] == position) & (df_real['RotationModelSize'] == rotation)]
    group_columns = ['StartingPosition', 'StartingRotation']
    grouped_df1 = df_real_sorted.groupby(group_columns)
    grouped_df2 = df_ideal.groupby(group_columns)
    max_differences = []
    all_differences = [] 
    for group_name, group_df1 in grouped_df1:
        if group_name in grouped_df2.groups:
            group_df2 = grouped_df2.get_group(group_name)
            if len(group_df2) > len(group_df1):
                group_df2 = group_df2.head(len(group_df1)) 
            group_df1 = pd.DataFrame({'Dev': np.sqrt(group_df1['PositionX'] ** 2 + group_df1['PositionY'] ** 2)})
            group_df2 = pd.DataFrame({'Dev': np.sqrt(group_df2['PositionX'] ** 2 + group_df2['PositionY'] ** 2)})
            differences = (group_df1['Dev'].reset_index(drop=True) - group_df2['Dev'].reset_index(drop=True)).abs()
            all_differences.extend(differences)
            max_diff = differences.max().max()
            max_differences.append(max_diff)
    average_max_difference = sum(max_differences) / len(max_differences)
    average_difference = np.mean(all_differences)
    return average_max_difference, average_difference, all_differences

results_dict = {}

for w in range(1,6):
    for p in range(1,6):
        for r in range(1,6):
            Path("trajectory_images").mkdir(parents=True, exist_ok=True)
            ideal_positions_x, ideal_positions_y, ideal_rotations = load_csv_data_ideal('ideal_trajectories.csv')
            actual_positions_x, actual_positions_y, actual_rotations = load_csv_data('trajectories.csv', str(w), str(p), str(r))

            min_length = min(len(ideal_positions_x), len(actual_positions_x))
            ideal_positions_x = ideal_positions_x[:min_length]
            ideal_positions_y = ideal_positions_y[:min_length]
            ideal_rotations = ideal_rotations[:min_length]

            actual_positions_x = actual_positions_x[:min_length]
            actual_positions_y = actual_positions_y[:min_length]
            actual_rotations = actual_rotations[:min_length]

            # position_diff_x = actual_positions_x - ideal_positions_x
            # position_diff_y = actual_positions_y - ideal_positions_y
            # position_diff = np.sqrt(position_diff_x ** 2 + position_diff_y ** 2)

            # rotation_diff = actual_rotations - ideal_rotations
            # rotation_diff = np.mod(rotation_diff + np.pi, 2 * np.pi) - np.pi

            avg_max_diff, avg_diff, position_diff= get_dev('ideal_trajectories.csv', 'trajectories.csv', w, p, r)

            results_dict[(w, p, r)] = {'avg_max_diff': avg_max_diff, 'avg_diff': avg_diff}

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

            ax1.scatter(ideal_positions_x, ideal_positions_y, label='Ideal Trajectory', color='blue', s=1)
            ax1.scatter(actual_positions_x, actual_positions_y, label='Actual Trajectory', color='red', s=1)
            ax1.set_title("Actual vs. Ideal Trajectory")
            ax1.legend()

            ax2.scatter(range(len(position_diff)), position_diff, label='Deviation', color='green', s=1)
            ax2.axhline(y=avg_diff, color='red', linestyle='--', label=f'Average Deviation ({avg_diff})')
            ax2.axhline(y=avg_max_diff, color='blue', linestyle='-', label=f'Average max Deviation ({avg_max_diff})')
            ax2.set_title("Position Difference (Actual - Ideal)")
            ax2.legend()

            plt.tight_layout()

            plt.savefig(f'trajectory_images/trajectory_difference_{w}_{p}_{r}.png', dpi=300)

csv_file_path = 'data/trajectory_deviations.csv'
with open(csv_file_path, mode='w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(['w', 'p', 'r', 'avg_max_diff', 'avg_diff']) 
    
    for (w, p, r), values in results_dict.items():
        writer.writerow([w, p, r, values['avg_max_diff'], values['avg_diff']])

print(f"Results saved to {csv_file_path}")