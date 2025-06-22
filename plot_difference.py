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

import matplotlib.pyplot as plt

for w in range(1,6):
    for p in range(1,6):
        for r in range(1,6):
            ideal_x, ideal_y, _ = load_csv_data_ideal('ideal_trajectories.csv')
            actual_x, actual_y, _ = load_csv_data('trajectories.csv',
                                                  str(w), str(p), str(r))

            n = min(len(ideal_x), len(actual_x))
            ideal_x, ideal_y = ideal_x[:n], ideal_y[:n]
            actual_x, actual_y = actual_x[:n], actual_y[:n]

            Path("trajectory_images").mkdir(exist_ok=True)

            fig, ax = plt.subplots(figsize=(6,6))

            ax.scatter(ideal_x, ideal_y,
                    label='Ideal Trajectory',
                    color='blue',   # blue
                    s=2)
            ax.scatter(actual_x, actual_y,
                    label='Actual Trajectory',
                    color='red',    # red
                    s=2)

            ax.set_title(f'Trajectory Comparison (w={w}, p={p}, r={r})',
                        fontsize=17, fontweight='bold')
            ax.set_xlabel('Initial Position (m)', fontsize=16)
            ax.set_ylabel('Time (s)', fontsize=16)

            ax.set_ylim(0, 12)

            ax.legend(fontsize=14)
            ax.tick_params(axis='both', which='major', labelsize=12)

            plt.tight_layout()
            plt.savefig(f'trajectory_images/trajectory_{w}_{p}_{r}.png', dpi=300)
            plt.close(fig)


csv_file_path = 'data/trajectory_deviations.csv'
with open(csv_file_path, mode='w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(['w', 'p', 'r', 'avg_max_diff', 'avg_diff']) 
    
    for (w, p, r), values in results_dict.items():
        writer.writerow([w, p, r, values['avg_max_diff'], values['avg_diff']])

print(f"Results saved to {csv_file_path}")
