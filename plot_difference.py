import numpy as np
import matplotlib.pyplot as plt
import csv

def load_csv_data(file_path, is_ideal=True):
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

ideal_positions_x, ideal_positions_y, ideal_rotations = load_csv_data('ideal_trajectories.csv')
actual_positions_x, actual_positions_y, actual_rotations = load_csv_data('trajectories.csv', is_ideal=False)

min_length = min(len(ideal_positions_x), len(actual_positions_x))
ideal_positions_x = ideal_positions_x[:min_length]
ideal_positions_y = ideal_positions_y[:min_length]
ideal_rotations = ideal_rotations[:min_length]

actual_positions_x = actual_positions_x[:min_length]
actual_positions_y = actual_positions_y[:min_length]
actual_rotations = actual_rotations[:min_length]

position_diff_x = actual_positions_x - ideal_positions_x
position_diff_y = actual_positions_y - ideal_positions_y
rotation_diff = actual_rotations - ideal_rotations

rotation_diff = np.mod(rotation_diff + np.pi, 2 * np.pi) - np.pi

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))

ax1.scatter(ideal_positions_x, ideal_positions_y, label='Ideal Trajectory', color='blue', s=1)
ax1.scatter(actual_positions_x, actual_positions_y, label='Actual Trajectory', color='red', s=1)
ax1.set_title("Actual vs. Ideal Trajectory")
ax1.legend()

ax2.scatter(range(len(position_diff_x)), position_diff_x, label='PositionX Difference', color='green', s=1)
ax2.scatter(range(len(position_diff_y)), position_diff_y, label='PositionY Difference', color='orange', s=1)
ax2.set_title("Position Difference (Actual - Ideal)")
ax2.legend()

ax3.scatter(range(len(rotation_diff)), rotation_diff, label='Rotation Difference', color='purple', s=1)
ax3.set_title("Rotation Difference (Actual - Ideal)")
ax3.legend()

plt.tight_layout()

plt.savefig('trajectory_difference.png', dpi=300)
