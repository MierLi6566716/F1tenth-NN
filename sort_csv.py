import pandas as pd

# Load the CSV file
df = pd.read_csv('sorted_by_avg_diff_trajectory_deviations.csv')  # Replace 'your_file.csv' with your actual filename

# Remove rows where p is 4 or 5
df = df[~df['p'].isin([4, 5])]

# Remove rows where r is 5
df = df[df['r'] != 5]

# Create a new column 'cost' which is the sum of w, p, and r
df['cost'] = df['w'] + df['p'] + df['r']

# Optionally, save the modified DataFrame to a new CSV
df.to_csv('filtered_avy_dev.csv', index=False)

# Display the result
df_sorted = df.sort_values(by='avg_max_diff', ascending=True)

# Save the sorted data
df_sorted.to_csv('sorted_by_avg_max_diff.csv', index=False)
