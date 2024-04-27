import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


for i in range(1,4):
    plt.figure(figsize=(10, 6))
    test = pd.read_csv(f"./data/test{i}.csv", header=None)
    yTest = test.iloc[:, 1080:].values.tolist()
    y = []
    for element in yTest:
        y.append(element[0])
    for j in range(1,6):
        data = pd.read_csv(f"./data/model{i}_{j}.csv", header=None)
        sim = data.iloc[:,].values.tolist()
        error = []
        for k in range(len(y)):
            error.append(abs(y[k] - sim[0][k]))
        sorted_errors = np.sort(error)
        n = len(sorted_errors)
        percentiles = np.arange(1, n + 1) / n * 100
        plt.plot(sorted_errors, percentiles, label = j)
        plt.xlabel('Error')
        plt.ylabel('Percentile')
        plt.grid(True)
        plt.legend()
    plt.title(f'CDF for model {i} prediction error')
    plt.savefig(f'./figure/cdf_model{i}.png')