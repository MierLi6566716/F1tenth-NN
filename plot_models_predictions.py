import pandas as pd
import matplotlib.pyplot as plt


for i in range(1,4):
    test = pd.read_csv(f"./data/test{i}.csv", header=None)
    yTest = test.iloc[:, 1080:].values.tolist()
    y = []
    for element in yTest:
        y.append(element[0])
    for j in range(1,6):
        data = pd.read_csv(f"./data/model{i}_{j}.csv", header=None)
        sim = data.iloc[:,].values.tolist()
        plt.figure(figsize=(10, 6))
        plt.scatter(y, sim[0], alpha=0.5)
        plt.xlabel('truth')
        plt.ylabel('sim')
        plt.title('Comparison between ground truth and simulation')
        plt.grid(True)
        plt.savefig(f'./figure/model{i}_{j}.png')