import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
import numpy as np


for i in range(1, 4):
  test = pd.read_csv(f"./data/test{i}.csv", header=None)
  xTest = test.iloc[:, :1080]
  yTest = test.iloc[:, 1080:]
  for j in range(1, 6):
    model = load_model(f"./models/lidar_model{i}_{j}.keras")
    sim = []
    loss, accuracy = model.evaluate(xTest, yTest)
    sim.append([loss, accuracy, j])
    np.savetxt(f"./data/model{i}_{j}.csv", np.column_stack((sim)), delimiter=",", fmt="%.15f")
