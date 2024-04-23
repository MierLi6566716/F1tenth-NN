import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
import numpy as np


for i in range(1, 4):
  test = pd.read_csv(f"./data/test{i}.csv", header=None)
  xTest = test.iloc[:, :1080]
  for j in range(1, 6):
    model = load_model(f"./models/lidar_model{i}_{j}.keras")
    sim = []
    for k in range(0, len(xTest)):
      sim.append(model.predict(np.array(xTest.iloc[k, :]).reshape((1, 1080)))[0][0])
    np.savetxt(f"./data/model{i}_{j}.csv", np.column_stack((sim)), delimiter=",", fmt="%.15f")

