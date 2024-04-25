i = 1
model = load_model(f"./models/lidar_model1_{i}.keras")
sim = []
for i in range(1, len(xTest+1)):
  sim.append(model.predict(np.array(xTest.iloc[i, :]).reshape((1, 1080)))[0][0])
print(len(sim))
print(len(y))
plt.figure(figsize=(10, 6))
plt.scatter(y, sim, alpha=0.5)
plt.xlabel('y')
plt.ylabel('sim')
plt.title('Comparison between yTest and sim')
plt.grid(True)
plt.show()