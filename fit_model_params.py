import numpy as np
import tensorflow as tf
from keras import models, layers, regularizers
import tqdm

from lidar_sensing import lidarDistance
from lidar_sensing import numObservations
from planners import index2Angle

obsIndexStep = 1
numSamples = 10000
numStraightSamples = 0
numTestSamples = 100
numDistances = 0
for i in range(0, numObservations, obsIndexStep):
    numDistances += 1

# Generate training examples
# Compute mapping from track data to distances for each example
# Model is computing inverse mapping of distances to track data
xTrain = np.empty((numSamples + numStraightSamples, numDistances))
yTrain = np.empty((numSamples + numStraightSamples, 3))
progressBar = tqdm.tqdm(range(numSamples + numStraightSamples))
progressBar.set_description(f"Generating training data")
for i in progressBar:
    w = 1 + np.random.rand()*4
    theta = (np.random.rand()*2 - 1)* np.pi/3
    p = np.random.rand()*w
    rot = np.random.rand() * np.pi - np.pi/2
    # curvature = 0
    # if i < numSamples:
    #     curvature = np.random.rand() * 4/w - 2/w
    yTrain[i, 0] = w
    yTrain[i, 1] = p
    yTrain[i, 2] = rot
    # yTrain[i, 3] = curvature
    k = 0
    for j in range(0, numObservations, obsIndexStep):
        xTrain[i, k] = lidarDistance(index2Angle(j), w, p, rot, theta, 0)
        k += 1
# rngState = np.random.get_state()
# np.random.shuffle(xTrain)
# np.random.set_state(rngState)
# np.random.shuffle(yTrain)
np.savetxt("./data/training.csv", np.column_stack((xTrain, yTrain)), delimiter=",", fmt="%.15f")

# Generate test examples
xTest = np.empty((numTestSamples, numDistances))
yTest = np.empty((numTestSamples, 3))
progressBar = tqdm.tqdm(range(numTestSamples))
progressBar.set_description(f"Generating test data")
for i in progressBar:
    w = 1 + np.random.rand()*4
    theta = (np.random.rand()*2 - 1)* np.pi/3
    p = np.random.rand()*w
    rot = np.random.rand() * np.pi/2
    # curvature = np.random.rand() * 4/w - 2/w
    curvature = 0
    yTest[i, 0] = w
    yTest[i, 1] = p
    yTest[i, 2] = rot
    # yTest[i, 3] = curvature
    k = 0
    for j in range(0, numObservations, obsIndexStep):
        xTest[i, k] = lidarDistance(index2Angle(j), w, p, rot, theta, curvature)
        k += 1
np.savetxt("./data/test.csv", np.column_stack((xTest, yTest)), delimiter=",", fmt="%.15f")

# Create and save model
# model = models.Sequential()
# model.add(layers.Flatten(input_shape=(numDistances, )))
# model.add(layers.Dense(540, activation='relu'))
# model.add(layers.Dense(270, activation='relu'))
# model.add(layers.Dense(135, activation='relu'))
# # model.add(layers.Dense(64, activation='relu'))
# # model.add(layers.Dense(32, activation='relu'))
# # model.add(layers.Dense(16, activation='relu'))
# # model.add(layers.Dense(8, activation='relu'))
# model.add(layers.Dense(4, activation='linear'))
# model.compile(optimizer='adam', loss='mean_squared_error')
# model.summary()
# model.fit(xTrain, yTrain, epochs=50, verbose=1)
# model.evaluate(xTest, yTest, verbose=1)
# model.save("lidar_model.keras")

model = models.Sequential([
    layers.BatchNormalization(),
    layers.Reshape((1080, 1,)),

    layers.Conv1D(1, kernel_size=3, padding='valid'),
    layers.ELU(),
    #LeakyReLU(alpha=0.1),
    layers.MaxPooling1D(pool_size=2),

    layers.Conv1D(1, kernel_size=3, padding='valid'),
    layers.ELU(),
    #LeakyReLU(alpha=0.1),
    layers.MaxPooling1D(pool_size=4),

    layers.Flatten(),
    layers.Dense(64, kernel_regularizer=regularizers.l2(0.0001)),
    layers.ELU(),
    #LeakyReLU(alpha=0.1),

    layers.Dense(3)
])
model.compile(optimizer='adam', loss='mean_squared_error',metrics=['accuracy'])
model.build((32,1080))
model.summary()
model.fit(np.array(xTrain), np.array(yTrain), epochs=30, verbose=1)
loss, acc = model.evaluate(xTest, yTest, verbose=1)
print('Model accuracy: {:5.2f}%'.format(100 * acc))
model.save("lidar_model.keras")
