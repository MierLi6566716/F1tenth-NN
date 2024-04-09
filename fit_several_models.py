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
yTrain1 = np.empty((numSamples + numStraightSamples, 1))
yTrain2 = np.empty((numSamples + numStraightSamples, 1))
yTrain3 = np.empty((numSamples + numStraightSamples, 1))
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
    yTrain1[i, 0] = w
    yTrain2[i, 0] = p
    yTrain3[i, 0] = rot
    # yTrain[i, 3] = curvature
    k = 0
    for j in range(0, numObservations, obsIndexStep):
        xTrain[i, k] = lidarDistance(index2Angle(j), w, p, rot, theta, 0)
        k += 1
# rngState = np.random.get_state()
# np.random.shuffle(xTrain)
# np.random.set_state(rngState)
# np.random.shuffle(yTrain)
np.savetxt("training1.csv", np.column_stack((xTrain, yTrain1)), delimiter=",", fmt="%.15f")
np.savetxt("training2.csv", np.column_stack((xTrain, yTrain2)), delimiter=",", fmt="%.15f")
np.savetxt("training3.csv", np.column_stack((xTrain, yTrain3)), delimiter=",", fmt="%.15f")

# Generate test examples
xTest = np.empty((numTestSamples, numDistances))
yTest1 = np.empty((numTestSamples, 1))
yTest2 = np.empty((numTestSamples, 1))
yTest3 = np.empty((numTestSamples, 1))
progressBar = tqdm.tqdm(range(numTestSamples))
progressBar.set_description(f"Generating test data")
for i in progressBar:
    w = 1 + np.random.rand()*4
    theta = (np.random.rand()*2 - 1)* np.pi/3
    p = np.random.rand()*w
    rot = np.random.rand() * np.pi - np.pi/2
    #rot = np.random.rand() * np.pi/2
    # curvature = np.random.rand() * 4/w - 2/w
    curvature = 0
    yTest1[i, 0] = w
    yTest2[i, 0] = p
    yTest3[i, 0] = rot
    # yTest[i, 3] = curvature
    k = 0
    for j in range(0, numObservations, obsIndexStep):
        xTest[i, k] = lidarDistance(index2Angle(j), w, p, rot, theta, curvature)
        k += 1
np.savetxt("test1.csv", np.column_stack((xTest, yTest1)), delimiter=",", fmt="%.15f")
np.savetxt("test2.csv", np.column_stack((xTest, yTest1)), delimiter=",", fmt="%.15f")
np.savetxt("test3.csv", np.column_stack((xTest, yTest1)), delimiter=",", fmt="%.15f")

# Create and save models
def architecture(x):
    if x not in [1, 2, 3]:
        raise ValueError("Input parameter must be 1, 2, or 3.")
    if x == 1:
        model= models.Sequential([
            layers.BatchNormalization(),
            layers.Reshape((1080, 1,)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(64, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),
            layers.Dense(32),
            layers.ELU(), 
            layers.Dense(1)
        ])
        return model
    elif x == 2:
        model= models.Sequential([
            layers.BatchNormalization(),
            layers.Reshape((1080, 1,)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(64, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),
            layers.Dense(32),
            layers.ELU(), 
            layers.Dense(1)
        ])
        return model
    elif x == 3:
        model= models.Sequential([
            layers.BatchNormalization(),
            layers.Reshape((1080, 1,)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(64, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),
            layers.Dense(32),
            layers.ELU(), 
            layers.Dense(1)
        ])
        return model
    else:
        raise ValueError("Input parameter must be 1, 2, or 3.")

model1 = architecture(1)
model1.compile(optimizer='adam', loss='mean_squared_error',metrics=['mse'])
model1.build((32,1080))
model1.summary()
model1.fit(np.array(xTrain), np.array(yTrain1), epochs=13, verbose=1)
loss, mse = model1.evaluate(xTest, yTest1, verbose=1)
print('Model MSE: {mse}')
model1.save("lidar_model1.keras")

model2 = models.Sequential([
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

    layers.Dense(32),
    layers.ELU(), 

    layers.Dense(1)
])
model2.compile(optimizer='adam', loss='mean_squared_error',metrics=['mse'])
model2.build((32,1080))
model2.summary()
model2.fit(np.array(xTrain), np.array(yTrain2), epochs=13, verbose=1)
loss, mse = model2.evaluate(xTest, yTest2, verbose=1)
print('Model MSE: {mse}')
model2.save("lidar_model2.keras")

model3 = models.Sequential([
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

    layers.Dense(32),
    layers.ELU(), 
    layers.Dense(1)
])
model3.compile(optimizer='adam', loss='mean_squared_error',metrics=['mse'])
model3.build((32,1080))
model3.summary()
model3.fit(np.array(xTrain), np.array(yTrain3), epochs=13, verbose=1)
loss, mse = model3.evaluate(xTest, yTest3, verbose=1)
print('Model MSE: {mse}')
model3.save("lidar_model3.keras")
