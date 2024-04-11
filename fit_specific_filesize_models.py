import numpy as np
import tensorflow as tf
from keras import models, layers, regularizers
from keras.metrics import MeanSquaredError
import tqdm
import os

from lidar_sensing import lidarDistance
from lidar_sensing import numObservations
from planners import index2Angle

#Define RMSE metric
class RMSE(tf.keras.metrics.Metric):
    def __init__(self, name="rmse", **kwargs):
        super(RMSE, self).__init__(name=name, **kwargs)
        self.mse = MeanSquaredError()

    def update_state(self, x, y, sample_weight=None):
        self.mse.update_state(x, y, sample_weight)

    def result(self):
        return tf.sqrt(self.mse.result())
    
    def reset_state(self):
        self.mse.reset_state()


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



def architecture(num_layers, units_per_layer, output=1):
    model = models.Sequential()
    model.add(layers.BatchNormalization(input_shape=(1080, 1,)))

    for i in range(num_layers):
        model.add(layers.Conv1D(units_per_layer, kernel_size=3, padding='valid', activation='elu'))
        model.add(layers.MaxPooling1D(pool_size=2))

    model.add(layers.Flatten())
    model.add(layers.Dense(units_per_layer, activation='elu', kernel_regularizer=regularizers.l2(0.0001)))
    model.add(layers.Dense(output))

    return model

models = {
    '6kb': {'num_layers': 1, 'units_per_layer': 8},
    '15kb': {'num_layers': 2, 'units_per_layer': 16},
    '30kb': {'num_layers': 3, 'units_per_layer': 32},
    '60kb': {'num_layers': 4, 'units_per_layer': 64},
    '150kb': {'num_layers': 5, 'units_per_layer': 128},
    '300kb': {'num_layers': 6, 'units_per_layer': 256},
}

models_to_train = {}
for model_name, specs in models.items():
    models_to_train[model_name] = architecture(specs['num_layers'], specs['units_per_layer'])
    models_to_train[model_name].compile(optimizer='adam', loss='mean_squared_error', metrics=[RMSE()])