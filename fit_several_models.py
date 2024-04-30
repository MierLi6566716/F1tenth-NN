import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import models, layers, regularizers
from keras.metrics import MeanSquaredError
from keras.utils import register_keras_serializable
import tqdm
import os
from lidar_sensing import lidarDistance
from lidar_sensing import numObservations
from planners import index2Angle
import json

"""
#Define RMSE metric
@register_keras_serializable()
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
"""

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
    w = 1 + np.random.rand()*7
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
np.savetxt("./data/training1.csv", np.column_stack((xTrain, yTrain1)), delimiter=",", fmt="%.15f")
np.savetxt("./data/training2.csv", np.column_stack((xTrain, yTrain2)), delimiter=",", fmt="%.15f")
np.savetxt("./data/training3.csv", np.column_stack((xTrain, yTrain3)), delimiter=",", fmt="%.15f")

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
np.savetxt("./data/test1.csv", np.column_stack((xTest, yTest1)), delimiter=",", fmt="%.15f")
np.savetxt("./data/test2.csv", np.column_stack((xTest, yTest2)), delimiter=",", fmt="%.15f")
np.savetxt("./data/test3.csv", np.column_stack((xTest, yTest3)), delimiter=",", fmt="%.15f")

# Create and save models
def architecture(x):
    if x not in [1, 2, 3, 4, 5, 6, 7]:
        raise ValueError("Input parameter must be 1, 2, or 3.")
    # 24 K-bytes
    if x == 1:
        model= models.Sequential([
            layers.Reshape((1080, 1)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=8), 

            layers.Flatten(),
            layers.Dense(1, kernel_regularizer=regularizers.l2(0.0001)), 
            #layers.Dense(1)
            ])
        return model
    # 66 K_bytes
    elif x == 2:
        model= models.Sequential([
            layers.Reshape((1080, 1,)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(8, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(), 
            layers.Dense(1)
        ])
        return model
    # 192 K_bytes
    elif x == 3:
        model= models.Sequential([
            layers.Reshape((1080, 1,)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(8, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(32, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),

            layers.Dense(1)
        ])
        return model
    # 326 K_bytes
    elif x == 4:
        model= models.Sequential([
            layers.Reshape((1080, 1,)),

            layers.Conv1D(1, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(16, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(32, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),

            layers.Dense(1)
        ])
        return model
    # 596 K_bytes
    elif x == 5:
        model= models.Sequential([
            layers.Reshape((1080, 1,)),

            layers.Conv1D(8, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(16, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(64, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),

            layers.Dense(1)
        ])
        return model
    # 1112.54 k_bytes
    elif x == 6:
        model= models.Sequential([
            layers.Reshape((1080, 1,)),

            layers.Conv1D(8, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(32, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(64, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),

            layers.Dense(1)
        ])
        return model
    # 2193.90 k_bytes
    elif x == 7:
        model= models.Sequential([
            layers.Reshape((1080, 1,)),

            layers.Conv1D(16, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=2),

            layers.Conv1D(32, kernel_size=3, padding='valid'),
            layers.ELU(),
            layers.MaxPooling1D(pool_size=4),

            layers.Flatten(),
            layers.Dense(128, kernel_regularizer=regularizers.l2(0.0001)),
            layers.ELU(),

            layers.Dense(1)
        ])
        return model
    
    else:
        raise ValueError("Input parameter must be 1, 2, or 3.")

store_mse = {f'model{i}_{j}': 0 for i in range(1, 4) for j in range(1, 8)}

for i in range(1,8):
    for trial in range(5):
        model1 = architecture(i)
        model1.compile(optimizer='adam', loss='mean_squared_error',metrics=['mse'])
        model1.build((32,1080))
        model1.summary()
        model1.fit(np.array(xTrain), np.array(yTrain1), epochs=13, verbose=1)
        loss, mse = model1.evaluate(xTest, yTest1, verbose=1)
        store_mse[f'model1_{i}'] += mse
        print(f'model1_{i} MSE: {mse}')
        model1.save(f"./models/lidar_model1_{i}.keras")

        model2 = architecture(i)
        model2.compile(optimizer='adam', loss='mean_squared_error',metrics=['mse'])
        model2.build((32,1080))
        model2.summary()
        model2.fit(np.array(xTrain), np.array(yTrain2), epochs=13, verbose=1)
        loss, mse = model2.evaluate(xTest, yTest2, verbose=1)
        store_mse[f'model2_{i}'] += mse
        print(f'model2_{i} MSE: {mse}')
        model2.save(f"./models/lidar_model2_{i}.keras")

        model3 = architecture(i)
        model3.compile(optimizer='adam', loss='mean_squared_error',metrics=['mse'])
        model3.build((32,1080))
        model3.summary()
        model3.fit(np.array(xTrain), np.array(yTrain3), epochs=13, verbose=1)
        loss, mse = model3.evaluate(xTest, yTest3, verbose=1)
        store_mse[f'model3_{i}'] += mse
        print(f'model3_{i} MSE: {mse}')
        model3.save(f"./models/lidar_model3_{i}.keras")

average_mse = {}
for x in store_mse:
    average_mse[x] = store_mse[x] / 5  # Assuming each model is evaluated 5 times
    print(f'Average MSE for {x}: {average_mse[x]}')

for i in range(1,4):
    for j in range(1,8):
        file_path = f'models/lidar_model{i}_{j}.keras'
        file_size = os.path.getsize(file_path)
        print(f"Model {i}_{j} file size :", file_size/1024, "k_bytes")

with open('mse_data.json', 'w') as f:
    json.dump(average_mse, f)

print(average_mse)

"""
def architecture(conv_layers, dense_layers, pool_sizes, kernel_size=3, regularizer_value=0.0001):
    model = models.Sequential([layers.BatchNormalization(), layers.Reshape((1080, 1,))])
    
    for i in range(conv_layers):
        model.add(layers.Conv1D(1, kernel_size=kernel_size, padding='valid'))
        model.add(layers.ELU())
        if i < len(pool_sizes):
            model.add(layers.MaxPooling1D(pool_size=pool_sizes[i]))

    model.add(layers.Flatten())

    for j in dense_layers:
        model.add(layers.Dense(j, kernel_regularizer=regularizers.l2(regularizer_value)))
        model.add(layers.ELU())
    
    model.add(layers.Dense(1))  
    return model

change_model_size = [
    {'conv_layers': 1, 'dense_layers': [32], 'pool_sizes': [2]},
    {'conv_layers': 3, 'dense_layers': [8], 'pool_sizes': [4, 2, 4]},
    {'conv_layers': 5, 'dense_layers': [4], 'pool_sizes': [4, 2, 4]},
]

for i, config in enumerate(change_model_size, 1):
    model = architecture(**config)
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=[keras.metrics.RootMeanSquaredError()])
    model.build((32, 1080))
    model.summary()
    
    if i == 1:
        current_ytrain = yTrain1
        current_ytest = yTest1
    elif i == 2:
        current_ytrain = yTrain2
        current_ytest = yTest2
    else:
        current_ytrain = yTrain3
        current_ytest = yTest3

    model.fit(np.array(xTrain), np.array(current_ytrain), epochs=13, verbose=1)
    loss, mse = model.evaluate(xTest, current_ytest, verbose=1)

    print(f'Model {i} MSE: {mse}')
    model.save(f"lidar_model{i}.keras")

    file_size = os.path.getsize(f'lidar_model{i}.keras')
    print(f"Model {i} file size: {file_size / 1024} k_bytes")
"""
