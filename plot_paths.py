import numpy as np
import planners
import os
import math
import yaml
import gym
import lidar_sensing
from time import time
from tqdm import tqdm

plotTimeLength = 10
startPosition = np.array([0, 0, math.pi/2])

# Select map
mapName = "Straight"
mapExt = "png"
mapDir = os.path.realpath(os.path.join(os.path.dirname(__file__), "maps"))
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)

def plot_paths(widthArchitecture, posArchitecture, rotArchitecture):
    racecar_env = gym.make('f110_gym:f110-v0', map=os.path.join(mapDir, mapName), map_ext="." + mapExt, num_agents=1)
    obs, step_reward, done, info = racecar_env.reset(poses=np.array([startPosition]))
    planner = planners.PurePursuit()

    # simulation loop
    lapTime = 0.
    startTime = time()
    stepNumber = 0
    progressBar = tqdm(total=plotTimeLength)
    simFinished = False

    while lapTime < plotTimeLength or simFinished:
        if stepNumber % 10 == 0:
            lidarModel = lidar_sensing.getMultipleModelOutput(obs['scans'][0])
        obs, stepReward, simFinished, info = racecar_env.step(np.array([planner.plan(obs, lidarModel)]))
        stepNumber += 1
        progressBar.update(min(stepReward, plotTimeLength - lapTime))
        progressBar.refresh()
        lapTime += stepReward
        racecar_env.render(mode='human')

    progressBar.close()

    print(f"Sim elapsed time: {lapTime}")
    print(f"Real elapsed time: {time() - startTime}")
    print(f"Number of steps: {stepNumber}")

plot_paths(1, 1, 1)
