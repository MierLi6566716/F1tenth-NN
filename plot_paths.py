import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
import planners
import os
import math
import yaml
import gym
import lidar_sensing
from time import time
from tqdm import tqdm

plotTimeLength = 3
startPosition = np.array([0, 0, math.pi/2])

# Select map
mapName = "Straight"
mapExt = "png"
mapDir = os.path.realpath(os.path.join(os.path.dirname(__file__), "maps"))
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)

def plot_paths(figureDirectory, widthArchitecture, posArchitecture, rotArchitecture):

    figureDirectoryPath = Path(figureDirectory).expanduser()

    posStep = 1
    rotStep = np.pi/3
    # for positionOffset in np.arange(-3, 3 + posStep, posStep):
    for positionOffset in [-2.8, -2, -1, 0, 1, 2, 2.8]:
        for rotationOffset in np.arange(-np.pi/3, np.pi/3 + rotStep, rotStep):
            currentStartPosition = startPosition + np.array([positionOffset, 0, rotationOffset])
            racecar_env = gym.make('f110_gym:f110-v0', map=os.path.join(mapDir, mapName), map_ext="." + mapExt, num_agents=1)
            obs, step_reward, done, info = racecar_env.reset(poses=np.array([currentStartPosition]))
            planner = planners.PurePursuit()

            # simulation loop
            xPointVals = [currentStartPosition[0]]
            yPointVals = [currentStartPosition[1]]
            lapTime = 0.
            startTime = time()
            stepNumber = 0
            progressBar = tqdm(total=plotTimeLength)
            simFinished = False

            while lapTime < plotTimeLength and not simFinished:
                lidarModel = lidar_sensing.getMultipleModelOutput(obs['scans'][0], widthArchitecture, posArchitecture, rotArchitecture)
                # lidarModel = [6, racecar_env.poses_x[0]+3, racecar_env.poses_theta[0]-np.pi/2]
                obs, stepReward, simFinished, info = racecar_env.step(np.array([planner.plan(obs, lidarModel)]))

                xPointVals.append(racecar_env.poses_x[0])
                yPointVals.append(racecar_env.poses_y[0])
                stepNumber += 1
                progressBar.update(min(stepReward, plotTimeLength - lapTime))
                progressBar.refresh()
                lapTime += stepReward

            progressBar.close()

            print(f"Sim elapsed time: {lapTime}")
            print(f"Real elapsed time: {time() - startTime}")
            print(f"Number of steps: {stepNumber}")
            print(f"Simulation done for position {positionOffset}, rotation {rotationOffset/np.pi}")

            plt.scatter(xPointVals, yPointVals, s=.1, color="black", marker=".")

    # plt.axvline(x=-3, color='r', linestyle='-')
    # plt.axvline(x=3, color='r', linestyle='-')
    plt.axis('scaled')
    plt.xlim(-3, 3)
    plt.savefig(str(figureDirectoryPath / f"Figure_{widthArchitecture}_{posArchitecture}_{rotArchitecture}.png"), dpi=300, bbox_inches='tight')
    plt.clf()

for widthArchitecture in range(1, 6):
    for posArchitecture in range(1, 6):
        for rotArchitecture in range(1, 6):
            # plot_paths("~/Desktop/figures", widthArchitecture, posArchitecture, rotArchitecture)
            pass
plot_paths("~/Desktop/figures", 1, 1, 1)
plot_paths("~/Desktop/figures", 5, 5, 5)
