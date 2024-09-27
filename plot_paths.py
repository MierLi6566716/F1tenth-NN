import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotx
import pandas as pd
from pathlib import Path
import planners
import os
import math
import yaml
import gym
import lidar_sensing
from time import time
from tqdm import tqdm
mpl.rcParams["font.size"] = 8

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

def run_sim(startPosition, planner, lidarFunc=None):

    # simulation loop
    racecar_env = gym.make('f110_gym:f110-v0', map=os.path.join(mapDir, mapName), map_ext="." + mapExt, num_agents=1)
    obs, step_reward, done, info = racecar_env.reset(poses=np.array([startPosition]))

    points = [np.array(startPosition[:3])]
    times = [0]
    lapTime = 0.
    startTime = time()
    stepNumber = 0
    progressBar = tqdm(total=plotTimeLength)
    simFinished = False

    # lidarFunc defaults to ideal model
    if lidarFunc is None:
        lidarFunc = lambda obs: [6, racecar_env.poses_x[0]+3, racecar_env.poses_theta[0]-np.pi/2]
    lidarModel = lidarFunc(obs["scans"][0])

    while lapTime < plotTimeLength and not simFinished:
        lidarModel = lidarFunc(obs["scans"][0])
        obs, stepReward, simFinished, info = racecar_env.step(np.array([planner.plan(obs, lidarModel)]))

        points.append(np.array([racecar_env.poses_x[0], racecar_env.poses_y[0], racecar_env.poses_theta[0]]))
        stepNumber += 1
        progressBar.update(min(stepReward, plotTimeLength - lapTime))
        progressBar.refresh()
        lapTime += stepReward
        times.append(lapTime)

    progressBar.close()
    print(f"Sim elapsed time: {lapTime}")
    print(f"Real elapsed time: {time() - startTime}")
    print(f"Number of steps: {stepNumber}")
    points = np.vstack(points)
    return points[:,:2], points[:,2], np.array(times), simFinished

def save_trajectories(outPath):

    dfColumns = {
        "WidthModelSize": pd.Series(dtype="int"),
        "PositionModelSize": pd.Series(dtype="int"),
        "RotationModelSize": pd.Series(dtype="int"),
        "StartingPosition": pd.Series(dtype="float64"),
        "StartingRotation": pd.Series(dtype="float64"),
        "LapTime": pd.Series(dtype="float64"),
        "PositionX": pd.Series(dtype="float64"),
        "PositionY": pd.Series(dtype="float64"),
        "Rotation": pd.Series(dtype="float64")}

    dataFrames = []

    rotStep = np.pi/3
    positionOffsets = [-2.8, -2, -1, 0, 1, 2, 2.8]
    rotationOffsets = np.arange(-np.pi/3, np.pi/3 + rotStep, rotStep)

    for widthArchitecture in range(1, 6):
        for posArchitecture in range(1, 6):
            for rotArchitecture in range(1, 6):
                for positionOffset in positionOffsets:
                    for rotationOffset in rotationOffsets:

                        lidarFunc = lambda obs: lidar_sensing.getMultipleModelOutput(obs, widthArchitecture, posArchitecture, rotArchitecture)
                        currentStartPosition = startPosition + np.array([positionOffset, 0, rotationOffset])
                        points, rots, times, crashed = run_sim(currentStartPosition, planners.PurePursuit(), lidarFunc)

                        numRowsToAdd = len(points)
                        df = pd.DataFrame(columns=dfColumns, index=range(numRowsToAdd))
                        df["WidthModelSize"] = widthArchitecture
                        df["PositionModelSize"] = posArchitecture
                        df["RotationModelSize"] = rotArchitecture
                        df["StartingPosition"] = positionOffset
                        df["StartingRotation"] = rotationOffset

                        dataToAdd = np.column_stack((times, points[:,0], points[:, 1], rots))
                        df.loc[:numRowsToAdd, "LapTime":] = dataToAdd

                        dataFrames.append(df)

    pd.concat(dataFrames).to_csv(outPath, index=False)

def save_ideal_trajectory(outPath):
    dfColumns = {
        "StartingPosition": pd.Series(dtype="float64"),
        "StartingRotation": pd.Series(dtype="float64"),
        "LapTime": pd.Series(dtype="float64"),
        "PositionX": pd.Series(dtype="float64"),
        "PositionY": pd.Series(dtype="float64"),
        "Rotation": pd.Series(dtype="float64")}

    dataFrames = []

    rotStep = np.pi/3
    positionOffsets = [-2.8, -2, -1, 0, 1, 2, 2.8]
    rotationOffsets = np.arange(-np.pi/3, np.pi/3 + rotStep, rotStep)

    for positionOffset in positionOffsets:
        for rotationOffset in rotationOffsets:
            currentStartPosition = startPosition + np.array([positionOffset, 0, rotationOffset])
            points, rots, times, crashed = run_sim(currentStartPosition, planners.PurePursuit())

            numRowsToAdd = len(points)

            df = pd.DataFrame(columns=dfColumns, index=range(numRowsToAdd))

            df["StartingPosition"] = positionOffset
            df["StartingRotation"] = rotationOffset

            dataToAdd = np.column_stack((times, points[:,0], points[:, 1], rots))
            df.loc[:numRowsToAdd, "LapTime":] = dataToAdd

            dataFrames.append(df)

    pd.concat(dataFrames).to_csv(outPath, index=False)


def plot_paths(figureDirectory, widthArchitecture, posArchitecture, rotArchitecture):

    figureDirectoryPath = Path(figureDirectory).expanduser()

    rotStep = np.pi/3
    positionOffsets = [-2.8, -2, -1, 0, 1, 2, 2.8]
    rotationOffsets = np.arange(-np.pi/3, np.pi/3 + rotStep, rotStep)

    # Compute trajectory with ideal lidar sensing first
    idealPoints = dict()
    idealRots = dict()
    for positionOffset in positionOffsets:
        idealPoints[positionOffset] = dict()
        idealRots[positionOffset] = dict()
        for rotationOffset in rotationOffsets:
            currentStartPosition = startPosition + np.array([positionOffset, 0, rotationOffset])
            planner = planners.PurePursuit()
            points, rots, times, crashed = run_sim(currentStartPosition, planner)
            idealPoints[positionOffset][rotationOffset] = points
            idealRots[positionOffset][rotationOffset] = rots
            plt.scatter(points[:,0], points[:,1], s=.1, color="black", marker=".")
            print(f"Simulation done for ideal model, position {positionOffset}, rotation {rotationOffset/np.pi:.2f} π")
            print("\n")

    plt.axis('scaled')
    plt.xlim(-3, 3)
    matplotx.line_labels()
    plt.savefig(str(figureDirectoryPath / f"Figure_ideal.png"), dpi=300, bbox_inches='tight')
    plt.clf()

    # ax1 for trajectory, ax2 for diff from ideal trajectory
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(12, 4))
    # ax1 = axs[0, 0]
    # ax2 = axs[0, 1]
    # ax3 = axs[1, 0]
    # ax4 = axs[1, 1]

    # run simulations with different starting positions with imperfect models
    distancesCovered = []

    maxIdealDistances = []
    allIdealDistances = []

    maxIdealRotDiffs = []
    allIdealRotDiffs = []

    for positionOffset in positionOffsets:
        for rotationOffset in rotationOffsets:
            currentStartPosition = startPosition + np.array([positionOffset, 0, rotationOffset])
            lidarFunc = lambda obs: lidar_sensing.getMultipleModelOutput(obs, widthArchitecture, posArchitecture, rotArchitecture)
            points, rots, times, crashed = run_sim(currentStartPosition, planners.PurePursuit(), lidarFunc)

            currentIdealPoints = idealPoints[positionOffset][rotationOffset]
            currentIdealRots = idealRots[positionOffset][rotationOffset]
            numPoints = min(points.shape[0], currentIdealPoints.shape[0])
            idealDiff = points[:numPoints] - currentIdealPoints[:numPoints]

            # idealDistances = np.linalg.norm(idealDiff, axis=1)
            idealDistances = np.absolute(idealDiff[:, 0])

            idealRotDiff = np.absolute(rots[:numPoints] - currentIdealRots[:numPoints])
            for i in range(numPoints):
                idealRotDiff[i] = idealRotDiff[i] % (2*np.pi)
                if idealRotDiff[i] > np.pi:
                    idealRotDiff[i] = 2*np.pi - idealRotDiff[i]

            allIdealDistances.extend(idealDistances)
            allIdealRotDiffs.extend(idealRotDiff)

            if not crashed:
                distancesCovered.append(points[-1,1])
                maxIdealDistances.append(np.max(idealDistances))
                maxIdealRotDiffs.append(np.max(idealRotDiff))
            else:
                print("Crashed")
            print(f"Simulation done for {widthArchitecture}_{posArchitecture}_{rotArchitecture}, position {positionOffset}, rotation {rotationOffset/np.pi} π")
            print("\n")

            ax1.scatter(points[:,0], points[:,1], s=.1, color="black", marker=".")
            ax2.scatter(idealDiff[:,0], idealDiff[:,1], s=.1, color="black", marker=".")
            ax3.scatter(times[:numPoints], idealDistances, s=.1, color="black", marker=".")
            ax4.scatter(times[:numPoints], idealRotDiff, s=.1, color="black", marker=".")

    # plt.axvline(x=-3, color='r', linestyle='-')
    # plt.axvline(x=3, color='r', linestyle='-')
    ax1.set_title("Trajectory").set_fontsize(8)
    ax1.axis('scaled')
    ax1.set(adjustable="box", aspect="equal")
    ax1.set_xlim(-3, 3)
    # avgDistance = sum(distancesCovered)/len(distancesCovered)
    # ax1.plot([-3, 3], [avgDistance, avgDistance], color="b", linestyle="--", label=f"avg distance = {avgDistance:.2f}")

    ax2.set_title("Ideal to Actual\nTrajectory Difference").set_fontsize(8)
    ax2.axis('scaled')
    ax2.set(adjustable="box", aspect="equal")

    ax3.set_title("Ideal to Actual Distance\nvs. Time").set_fontsize(8)
    avgMaxIdealDistance = sum(maxIdealDistances)/len(maxIdealDistances)
    avgOverallIdealDistance = sum(allIdealDistances)/len(allIdealDistances)
    plt.sca(ax3)
    ax3.plot([0, plotTimeLength], [avgMaxIdealDistance, avgMaxIdealDistance], color="b", linestyle="--", label=f"avg max = {avgMaxIdealDistance:.2f}")
    ax3.plot([0, plotTimeLength], [avgOverallIdealDistance, avgOverallIdealDistance], color="b", linestyle="--", label=f"avg = {avgOverallIdealDistance:.2f}")
    matplotx.line_labels()

    ax4.set_title("Ideal to Actual Rotation\nvs. Time").set_fontsize(8)
    avgMaxIdealRotDiff = sum(maxIdealRotDiffs)/len(maxIdealRotDiffs)
    avgOverallRotDiff = sum(allIdealRotDiffs)/len(allIdealRotDiffs)
    plt.sca(ax4)
    ax4.plot([0, plotTimeLength], [avgMaxIdealRotDiff, avgMaxIdealRotDiff], color="b", linestyle="--", label=f"avg max = {avgMaxIdealRotDiff:.2f}")
    ax4.plot([0, plotTimeLength], [avgOverallRotDiff, avgOverallRotDiff], color="b", linestyle="--", label=f"avg = {avgOverallRotDiff:.2f}")
    ax4.set_ylim(0, 0.25)
    matplotx.line_labels()

    fig.suptitle(f"Width = {widthArchitecture}\nPosition = {posArchitecture}\nRotation = {rotArchitecture}").set_fontsize(10)
    plt.tight_layout(pad=1)
    fig.subplots_adjust(top=0.77)
    fig.savefig(str(figureDirectoryPath / f"Figure_{widthArchitecture}_{posArchitecture}_{rotArchitecture}.png"), dpi=300, bbox_inches='tight')
    plt.clf()

# for widthArchitecture in range(1, 6):
#     for posArchitecture in range(1, 6):
#         for rotArchitecture in range(1, 6):
#             plot_paths("~/Desktop/figures", widthArchitecture, posArchitecture, rotArchitecture)

# plot_paths("~/Desktop/figures", 1, 5, 1)
# plot_paths("~/Desktop/figures", 1, 1, 5)
