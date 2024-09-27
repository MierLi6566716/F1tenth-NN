import numpy as np
import tensorflow as tf
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotx
from pathlib import Path
import planners
import os
import math
import yaml
import csv
import lidar_sensing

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

def plot_paths(figureDirectory, widthArchitecture, posArchitecture, rotArchitecture):

    figureDirectoryPath = Path(figureDirectory).expanduser()

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(12, 4))
    # Compute trajectory with ideal lidar sensing first
    distancesCovered = []

    maxIdealDistances = []
    allIdealDistances = []

    maxIdealRotDiffs = []
    allIdealRotDiffs = []

    with open('data.csv', mode='r') as file:
    # Create a CSV reader object
        csv_reader = csv.DictReader(file)
    
    # Iterate through each row in the CSV file
        for row in csv_reader:
        # Extract values from columns
            points = row['points']
            rots = row['rots']
            times = row['times']
            crashed = row['crashed']
            IdealPoints = row['IdealPoints']
            IdealRots = row['IdealRots']
            
            numPoints = min(points.shape[0], IdealPoints.shape[0])
            idealDiff = points[:numPoints] - IdealPoints[:numPoints]

            # idealDistances = np.linalg.norm(idealDiff, axis=1)
            idealDistances = np.absolute(idealDiff[:, 0])

            idealRotDiff = np.absolute(rots[:numPoints] - IdealRots[:numPoints])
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