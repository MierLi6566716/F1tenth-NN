import gym
import numpy as np
import planners
import math
import keyboard
from time import time
import yaml
import os

plannerModel = planners.LongestReachablePathPlanner
mapName = "TRACK_1"
mapExt = "png"

# instantiating the environment
mapDir = os.path.realpath(os.path.join(os.path.dirname(__file__), "maps"))
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)
racecar_env = gym.make('f110_gym:f110-v0', map=os.path.join(mapDir, mapName), map_ext="." + mapExt, num_agents=1)
obs, step_reward, done, info = racecar_env.reset(poses=np.array([[0., 0., math.pi/2]]))
planner = plannerModel()
defaultPlanner = planners.KeyboardPlanner()

# simulation loop
lap_time = 0.
startTime = time()
nSteps = 0

# loops when env not done
while not done:
    # get action based on the observation
    actions = []
    if keyboard.is_pressed("space"):
        actions.append(defaultPlanner.plan(obs['scans'][0]))
    else:
        actions.append(planner.plan(obs['scans'][0]))
    # print("\r\x1b[2K" + f"Speed: {actions[0][1]}, Angle: {math.degrees(actions[0][0])}", end="")

    # stepping through the environment
    obs, step_reward, done, info = racecar_env.step(np.array(actions))
    quadrantN = len(obs["scans"][0])//4
    octantN = len(obs["scans"][0])//8
    # print("\r\x1b[2K" + f"{obs['scans'][0][octantN]:.1f} {obs['scans'][0][octantN + quadrantN]:.1f} {obs['scans'][0][octantN + 2*quadrantN]:.1f} {obs['scans'][0][octantN + 3*quadrantN]:.1f}", end="")
    # print("\r\x1b[2K" + f"{obs['scans'][0][0]:.1f} {obs['scans'][0][0 + quadrantN]:.1f} {obs['scans'][0][0 + 2*quadrantN]:.1f} {obs['scans'][0][0 + 3*quadrantN]:.1f}", end="")
    # print("\r\x1b[2K" + f"Min index = {np.argmin(obs['scans'][0])}, Max index = {np.argmax(obs['scans'][0])}, Total indices = {len(obs['scans'][0])}", end="")
    racecar_env.render(mode='human_fast')

    lap_time += step_reward
    nSteps += 1

print("\n")
print(f"Sim elapsed time: {lap_time}")
print(f"Real elapsed time: {time() - startTime}")
print(f"Number of steps: {nSteps}")
