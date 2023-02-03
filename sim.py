import gym
import numpy as np
import planners
import math
from time import time
import yaml
import os

plannerModel = planners.GapFollower
mapName = "example_map"
mapExt = "png"

# instantiating the environment
mapDir = os.path.realpath(os.path.join(os.path.dirname(__file__), "maps"))
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)
racecar_env = gym.make('f110_gym:f110-v0', map=os.path.join(mapDir, mapName), map_ext="." + mapExt, num_agents=1)
obs, step_reward, done, info = racecar_env.reset(poses=np.array([[0., 0., 0.]]))
planner = plannerModel()

# simulation loop
lap_time = 0.
startTime = time()
nSteps = 0

# loops when env not done
while not done:
    # get action based on the observation
    actions = []
    actions.append(planner.plan(obs['scans'][0]))

    # stepping through the environment
    obs, step_reward, done, info = racecar_env.step(np.array(actions))
    print(obs["poses_x"], obs["poses_y"])

    lap_time += step_reward
    nSteps += 1
    racecar_env.render(mode='human')

print(f"Sim elapsed time: {lap_time}")
print(f"Real elapsed time: {time() - startTime}")
print(f"Number of steps: {nSteps}")
