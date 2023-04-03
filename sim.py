import gym
import numpy as np
import pyglet
import planners
import math
import keyboard
from time import time
import yaml
import os
import bubble_planner

numCars = 2
positions = [[0., 0., math.pi/2], [0.8, -5, math.pi/2]]
plannerModels = [planners.GapFollower, planners.WallFollowingPointFollow] # planners.WallFollowingPointFollow
mapName = "TRACK_1"
mapExt = "png"

# instantiating the environment
mapDir = os.path.realpath(os.path.join(os.path.dirname(__file__), "maps"))
with open(os.path.join(mapDir, f"{mapName}.yaml")) as mapYamlFile:
    mapConf = yaml.load(mapYamlFile, Loader=yaml.FullLoader)
racecar_env = gym.make('f110_gym:f110-v0', map=os.path.join(mapDir, mapName), map_ext="." + mapExt, num_agents=numCars)
obs, step_reward, done, info = racecar_env.reset(poses=np.array(positions))
initializedPlanners = []
for planner in plannerModels:
    initializedPlanners.append(planner())
defaultPlanner = planners.KeyboardPlanner()

# rendering callbacks
def renderCallback(renderer):
    pass
    # planner.render(racecar_env, renderer)

racecar_env.add_render_callback(renderCallback)

# simulation loop
lap_time = 0.
startTime = time()
nSteps = 0

# loops when env not done
while not done:
    # get action based on the observation
    actions = []
    for i in range(numCars):
        actions.append(initializedPlanners[i].plan(obs['scans'][i]))
    # if keyboard.is_pressed("space"):
    #     actions.append(defaultPlanner.plan(obs['scans'][0]))
    #     planner.plan(obs['scans'][0])
    # else:
    #     actions.append(planner.plan(obs['scans'][0]))
    # print("\r\x1b[2K" + f"Speed: {actions[0][1]}, Angle: {math.degrees(actions[0][0])}", end="")

    # stepping through the environment
    obs, step_reward, done, info = racecar_env.step(np.array(actions))
    racecar_env.render(mode='human')

    lap_time += step_reward
    nSteps += 1

print("\n")
print(f"Sim elapsed time: {lap_time}")
print(f"Real elapsed time: {time() - startTime}")
print(f"Number of steps: {nSteps}")
