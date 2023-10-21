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

numCars = 1
positions = [[-1, 0, math.pi/2], [-0.5, -2, math.pi/2], [0, -4, math.pi/2], [0.5, -6, math.pi/2]][:numCars]
plannerModels = [planners.WallFollowingPointFollow, planners.WallFollowingPointFollow, planners.WallFollowingPointFollow, planners.WallFollowingPointFollow]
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

# initialize LIDAR graph visual window
graphWindow = pyglet.window.Window(480, 480)
graphBatch = pyglet.graphics.Batch()

axisPadding = 32
graphViewPos = (20, 20) # bottom left corner of graph
graphViewSize = (400, 400) # x y size of graph


xAxis = pyglet.shapes.Line(0, 0, 0, 0, color=(255, 255, 255), batch=graphBatch)
yAxis = pyglet.shapes.Line(0, 0, 0, 0, color=(255, 255, 255), batch=graphBatch)
def updateAxes():
    xAxis.position = (graphViewPos[0] + axisPadding, graphViewPos[1] + axisPadding, graphViewPos[0] + graphViewSize[0], graphViewPos[1] + axisPadding)
    yAxis.position = (graphViewPos[0] + axisPadding, graphViewPos[1] + axisPadding, graphViewPos[0] + axisPadding, graphViewPos[1] + graphViewSize[1])
updateAxes()

obsPoints = []
for _ in range(1080):
    point = pyglet.shapes.Circle(10,10, 1, color=(255, 255, 255), batch=graphBatch)
    point.visible = False
    obsPoints.append(point)

def updatePointPositions(points, data):
    for i in range(0, len(points), 10):
        point = points[i]
        point.visible = True
        xAlpha = (i + 1)/1080
        x = xAlpha * (graphViewPos[0] + graphViewSize[0]) + (1 - xAlpha)*(graphViewPos[0] + axisPadding)
        yAlpha = data[i]/15
        y = yAlpha*(graphViewPos[1] + graphViewSize[1]) + (1 - yAlpha)*(graphViewPos[1] + axisPadding)
        point.position = (x, y)

@graphWindow.event
def on_draw():
    graphWindow.clear()
    graphBatch.draw()

def graphWindowCallback(renderer):
    updatePointPositions(obsPoints, obs["scans"][0])
    updateAxes()

    graphWindow.switch_to()
    graphWindow.dispatch_events()
    graphWindow.dispatch_event("on_draw")
    graphWindow.flip()
    renderer.switch_to()

def renderCallback(renderer):
    if keyboard.is_pressed("space"): return
    for i, initializedPlanner in enumerate(initializedPlanners[:numCars]):
        if callable(getattr(initializedPlanner, "render", None)):
            if not initializedPlanner.ShapesInitialized:
                initializedPlanner.initShapes(renderer)
            initializedPlanner.render(racecar_env, renderer, i)

racecar_env.add_render_callback(graphWindowCallback)
racecar_env.add_render_callback(renderCallback)

# simulation loop
lap_time = 0.
startTime = time()
nSteps = 0

# loops when env not done
while not done:
    if keyboard.is_pressed("space"):
        racecar_env.render(mode='human')
        continue

    # get action based on the observation
    actions = []
    for i in range(numCars):
        if keyboard.is_pressed("space"):
            actions.append(defaultPlanner.plan(obs['scans'][i]))
            initializedPlanners[i].plan(obs['scans'][i])
        else:
            actions.append(initializedPlanners[i].plan(obs['scans'][i]))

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
