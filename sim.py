import gym
import numpy as np
import pyglet
import planners
import lidar_sensing
import math
import keyboard
from time import time
import yaml
import os
import bubble_planner

numCars = 1
positions = [[-1, 1, math.pi/2], [-0.5, -2, math.pi/2], [0, -4, math.pi/2], [0.5, -6, math.pi/2]][:numCars]
#positions = [[-1, 1, 3*math.pi/4], [-0.5, -2, math.pi/2], [0, -4, math.pi/2], [0.5, -6, math.pi/2]][:numCars]
# positions = [[-2.8, 0, math.pi/2], [-0.5, -2, math.pi/2], [0, -4, math.pi/2], [0.5, -6, math.pi/2]][:numCars]
plannerModels = [planners.PurePursuit, planners.WallFollowingPointFollow, planners.WallFollowingPointFollow, planners.WallFollowingPointFollow]
mapName = "TRACK_1"
#mapName = "Straight"
# mapName = "OBSTACLES2"
# mapName = "circle"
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
graphWindow = pyglet.window.Window(660, 480)
graphBatch = pyglet.graphics.Batch()

axisPadding = 32 # space between edge of graph and axis (for axis title and labels (TODO))
graphViewPos = (20, 20) # bottom left corner of graph
graphViewSize = (400, 400) # x y size of graph

textLabelPos = (460, 20) # bottom left corner of text box
textLabel = pyglet.text.Label("test\ntest",
                              font_name="Arial",
                              font_size=12,
                              multiline=True,
                              width=180,
                              x=textLabelPos[0], y=textLabelPos[1],
                              anchor_x="left", anchor_y="bottom",
                              batch=graphBatch)

xAxis = pyglet.shapes.Line(0, 0, 0, 0, color=(255, 255, 255), batch=graphBatch)
yAxis = pyglet.shapes.Line(0, 0, 0, 0, color=(255, 255, 255), batch=graphBatch)
def updateAxes():
    xAxis.position = (graphViewPos[0] + axisPadding, graphViewPos[1] + axisPadding, graphViewPos[0] + graphViewSize[0], graphViewPos[1] + axisPadding)
    yAxis.position = (graphViewPos[0] + axisPadding, graphViewPos[1] + axisPadding, graphViewPos[0] + axisPadding, graphViewPos[1] + graphViewSize[1])
updateAxes()

obsPoints = []
modelPoints = []

testModelPoints = []
testModelVisible = False

filteredIndicesLines = []
horizontalLines = []

for _ in range(1080):
    obsPoint = pyglet.shapes.Circle(10,10, 1, color=(255, 255, 255), batch=graphBatch)
    obsPoint.visible = False
    modelPoint = pyglet.shapes.Circle(10,10, 1, color=(255, 0, 0), batch=graphBatch)
    modelPoint.visible = False
    testModelPoint = pyglet.shapes.Circle(10,10, 1, color=(0, 255, 255), batch=graphBatch)
    testModelPoint.visible = False
    filteredIndexLine = pyglet.shapes.Line(0, 0, 1, 1, color=(255, 0, 0), batch=graphBatch)
    filteredIndexLine.opacity = 96
    horizontalLine = pyglet.shapes.Line(0, 0, 1, 1, color=(0, 255, 255), batch=graphBatch)
    horizontalLine.opacity = 64
    obsPoints.append(obsPoint)
    modelPoints.append(modelPoint)
    testModelPoints.append(testModelPoint)
    filteredIndicesLines.append(filteredIndexLine)
    horizontalLines.append(horizontalLine)

def updatePointPositions(points, data):
    for i in range(0, len(points), 1):
        point = points[i]
        point.visible = True
        xAlpha = (i + 1)/1080
        x = xAlpha * (graphViewPos[0] + graphViewSize[0]) + (1 - xAlpha)*(graphViewPos[0] + axisPadding)

        if callable(data):
            yAlpha = data(planners.index2Angle(i))/15
        else:
            yAlpha = data[i]/15
        y = yAlpha*(graphViewPos[1] + graphViewSize[1]) + (1 - yAlpha)*(graphViewPos[1] + axisPadding)
        point.position = (x, y)

def updateVerticalLinePositions(lines, data):
    i = 0
    for value in data:
        line = lines[i]
        line.visible = True
        xAlpha = (value + 1)/1080
        x = xAlpha * (graphViewPos[0] + graphViewSize[0]) + (1 - xAlpha)*(graphViewPos[0] + axisPadding)
        y0 = graphViewPos[1] + axisPadding
        y1 = graphViewPos[1] + graphViewSize[1]

        line.position = (x, y0, x, y1)
        i += 1
    for i in range(i, len(lines)):
        if not lines[i].visible: break
        lines[i].visible = False

def updateHorizontalLinePositions(lines, data):
    i = 0
    for value in data:
        line = lines[i]
        line.visible = True
        yAlpha = value/15
        y = yAlpha*(graphViewPos[1] + graphViewSize[1]) + (1 - yAlpha)*(graphViewPos[1] + axisPadding)
        x0 = graphViewPos[0] + axisPadding
        x1 = graphViewPos[0] + graphViewSize[0]

        line.position = (x0, y, x1, y)
        i += 1
    for i in range(i, len(lines)):
        if not lines[i].visible: break
        lines[i].visible = False

@graphWindow.event
def on_draw():
    graphWindow.clear()
    graphBatch.draw()

currentLidarModel = [3, 0.2, 0, 0]
filteredIndices = set()
updateHorizontalLinePositions(horizontalLines, [0, 5, 10, 15])

# RNG for lidar sensing noise
seed = 1234
lidarModelNoiseRNG = np.random.default_rng(seed)
noise = 0
def applyNoise(lidarModel):
    currentLidarModel[0] += noise*lidarModelNoiseRNG.uniform(-abs(currentLidarModel[0]), abs(currentLidarModel[0]))
    currentLidarModel[1] += noise*lidarModelNoiseRNG.uniform(-abs(currentLidarModel[1]), abs(currentLidarModel[1]))
    currentLidarModel[2] += noise*lidarModelNoiseRNG.uniform(-abs(currentLidarModel[2]), abs(currentLidarModel[2]))

def graphWindowCallback(renderer):
    if nSteps % 10 == 0:
        updatePointPositions(obsPoints, obs["scans"][0])
        updatePointPositions(modelPoints, lambda angle: lidar_sensing.straightTrackDistance(angle, currentLidarModel[0], currentLidarModel[1], currentLidarModel[2]))
        updateVerticalLinePositions(filteredIndicesLines, filteredIndices)
        if testModelVisible:
            # updatePointPositions(testModelPoints, lambda angle: lidar_sensing.lidarDistance(angle, 3, 0.8, 0, 0.5))
            updatePointPositions(testModelPoints, lambda angle: lidar_sensing.straightTrackDistance(angle, 3, 0.6, 0))
        updateAxes()

    graphWindow.switch_to()
    graphWindow.dispatch_events()
    graphWindow.dispatch_event("on_draw")
    graphWindow.flip()
    renderer.switch_to()

# Initialize LIDAR point window
pointWindow = pyglet.window.Window(480, 480)
pointBatch = pyglet.graphics.Batch()
centerPoint = np.array([240, 100])
scale = 20

centerCircle = pyglet.shapes.Circle(0, 0, 3, color=(255, 0, 255), batch=pointBatch)
centerCircle.position = centerPoint

pointWindowObjs = []
for i in range(lidar_sensing.numObservations):
    obsPoint = pyglet.shapes.Circle(0,0, 1, color=(255, 255, 255), batch=pointBatch)
    obsPoint.visible = False
    pointWindowObjs.append(obsPoint)

def pointWindowCallback(renderer):
    if nSteps % 10 == 0:
        for i in range(0, len(obs["scans"][0]), 10):
            point = pointWindowObjs[i]
            distance = obs["scans"][0][i]
            point.visible = True
            angle = planners.index2Angle(i)
            point.position = centerPoint + scale*distance*np.array([np.cos(angle), np.sin(angle)])

    pointWindow.switch_to()
    pointWindow.dispatch_events()
    pointWindow.dispatch_event("on_draw")
    pointWindow.flip()
    renderer.switch_to()

@pointWindow.event
def on_draw():
    pointWindow.clear()
    pointBatch.draw()

# Add render callbacks
def renderCallback(renderer):
    for i, initializedPlanner in enumerate(initializedPlanners[:numCars]):
        if callable(getattr(initializedPlanner, "render", None)):
            if not initializedPlanner.ShapesInitialized:
                initializedPlanner.initShapes(renderer)
            initializedPlanner.render(racecar_env, renderer, i, currentLidarModel, mousePos)

racecar_env.add_render_callback(graphWindowCallback)
racecar_env.add_render_callback(pointWindowCallback)
racecar_env.add_render_callback(renderCallback)
mousePos = np.array([0, 0])

# simulation loop
lap_time = 0.
startTime = time()
nSteps = 0

# loops when env not done
while not done:
    # if not keyboard.is_pressed("space"):
    #     racecar_env.render(mode='human')
    #     continue

    # update lidar model
    if nSteps % 10 == 0:
        # currentLidarModel, minimizationRes, filteredIndices = lidar_sensing.minimizeEstimationErrorStraight(obs['scans'][0], currentLidarModel)
        # currentLidarModel = lidar_sensing.getMultipleModelOutput(obs['scans'][0], 7, 7, 7)
        currentLidarModel = lidar_sensing.getModelOutput(obs['scans'][0])
        # currentLidarModel = [6, racecar_env.poses_x[0]+3, racecar_env.poses_theta[0]-np.pi/2]

        # Add noise
        # applyNoise(currentLidarModel)

        # currentLidarModel = lidar_sensing.getModelOutput(obs['scans'][0])
        # textLabel.text = f"w = {currentLidarModel[0]:.3f}\np = {currentLidarModel[1]:.3f}\nθ = {currentLidarModel[2]/np.pi:.3f} π\ncurvature = {currentLidarModel[3]:.3f}\nerror = {minimizationRes.fun:.3f}"
        # textLabel.text = f"w = {currentLidarModel[0]:.3f}\np = {currentLidarModel[1]:.3f}\nθ = {currentLidarModel[2]/np.pi:.3f} π\nerror = {minimizationRes.fun:.3f}"
        textLabel.text = f"w = {currentLidarModel[0]:.3f}\np = {currentLidarModel[1]:.3f}\nθ = {currentLidarModel[2]/np.pi:.3f} π"

    # get action based on the observation
    actions = []
    for i in range(numCars):
        if not keyboard.is_pressed("space"):
            actions.append(defaultPlanner.plan(obs['scans'][i]))
            initializedPlanners[i].plan(obs['scans'][i], currentLidarModel, mousePos)
        else:
            actions.append(initializedPlanners[i].plan(obs['scans'][i], currentLidarModel))

    # print("\r\x1b[2K" + f"Speed: {actions[0][1]}, Angle: {math.degrees(actions[0][0])}", end="")

    # stepping through the environment
    obs, step_reward, done, info = racecar_env.step(np.array(actions))

    racecar_env.render(mode='human')
    if nSteps == 0:
        @racecar_env.renderer.event
        def on_mouse_motion(x, y, dx, dy):
            zoom = racecar_env.renderer.zoom_level
            mousePos[0], mousePos[1] = racecar_env.renderer.left + x*zoom, racecar_env.renderer.bottom + y*zoom

        @racecar_env.renderer.event
        def on_mouse_scroll(x, y, dx, dy):
            zoom = racecar_env.renderer.zoom_level
            mousePos[0], mousePos[1] = racecar_env.renderer.left + x*zoom, racecar_env.renderer.bottom + y*zoom


    lap_time += step_reward
    nSteps += 1

print("\n")
print(f"Sim elapsed time: {lap_time}")
print(f"Real elapsed time: {time() - startTime}")
print(f"Number of steps: {nSteps}")
