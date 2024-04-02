import numpy as np
import numpy.typing as npt
from simple_pid.PID import PID
import pyglet
from pyglet import shapes
import gym
from time import time
import keyboard

def polar2Rect(r, angle):
    return np.array([r*np.cos(angle), r*np.sin(angle)])

def circularOffset(x, angle, r):
    offsetRadius = r + x
    # angle = y / offsetRadius
    return polar2Rect(offsetRadius, angle) - np.array([r, 0])

def index2Angle(i):
    maxIndex = 1080 - 1
    startAngle = -np.pi / 4
    endAngle = 5*np.pi / 4
    angleRange = endAngle - startAngle
    return  i/maxIndex * angleRange + startAngle

def getPoint(obs, i):
    return polar2Rect(obs[i], index2Angle(i))

class DummyPlanner:
    def plan(self, obs):
        return [np.pi/2, 1]

class KeyboardPlanner:
    MAX_SPEED = 1
    def plan(self, obs):
        speed = 0
        steer = 0
        if keyboard.is_pressed("up"): speed = self.MAX_SPEED
        if keyboard.is_pressed("right"): steer = -1
        if keyboard.is_pressed("left"): steer = 1
        return[steer * np.pi, speed]

class LongestPathPlanner:
    MAX_SPEED = 2

    def plan(self, obs):
        quadrantN = len(obs)//4

        frontIndexStart = quadrantN
        frontIndexEnd = 3*quadrantN
        maxI = np.argmax(obs[frontIndexStart:frontIndexEnd]) + frontIndexStart
        angle = 2*np.pi/len(obs) * maxI - np.pi

        return [angle, self.MAX_SPEED]

class WallFollowingPlannerAngle:
    WALL_OFFSET = 10
    MAX_SPEED = 5
    MIN_SPEED = 0.01

    def plan(self, obs):
        octantN = len(obs) // 6

        baseIndex = octantN 
        rightSide = polar2Rect(obs[baseIndex], index2Angle(baseIndex))
        rightSideOffset: npt.NDArray[np.int_] = polar2Rect(obs[baseIndex + self.WALL_OFFSET], index2Angle(baseIndex + self.WALL_OFFSET))
        wallDirection: npt.NDArray[np.int_]= rightSideOffset - rightSide
        angle = np.arctan2(wallDirection[1], wallDirection[0]) - np.pi/2
        speedInterpolation = 2*abs(angle)/np.pi
        return [angle, self.MAX_SPEED*(1 - speedInterpolation) + self.MIN_SPEED*speedInterpolation]

class WallFollowingPlannerDistance:
    DISTANCE_TARGET = 0.31 + 1
    WALL_OFFSET = 10
    MAX_SPEED = 2
    MIN_SPEED = 2

    def __init__(self):
        self.pid = PID(0.1, 0.0, 0.5, setpoint=self.DISTANCE_TARGET)

    def plan(self, obs):
        octantN = len(obs) // 6
        baseIndex = octantN - self.WALL_OFFSET
        rightSide = polar2Rect(obs[baseIndex], index2Angle(baseIndex))
        rightSideOffset: npt.NDArray[np.int_] = polar2Rect(obs[octantN + self.WALL_OFFSET], index2Angle(octantN + self.WALL_OFFSET))
        print(rightSideOffset)
        wallDirection: npt.NDArray[np.int_]= rightSideOffset - rightSide
        wallDistance = np.linalg.norm(np.cross(wallDirection, -rightSide))/np.linalg.norm(wallDirection)

        control = self.pid(float(wallDistance))
        if control is None: control = 0
        print("\r\x1b[2K" + f"{wallDistance:.2f}", end="")

        speedInterpolation = 2*abs(control)/np.pi
        return [control, self.MAX_SPEED*(1 - speedInterpolation) + self.MIN_SPEED*speedInterpolation]

class PurePursuit:
    LENGTH = 0.58
    LOOKAHEAD_DIST = 1.5
    MAX_SPEED = 8
    MIN_SPEED = 4
    def __init__(self):
        self.ShapesInitialized = False
        self.TargetPoint = np.array([0., 0.])

    def initShapes(self, renderer):
        self.TargetCircle = shapes.Circle(0, 0, 4, color=(0, 255, 255), batch=renderer.batch)
        self.TargetCircle.visible = False
        self.TestPoint = shapes.Circle(0, 0, 2, color=(0, 255, 255), batch=renderer.batch)
        self.TestPoint.visible = False
        self.ArcPath = shapes.Arc(0, 0, 34, segments=1000, color=(255, 255, 255), batch=renderer.batch)
        self.ArcPath.visible = False
        self.LinePath = shapes.Line(0, 0, 0, 0, 1, color=(255, 255, 255), batch=renderer.batch)
        self.LinePath.visible = False
        self.LeftWallLine = shapes.Line(0, 0, 0, 0, width=2, color=(0, 255, 0), batch=renderer.batch)
        self.RightWallLine = shapes.Line(0, 0, 0, 0, width=2, color=(0, 255, 0), batch=renderer.batch)

        self.CarPathHistMarkers = []
        self.TargetPointHistMarkers = []
        self.ShapesInitialized = True


    def render(self, env, renderer, agentIndex, lidarModel, mousePos):

        # Wall positions
        lidarModelForwardDir = polar2Rect(1, env.poses_theta[agentIndex] - lidarModel[2])
        carPos = 50 * np.array([env.poses_x[agentIndex], env.poses_y[agentIndex]])
        lidarModelRot = np.column_stack([np.array([lidarModelForwardDir[1], -lidarModelForwardDir[0]]), lidarModelForwardDir])
        # self.LeftWallLine.visible = False
        # self.RightWallLine.visible = False
        wallLength = 20 * 50
        wallOffset = np.array([0, wallLength/2])
        leftWall = 50*np.array([-lidarModel[1], 0])
        rightWall = 50*np.array([lidarModel[0] - lidarModel[1], 0])
        self.LeftWallLine.position = (*(carPos + lidarModelRot.dot(leftWall - wallOffset)), *(carPos + lidarModelRot.dot(leftWall + wallOffset)))
        self.RightWallLine.position = (*(carPos + lidarModelRot.dot(rightWall - wallOffset)), *(carPos + lidarModelRot.dot(rightWall + wallOffset)))

        self.TargetCircle.visible = True
        self.ArcPath.visible = True
        self.TestPoint.visible = True

        y = polar2Rect(1, env.poses_theta[agentIndex])
        x = np.array([y[1], -y[0]])
        carRot = np.column_stack([x, y])
        carPos = np.array([env.poses_x[agentIndex], env.poses_y[agentIndex]])
        carBackPos = carPos - self.LENGTH/2*y
        carFrontPos = carPos + self.LENGTH/2*y
        # self.TargetPoint = carRot.transpose().dot(mousePos/50 - carFrontPos)
        targetPointAbsPos = carFrontPos + carRot.dot(self.TargetPoint)
        self.TargetCircle.position = 50 * targetPointAbsPos

        if np.abs(np.dot((targetPointAbsPos - carBackPos)/np.linalg.norm(targetPointAbsPos - carBackPos), y) - 1) < 1e-3:
            self.LinePath.visible = True
            self.ArcPath.visible = False
            self.LinePath.position = (*carBackPos*50, *(50*targetPointAbsPos))
        else:
            self.LinePath.visible = False
            self.ArcPath.visible = True
            a = targetPointAbsPos[0]
            b = targetPointAbsPos[1]
            c = carBackPos[0]
            d = carBackPos[1]
            theta = np.pi/2 + env.poses_theta[agentIndex]
            r = (a*a + b*b - 2*a*c + c*c - 2*b*d + d*d)/(2*(a*np.cos(theta) - c*np.cos(theta) + b*np.sin(theta) - d*np.sin(theta)))
            self.TestPoint.position = 50*(carBackPos - r*x)
            self.ArcPath.position = 50*(carBackPos - r*x)
            self.ArcPath._radius = 50*r
            self.ArcPath._update_position()
        # self.LinePath.visible = False
        # self.ArcPath.visible = False

        # Add to history plots
        newTargetCircle = shapes.Circle(0, 0, 1, color=(0, 255, 0), batch=renderer.batch)
        newTargetCircle.position = self.TargetCircle.position
        currentCarPosCircle = shapes.Circle(0, 0, 1, color=(255, 255, 255), batch=renderer.batch)
        currentCarPosCircle.position = 50*carPos
        self.TargetPointHistMarkers.append(newTargetCircle)
        self.CarPathHistMarkers.append(currentCarPosCircle)


    def plan(self, obs, lidarModel, _=1):
        # angle = np.arctan2(-self.TargetPoint[0], self.TargetPoint[1])
        w, pos, rot = lidarModel[0], lidarModel[1], lidarModel[2]
        targetPoint = np.array([w / 2, self.LOOKAHEAD_DIST]) # this is relative to track's coordinate frame
        carRotX = np.array([np.cos(rot), np.sin(rot)])
        carRotY = np.array([np.cos(rot + np.pi/2), np.sin(rot + np.pi/2)])
        carRot = np.column_stack([carRotX, carRotY])
        self.TargetPoint = carRot.transpose().dot(targetPoint - np.array([pos, 0]))
        targetPoint = self.TargetPoint + np.array([0, self.LENGTH]) # relative to back of car
        angle = np.arctan2(-targetPoint[0], targetPoint[1])
        distance = np.linalg.norm(targetPoint)
        steeringAngle = np.arctan(2*self.LENGTH*np.sin(angle)/distance)

        speedInterpolation = 2*abs(steeringAngle)/np.pi
        speed = self.MAX_SPEED + speedInterpolation*(self.MIN_SPEED - self.MAX_SPEED)

        return [steeringAngle, speed]

class LidarMapPlanner:
    NUM_TARGET_POINTS = 40
    FOLLOW_DISTANCE = 16
    MAX_SPEED = 8
    MIN_SPEED = 0
    CAR_WIDTH = 0.31 + 0.2
    DISPARITY_THRESHOLD = 2 # Flag a difference as a disparity if greater than this

    def __init__(self):
        self.ShapesInitialized = False
        self.TargetPoints = None
        self.ChosenTarget = None

    def initShapes(self, renderer):
        self.LeftWallLine = shapes.Line(0, 0, 0, 0, width=2, color=(0, 255, 0), batch=renderer.batch)
        self.RightWallLine = shapes.Line(0, 0, 0, 0, width=2, color=(0, 255, 0), batch=renderer.batch)
        self.LeftWallArc = shapes.Arc(0, 0, 50, segments=100, color=(0, 255, 0), batch=renderer.batch)
        self.RightWallArc = shapes.Arc(0, 0, 50, segments=100, color=(0, 255, 0), batch=renderer.batch)
        self.TargetPointCircles = []
        for _ in range(self.NUM_TARGET_POINTS):
            circle = shapes.Circle(0, 0, 2, color=(0, 0, 0), batch=renderer.batch)
            self.TargetPointCircles.append(circle)
            circle.visible = False

        self.ShapesInitialized = True

    def render(self, env, renderer, agentIndex, lidarModel, mousePos):

        # Position and rotation of lidar model
        lidarModelForwardDir = polar2Rect(1, env.poses_theta[agentIndex] - lidarModel[2])
        carPos = 50 * np.array([env.poses_x[agentIndex], env.poses_y[agentIndex]])
        lidarModelRot = np.column_stack([np.array([lidarModelForwardDir[1], -lidarModelForwardDir[0]]), lidarModelForwardDir])

        self.LeftWallArc.visible = False
        self.RightWallArc.visible = False
        self.LeftWallLine.visible = True
        self.RightWallLine.visible = True

        wallLength = 20 * 50
        wallOffset = np.array([0, wallLength/2])

        leftWall = 50*np.array([-lidarModel[1], 0])
        rightWall = 50*np.array([lidarModel[0] - lidarModel[1], 0])

        self.LeftWallLine.position = (*(carPos + lidarModelRot.dot(leftWall - wallOffset)), *(carPos + lidarModelRot.dot(leftWall + wallOffset)))
        self.RightWallLine.position = (*(carPos + lidarModelRot.dot(rightWall - wallOffset)), *(carPos + lidarModelRot.dot(rightWall + wallOffset)))

        if self.TargetPoints is not None:
            for i, circle in enumerate(self.TargetPointCircles):
                circle.visible = True
                pos, valid = self.TargetPoints[i]
                circle.position = (*(carPos + 50*lidarModelRot.dot(pos)),)
                if i == self.ChosenTarget:
                    circle.radius = 4
                    circle.color = (0, 255, 255)
                elif valid:
                    circle.radius = 2
                    circle.color = (0, 255, 0)
                else:
                    circle.radius = 2
                    circle.color = (255, 0, 0)
        self.LeftWallArc.visible = True
        self.RightWallArc.visible = True
        self.LeftWallLine.visible = True
        self.RightWallLine.visible = True

        if abs(lidarModel[3]) > 0.001:
            radius = 1/lidarModel[3]
            r1 = radius - np.sign(radius)*lidarModel[0]/2 # radius of inner curve
            r2 = radius + np.sign(radius)*lidarModel[0]/2 # radius of outer curve
            if lidarModel[3] > 0:
                self.LeftWallArc._radius = 50*abs(r1)
                self.LeftWallArc.position = carPos + 50*(-lidarModel[1] - abs(r1))*lidarModelRot[:, 0]
                self.RightWallArc._radius = 50*abs(r2)
                self.RightWallArc.position = carPos + 50*(lidarModel[0] - lidarModel[1] - abs(r2))*lidarModelRot[:, 0]
            else:
                self.LeftWallArc._radius = 50*abs(r2)
                self.LeftWallArc.position = carPos + 50*(-lidarModel[1] + abs(r2))*lidarModelRot[:, 0]
                self.RightWallArc._radius = 50*abs(r1)
                self.RightWallArc.position = carPos + 50*(lidarModel[0] - lidarModel[1] + abs(r1))*lidarModelRot[:, 0]
        else:
            self.LeftWallArc.visible = False
            self.RightWallArc.visible = False

    def evaluateTargetPoints(self, followDistance, curved, obs, lidarModel, numTargetPoints, offset):
        carPos = np.array([lidarModel[1], 0])

        curveRadius, leftRadius = None, None
        if lidarModel[3] != 0 and curved:
            curveRadius = 1/lidarModel[3]
            leftRadius = curveRadius - lidarModel[0]/2

        currentValidStart = None
        currentMiddleValid = None

        validPoints = [] # points that are in the middle of a gap along with the size of its gap
        targetPoints = [] # all points that were considered along with its angle, distance from the car, and validity
        currentTargetPosOffset = -offset

        for i in range(numTargetPoints):

            # Calculate targetPos
            currentTargetPosOffset += (lidarModel[0] + 2*offset)/(self.NUM_TARGET_POINTS + 1)
            targetPos = None
            if lidarModel[3] != 0 and curved:
                targetPos = circularOffset(currentTargetPosOffset, np.clip(followDistance/curveRadius, -np.pi/2, np.pi/2), leftRadius)
            else:
                targetPos = np.array([currentTargetPosOffset, followDistance])

            # Calculate angle and its obs index, distance, validity
            targetOffset = targetPos - carPos
            angle = np.arctan2(targetOffset[1], targetOffset[0]) - (lidarModel[2] + np.pi/2)
            obsIndex = int(np.round((angle + np.pi/2 + np.pi / 4)/(3*np.pi/2) * (len(obs) - 1)))
            offsetDistance =  np.linalg.norm(targetOffset)
            invalid = obsIndex < 0 or obsIndex > len(obs) - 1 or obs[obsIndex] <= offsetDistance

            targetPoints.append((targetPos, angle,  offsetDistance, not invalid))

            if invalid:
                if currentValidStart is not None and currentMiddleValid is not None and (i - 1) - currentValidStart >= 0:
                    validPoints.append((currentMiddleValid, (i - 1) - currentValidStart))
                currentValidStart = None
                currentMiddleValid = None
            else:
                if currentValidStart is None:
                    currentValidStart = i

                currentMiddleValid = (currentValidStart + i)//2
        if currentValidStart is not None and currentMiddleValid is not None and self.NUM_TARGET_POINTS - 1 - currentValidStart >= 0:
            validPoints.append((currentMiddleValid, self.NUM_TARGET_POINTS - 1 - currentValidStart))

        return targetPoints, validPoints



    def plan(self, obs, lidarModel):
        deltas = obs[1:] - obs[:-1]
        self.LeftDisparities = np.argwhere(deltas > self.DISPARITY_THRESHOLD).flatten()
        self.RightDisparities = (np.argwhere(deltas < -self.DISPARITY_THRESHOLD) + 1).flatten()
        # Extend left disparities
        for disparityIndex in self.LeftDisparities:
            startPoint: npt.NDArray[np.float_] = getPoint(obs, disparityIndex)
            smallerDistance = obs[disparityIndex]
            i = disparityIndex
            while True:
                i += 1
                obs[i] = min(obs[i], smallerDistance)
                # Calculate distance from starting point
                # Stop extending when distance exceeds half of car width
                d = float(np.linalg.norm(polar2Rect(smallerDistance, index2Angle(i)) - startPoint))
                if d >= self.CAR_WIDTH/2: break
                if i >= len(obs) - 1:
                    break

        # Extend right disparities (TODO: extract the common logic between this and previous loop)
        for disparityIndex in self.RightDisparities:
            startPoint: npt.NDArray[np.float_] = getPoint(obs, disparityIndex)
            smallerDistance = obs[disparityIndex]
            i = disparityIndex
            while True:
                i -= 1
                obs[i] = min(obs[i], smallerDistance)
                # Calculate distance from starting point
                # Stop extending when distance exceeds half of car width
                d = np.linalg.norm(polar2Rect(smallerDistance, index2Angle(i)) - startPoint)
                if d >= self.CAR_WIDTH/2: break
                if i <= 0:
                    break

        # In this coordinate space, origin is left side of the track on the same level as the car
        carPos = np.array([lidarModel[1], 0])

        chosenTarget = None
        targetPoints = []
        chosenAngle = 0
        for followDistance in range(self.FOLLOW_DISTANCE, 0, -1):
            targetPoints, validPoints = self.evaluateTargetPoints(followDistance, True, obs, lidarModel, self.NUM_TARGET_POINTS, 1)

            if len(validPoints) > 0:
                validPoints.sort(key = lambda x:targetPoints[x[0]][2], reverse=True)
                selectedValidPoint = None

                # First try and find valid point with gap length above threshold
                for point, gapLength in validPoints:
                    print("selecting longest gap")
                    if gapLength >= 1:
                        selectedValidPoint = point
                        break

                # If failed, then use the point with greatest gap length, not farthest distance
                if selectedValidPoint is None:
                    print("selecting biggest gap")
                    validPoints.sort(key = lambda x:x[1], reverse=True)
                    selectedValidPoint = validPoints[0][0]

                chosenTarget = selectedValidPoint

                chosenAngle = targetPoints[chosenTarget][1]
                break

        if chosenTarget is None:
            print("failed")
            chosenTarget = self.NUM_TARGET_POINTS // 2
            chosenAngle = targetPoints[chosenTarget][1]

        self.ChosenTarget = chosenTarget
        if self.TargetPoints is None:
            self.TargetPoints = []
        self.TargetPoints.clear()
        for point, _, _, valid in targetPoints:
            self.TargetPoints.append((point - carPos, valid)) # renderer assumes points are relative to car, not left side of track

        speedInterpolation = 2*abs(chosenAngle)/np.pi
        speed = self.MAX_SPEED + speedInterpolation*(self.MIN_SPEED - self.MAX_SPEED)
        return [chosenAngle/1.25,speed]

class WallFollowingPointFollow:
    WALL_OFFSET = 300
    WALL_LENGTH = 20
    TARGET_DISTANCE = 0.6
    WALL_FOLLOWING_THRESHOLD = 8 # Wall follow if closest disparity is farther than this

    CAR_WIDTH = 0.31 + 0.2
    DISPARITY_THRESHOLD = 3 # Flag a difference as a disparity if greater than this
    WALL_DISTANCE_OVERRIDE = 0.2 # Override disparity extender with 0 steering angle if wall is closer than this

    E_STOP_DIST = 0.5 # Try and completely stop if forward distance is less than this
    MIN_DIST = 1 # Go at min speed at this distance
    MAX_DIST = 20 # Go at max speed at this distance

    MAX_SPEED = 6
    MIN_SPEED = 1

    def __init__(self):

        # General state variables
        self.CurrentObs = None
        self.LeftDisparities = np.empty(0)
        self.RightDisparities = np.empty(0)

        # Wall following state variables
        self.TargetPoint = None
        self.CurrentWallDirection = None
        self.TargetOffset = None
        self.FollowingRight = True

        self.WallFollowingShapes = {}
        self.DisparityShapes = {}
        self.ShapesInitialized = False

        # Temporary
        self.Mode = 0 # 0 is wall following, 1 is gap following

    def initShapes(self, renderer):
        self.ShapesInitialized = True

        self.WallFollowingShapes["P0"] = shapes.Circle(0, 0, 2, color=(0,255,0), batch=renderer.batch)
        self.WallFollowingShapes["P1"] = shapes.Circle(0, 0, 2, color=(0,255,0), batch=renderer.batch)
        self.WallFollowingShapes["WallPoint"] = shapes.Circle(0, 0, 2, color=(255,255,255), batch=renderer.batch)
        self.WallFollowingShapes["TargetPoint"] = shapes.Circle(0, 0, 2, color=(0,255,0), batch=renderer.batch)

        self.WallFollowingShapes["P0P1Line"] = shapes.Line(0, 0, 0, 0, 1, color=(0, 255, 0), batch=renderer.batch)
        self.WallFollowingShapes["TargetPointLine"] = shapes.Line(0, 0, 0, 0, 1, color=(0, 255, 0), batch=renderer.batch)
        self.WallFollowingShapes["WallLine"] = shapes.Line(0, 0, 0, 0, 1, color=(0, 255, 0), batch=renderer.batch)

        self.DisparityShapes["Tris"] = []
        self.DisparityShapes["Points"] = []
        self.DisparityShapes["Lines"] = []
        for _ in range(20):
            tri = shapes.Triangle(0, 0, 0, 0, 0, 0, color=(255, 0, 0), batch=renderer.batch)
            tri.opacity = 64
            line = shapes.Line(0, 0, 0, 0, color=(255, 0, 0), batch=renderer.batch)
            point = shapes.Circle(0, 0, 3, color=(255, 255, 255), batch=renderer.batch)
            self.DisparityShapes["Tris"].append(tri)
            self.DisparityShapes["Points"].append(point)
            self.DisparityShapes["Lines"].append(line)

    def plan(self, obs):
        self.CurrentObs = obs

        # Find disparities
        deltas = obs[1:] - obs[:-1]

        # For any disparity, keep track of the index of the smaller reading
        # Left disparity means large difference with the next element in the array (counter clockwise)
        # Right disparity means large difference with the previous element in the array (clockwise)
        self.LeftDisparities = np.argwhere(deltas > self.DISPARITY_THRESHOLD).flatten()
        self.RightDisparities = (np.argwhere(deltas < -self.DISPARITY_THRESHOLD) + 1).flatten()
        closestLeftDisparity = min(self.LeftDisparities, key=lambda i:obs[i] if len(obs)//6 <= len(obs) < 5*len(obs)//6 else float('inf'), default=None)
        closestRightDisparity = min(self.RightDisparities, key=lambda i:obs[i] if len(obs)//6 <= len(obs) < 5*len(obs)//6 else float('inf'), default=None)
        disparityDistance = float('inf')
        if closestLeftDisparity is not None:
            disparityDistance = obs[closestLeftDisparity]
            # print(f"Closest left disparity: {disparityDistance}")
            self.FollowingRight = False
        if closestRightDisparity is not None and obs[closestRightDisparity] < disparityDistance:
            disparityDistance = obs[closestRightDisparity]
            # print(f"Closest right disparity: {disparityDistance}")
            self.FollowingRight = True

        if disparityDistance <= self.WALL_FOLLOWING_THRESHOLD:
            # print("\r\x1b[2Kdisparity extender", end="")
            # print(f"{len(self.RightDisparities)+len(self.LeftDisparities)}")
            self.Mode = 1

            # Extend left disparities
            for disparityIndex in self.LeftDisparities:
                startPoint: npt.NDArray[np.float_] = getPoint(obs, disparityIndex)
                smallerDistance = obs[disparityIndex]
                i = disparityIndex
                while True:
                    i += 1
                    obs[i] = min(obs[i], smallerDistance)
                    # Calculate distance from starting point
                    # Stop extending when distance exceeds half of car width
                    d = np.linalg.norm(polar2Rect(smallerDistance, index2Angle(i)) - startPoint)
                    if d >= self.CAR_WIDTH/2: break
                    if i >= 1079:
                        break

            # Extend right disparities (TODO: extract the common logic between this and previous loop)
            for disparityIndex in self.RightDisparities:
                startPoint: npt.NDArray[np.float_] = getPoint(obs, disparityIndex)
                smallerDistance = obs[disparityIndex]
                i = disparityIndex
                while True:
                    i -= 1
                    obs[i] = min(obs[i], smallerDistance)
                    # Calculate distance from starting point
                    # Stop extending when distance exceeds half of car width
                    d = np.linalg.norm(polar2Rect(smallerDistance, index2Angle(i)) - startPoint)
                    if d >= self.CAR_WIDTH/2: break
                    if i <= 0:
                        break

            # Steer towards longest gap
            steeringAngle = index2Angle(np.argmax(obs[len(obs)//6:5*len(obs)//6]) + len(obs)//6) - np.pi/2
            speedInterpolation = 2*abs(steeringAngle)/np.pi
            speed = self.MAX_SPEED + speedInterpolation*(self.MIN_SPEED - self.MAX_SPEED)

            # speed = 0
            # forwardDistance = obs[len(obs)//2]
            # if self.E_STOP_DIST <= forwardDistance < self.MIN_DIST:
            #     speed = self.MIN_SPEED
            # elif  self.MIN_DIST <= forwardDistance <= self.MAX_DIST:
            #     interpolation = (forwardDistance - self.MIN_DIST)/self.MAX_DIST
            #     speed = self.MIN_SPEED + interpolation*(self.MAX_SPEED - self.MIN_SPEED)
            # elif forwardDistance > self.MAX_DIST:
            #     speed = self.MAX_SPEED

            # If there is a wall close to the rear of the car in the direction of the steering, go straight instead
            # (Keep speed that was calculated)
            if steeringAngle >= 0:
                if min(obs[4*len(obs)//6:]) < self.WALL_DISTANCE_OVERRIDE:
                    steeringAngle = 0
            elif steeringAngle < 0:
                if min(obs[:2*len(obs)//6]) < self.WALL_DISTANCE_OVERRIDE:
                    steeringAngle = 0

            return [steeringAngle/2, speed]

        self.Mode = 0
        # print("\r\x1b[2Kwall follow", end="")

        # Get wall look ahead
        wallI = None
        if self.FollowingRight:
            wallI = np.argmin(obs[:len(obs)//2])
            wallI = 180
        else:
            wallI = np.argmin(obs[len(obs)//2:]) + len(obs)//2
            wallI = 900
        wallOffsetIndexDir = 1 if self.FollowingRight else -1
        p0Index = wallI + wallOffsetIndexDir*(self.WALL_OFFSET)
        p1Index = wallI + wallOffsetIndexDir*(self.WALL_OFFSET + self.WALL_LENGTH)
        self.WallPoint = getPoint(obs, wallI)
        self.p0: npt.NDArray[np.float_]  = getPoint(obs, p0Index)
        self.p1: npt.NDArray[np.float_]  = getPoint(obs, p1Index)
        gapDistance = abs(obs[p0Index] - obs[p1Index])

        if gapDistance < 100 or self.CurrentWallDirection is None:
            self.CurrentWallDirection = wallOffsetIndexDir*(self.p1 - self.p0)
            self.CurrentWallDirection = self.CurrentWallDirection / np.linalg.norm(self.CurrentWallDirection)

        wallNormal: npt.NDArray[np.float_]  = np.array([-self.CurrentWallDirection[1], self.CurrentWallDirection[0]])

        if gapDistance < 100 or self.TargetOffset is None:
            newTargetPoint = .5*self.p0 + .5*self.p1 + self.TARGET_DISTANCE*wallNormal
            self.TargetPoint = newTargetPoint
            self.TargetOffset = self.TargetPoint - self.p0
        else:
            #self.TargetPoint = self.p0 + self.TargetOffset
            print("h")

        # Deterimine controls to reach target point
        angle = np.arctan2(-self.TargetPoint[0], self.TargetPoint[1])
        speedInterpolation = 2*abs(angle)/np.pi
        speed = self.MAX_SPEED + speedInterpolation*(self.MIN_SPEED - self.MAX_SPEED)
        # speed = 0
        # forwardDistance = obs[len(obs)//2]
        # if self.E_STOP_DIST <= forwardDistance < self.MIN_DIST:
        #     speed = self.MIN_SPEED
        # elif  self.MIN_DIST <= forwardDistance <= self.MAX_DIST:
        #     interpolation = (forwardDistance - self.MIN_DIST)/self.MAX_DIST
        #     speed = self.MIN_SPEED + interpolation*(self.MAX_SPEED - self.MIN_SPEED)
        # elif forwardDistance > self.MAX_DIST:
        #     speed = self.MAX_SPEED

        return [angle/2, speed]

    def render(self, env, renderer, agentIndex, lidarModel, mousePos):

        # Position and rotation matrix of car
        carPos = 50 * np.array([env.poses_x[agentIndex], env.poses_y[agentIndex]])
        y = polar2Rect(1, env.poses_theta[agentIndex])
        x = np.array([y[1], -y[0]])
        carRot = np.column_stack([x, y])

        # Position disparity tris
        for tri in self.DisparityShapes["Tris"]:
            tri.visible = False
        for point in self.DisparityShapes["Points"]:
            point.visible = False
        for line in self.DisparityShapes["Lines"]:
            line.visible = False
        currentTri = 0
        currentPoint = 0
        currentLine = 0
        rightSideAngle = env.poses_theta[agentIndex] - np.pi/2
        for i in self.LeftDisparities:
            p0Angle = rightSideAngle + index2Angle(i)
            p1Angle = rightSideAngle + index2Angle(i + 1)
            p0 = carPos + 50*self.CurrentObs[i]*np.array([np.cos(p0Angle), np.sin(p0Angle)])
            p1 = carPos + 50*self.CurrentObs[i + 1]*np.array([np.cos(p1Angle), np.sin(p1Angle)])

            self.DisparityShapes["Tris"][currentTri].position = (carPos[0], carPos[1], p0[0], p0[1], p1[0], p1[1])
            self.DisparityShapes["Points"][currentPoint].position = (p0[0], p0[1])
            self.DisparityShapes["Points"][currentPoint + 1].position = (p1[0], p1[1])
            self.DisparityShapes["Lines"][currentLine].position = (carPos[0], carPos[1], p0[0], p0[1])
            self.DisparityShapes["Lines"][currentLine + 1].position = (carPos[0], carPos[1], p1[0], p1[1])

            self.DisparityShapes["Tris"][currentTri].visible = True
            self.DisparityShapes["Points"][currentPoint].visible = True
            self.DisparityShapes["Points"][currentPoint + 1].visible = True
            self.DisparityShapes["Lines"][currentLine].visible = True
            self.DisparityShapes["Lines"][currentLine + 1].visible = True

            currentTri += 1
            currentPoint += 2
            currentLine += 2
            if currentTri >= len(self.DisparityShapes["Tris"]): break
        for i in self.RightDisparities:
            p0Angle = rightSideAngle + index2Angle(i)
            p1Angle = rightSideAngle + index2Angle(i - 1)
            p0 = carPos + 50*self.CurrentObs[i]*np.array([np.cos(p0Angle), np.sin(p0Angle)])
            p1 = carPos + 50*self.CurrentObs[i - 1]*np.array([np.cos(p1Angle), np.sin(p1Angle)])

            self.DisparityShapes["Tris"][currentTri].position = (carPos[0], carPos[1], p0[0], p0[1], p1[0], p1[1])
            self.DisparityShapes["Points"][currentPoint].position = (p0[0], p0[1])
            self.DisparityShapes["Points"][currentPoint + 1].position = (p1[0], p1[1])
            self.DisparityShapes["Lines"][currentLine].position = (carPos[0], carPos[1], p0[0], p0[1])
            self.DisparityShapes["Lines"][currentLine + 1].position = (carPos[0], carPos[1], p1[0], p1[1])

            self.DisparityShapes["Tris"][currentTri].visible = True
            self.DisparityShapes["Points"][currentPoint].visible = True
            self.DisparityShapes["Points"][currentPoint + 1].visible = True
            self.DisparityShapes["Lines"][currentLine].visible = True
            self.DisparityShapes["Lines"][currentLine + 1].visible = True

            currentTri += 1
            currentPoint += 2
            currentLine += 2
            if currentTri >= len(self.DisparityShapes["Tris"]): break

        if self.Mode == 0:
            p0 = carPos + 50*carRot.dot(self.p0)
            p1 = carPos + 50*carRot.dot(self.p1)
            pMiddle = .5*p0 + .5*p1
            wallPoint = carPos + 50*carRot.dot(self.WallPoint)
            targetPoint = carPos + 50*carRot.dot(self.TargetPoint)

            for _, shape in self.WallFollowingShapes.items():
                shape.visible = True
            self.WallFollowingShapes["P0"].position = (p0[0], p0[1])
            self.WallFollowingShapes["P1"].position = (p1[0], p1[1])
            self.WallFollowingShapes["WallPoint"].position = (wallPoint[0], wallPoint[1])
            self.WallFollowingShapes["TargetPoint"].position = (targetPoint[0], targetPoint[1])

            self.WallFollowingShapes["P0P1Line"].position = (p0[0], p0[1], p1[0], p1[1])
            self.WallFollowingShapes["TargetPointLine"].position = (pMiddle[0], pMiddle[1], targetPoint[0], targetPoint[1])
            self.WallFollowingShapes["WallLine"].position = (carPos[0], carPos[1], wallPoint[0], wallPoint[1])
        elif self.Mode == 1:
            for _, shape in self.WallFollowingShapes.items():
                shape.visible = False

class LongestReachablePathPlanner:
    MAX_SPEED = 6
    MIN_SPEED = 4
    CAR_WIDTH = 0.31 + 0.05
    ADJUSTMENT_STEP = 5

    @staticmethod
    def getCoordinates(r, angle):
        return np.array([r*np.cos(angle), r*np.sin(angle)])

    @staticmethod
    def index2Angle(i, maxIndex, startAngle, endAngle):
        angleRange = endAngle - startAngle
        return  i/maxIndex * angleRange + startAngle
    
    def __init__(self):
        self.pid = PID(-1, 0, 0,setpoint=0)

    def plan(self, obs):
        octantN = len(obs)//6

        frontIndexStart = 1*octantN
        frontIndexEnd = 5*octantN

        maxI = np.argmax(obs[frontIndexStart:frontIndexEnd]) + frontIndexStart
        originalI = maxI
        lidarOrigin: npt.NDArray[np.int_] = np.array([0, 0])
        carWidthOffset: npt.NDArray[np.int_] = np.array([self.CAR_WIDTH, 0])
        p0 = lidarOrigin - carWidthOffset
        p2 = lidarOrigin + carWidthOffset

        iOffset = 0
        iDirection = 1 if obs[originalI + self.ADJUSTMENT_STEP] > obs[originalI - self.ADJUSTMENT_STEP] else -1
        switchedDirection = False
        while True:
            distantPoint: npt.NDArray[np.int_] = LongestReachablePathPlanner.getCoordinates(obs[maxI], LongestReachablePathPlanner.index2Angle(maxI, len(obs) - 1, -np.pi/4, 5*np.pi/4))
            p1 = distantPoint - carWidthOffset
            basis = np.linalg.inv(np.column_stack([p2 - p0, p1 - p0]))
            numObstacles = 0

            for i in range(0, len(obs) - 1):
                dist = obs[i]
                angle = LongestReachablePathPlanner.index2Angle(i, len(obs) - 1, -np.pi/4, 5*np.pi/4)
                point = LongestReachablePathPlanner.getCoordinates(dist, angle)
                changeOfBasis = basis.dot(point - p0)
                inRegion = 0 <= changeOfBasis[0] <= 1 and 0 <= changeOfBasis[1] <= 1
                if inRegion and changeOfBasis[1] < 0.8:
                    numObstacles += 1
                    if maxI != originalI:
                        break

            if numObstacles == 0:
                # we found an angle where there were no other points in the path
                break

            # if maxI > originalI:
            #     maxI = originalI - iOffset
            # else:
            #     iOffset += self.ADJUSTMENT_STEP
            #     maxI = originalI + iOffset
            maxI += self.ADJUSTMENT_STEP * iDirection
            maxI = np.clip(maxI, 0, len(obs) - 1)
            if maxI == 0 or maxI == len(obs) - 1:
                if not switchedDirection:
                    iDirection *= -1
                    maxI = originalI + self.ADJUSTMENT_STEP*iDirection
                else:
                    print("could not find adjustment")
                    break

        angle = LongestReachablePathPlanner.index2Angle(maxI, len(obs) - 1, -np.pi/4, 5*np.pi/4) - np.pi/2
        control = self.pid(float(angle))
        if control is None: control = angle
        speedInterpolation = 2*abs(control)/np.pi
        return [control, self.MAX_SPEED*(1 - speedInterpolation) + self.MIN_SPEED*speedInterpolation]
    def render(self):
        pass

class GapFollower:

    BUBBLE_RADIUS = 160
    PREPROCESS_CONV_SIZE = 3
    BEST_POINT_CONV_SIZE = 80
    MAX_LIDAR_DIST = 3000000
    STRAIGHTS_SPEED = 8.0
    CORNERS_SPEED = 5.0
    STRAIGHTS_STEERING_ANGLE = np.pi / 18  # 10 degrees
    def __init__(self):
        # used when calculating the angles of the LiDAR data
        self.radians_per_elem = None
    def preprocess_lidar(self, ranges):
        """ Preprocess the LiDAR scan array. Expert implementation includes:
            1.Setting each value to the mean over some window
            2.Rejecting high values (eg. > 3m)
        """
        self.radians_per_elem = (2*np.pi) / len(ranges)
	# we won't use the LiDAR data from directly behind us
        proc_ranges = np.array(ranges[135:-135])
        # sets each value to the mean over a given window
        proc_ranges = np.convolve(proc_ranges, np.ones(self.PREPROCESS_CONV_SIZE), 'same') / self.PREPROCESS_CONV_SIZE
        proc_ranges = np.clip(proc_ranges, 0, self.MAX_LIDAR_DIST)
        return proc_ranges

    def find_max_gap(self, free_space_ranges):
        """ Return the start index & end index of the max gap in free_space_ranges
            free_space_ranges: list of LiDAR data which contains a 'bubble' of zeros
        """
        # mask the bubble
        masked = np.ma.masked_where(free_space_ranges==0, free_space_ranges)
        # get a slice for each contigous sequence of non-bubble data
        slices = np.ma.notmasked_contiguous(masked)
        max_len = slices[0].stop - slices[0].start
        chosen_slice = slices[0]
        # I think we will only ever have a maximum of 2 slices but will handle an
        # indefinitely sized list for portablility
        for sl in slices[1:]:
            sl_len = sl.stop - sl.start
            if sl_len > max_len:
                max_len = sl_len
                chosen_slice = sl
        return chosen_slice.start, chosen_slice.stop

    def find_best_point(self, start_i, end_i, ranges):
        """Start_i & end_i are start and end indices of max-gap range, respectively
        Return index of best point in ranges
	Naive: Choose the furthest point within ranges and go there
        """
        # do a sliding window average over the data in the max gap, this will
        # help the car to avoid hitting corners
        averaged_max_gap = np.convolve(ranges[start_i:end_i], np.ones(self.BEST_POINT_CONV_SIZE), 'same') / self.BEST_POINT_CONV_SIZE
        return averaged_max_gap.argmax() + start_i

    def get_angle(self, range_index, range_len):
        """ Get the angle of a particular element in the LiDAR data and transform it into an appropriate steering angle
        """
        lidar_angle = (range_index - (range_len/2)) * self.radians_per_elem
        steering_angle = lidar_angle / 2
        return steering_angle

    def plan(self, ranges):
        """ Process each LiDAR scan as per the Follow Gap algorithm & publish an AckermannDriveStamped Message
        """
        proc_ranges = self.preprocess_lidar(ranges)
        #Find closest point to LiDAR
        closest = proc_ranges.argmin()

        #Eliminate all points inside 'bubble' (set them to zero)
        min_index = closest - self.BUBBLE_RADIUS
        max_index = closest + self.BUBBLE_RADIUS
        if min_index < 0: min_index = 0
        if max_index >= len(proc_ranges): max_index = len(proc_ranges)-1
        proc_ranges[min_index:max_index] = 0

        #Find max length gap
        gap_start, gap_end = self.find_max_gap(proc_ranges)

        #Find the best point in the gap 
        best = self.find_best_point(gap_start, gap_end, proc_ranges)

        #Publish Drive message
        steering_angle = self.get_angle(best, len(proc_ranges))
        if abs(steering_angle) > self.STRAIGHTS_STEERING_ANGLE:
            speed = self.CORNERS_SPEED
        else: speed = self.STRAIGHTS_SPEED
        return [steering_angle, speed]
