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

def index2Angle(i):
    maxIndex = 1080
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

class WallFollowingPointFollow:
    WALL_OFFSET = 300
    WALL_LENGTH = 20
    TARGET_DISTANCE = 0.6
    WALL_FOLLOWING_THRESHOLD = 6 # Wall follow if closest disparity is farther than this

    CAR_WIDTH = 0.31 + 0.2
    DISPARITY_THRESHOLD = 1.5 # Flag a difference as a disparity if greater than this
    WALL_DISTANCE_OVERRIDE = 0.2 # Override disparity extender with 0 steering angle if wall is closer than this

    E_STOP_DIST = 0.5 # Try and completely stop if forward distance is less than this
    MIN_DIST = 1 # Go at min speed at this distance
    MAX_DIST = 20 # Go at max speed at this distance

    MAX_SPEED = 10
    MIN_SPEED = 6

    def __init__(self):
        self.TargetPoint = None
        self.CurrentWallDirection = None
        self.TargetOffset = None
        self.LineVertexList = None
        self.PointVertexList = None
        self.FollowingRight = True

        # Temporary
        self.Mode = 0 # 0 is wall following, 1 is gap following

    def plan(self, obs):

        # Find disparities
        deltas = obs[1:] - obs[:-1]

        # For any disparity, keep track of the index of the smaller reading
        # Left disparity means large difference with the next element in the array (counter clockwise)
        # Right disparity means large difference with the previous element in the array (clockwise)
        leftDisparities = np.argwhere(deltas > self.DISPARITY_THRESHOLD).flatten()
        rightDisparities = (np.argwhere(deltas < -self.DISPARITY_THRESHOLD) + 1).flatten()
        closestLeftDisparity = min(leftDisparities, key=lambda i:obs[i] if len(obs)//6 <= len(obs) < 5*len(obs)//6 else float('inf'), default=None)
        closestRightDisparity = min(rightDisparities, key=lambda i:obs[i] if len(obs)//6 <= len(obs) < 5*len(obs)//6 else float('inf'), default=None)
        disparityDistance = float('inf')
        if closestLeftDisparity is not None:
            disparityDistance = obs[closestLeftDisparity]
            print(f"Closest left disparity: {disparityDistance}")
            self.FollowingRight = False
        if closestRightDisparity is not None and obs[closestRightDisparity] < disparityDistance:
            disparityDistance = obs[closestRightDisparity]
            print(f"Closest right disparity: {disparityDistance}")
            self.FollowingRight = True

        minI = np.argmin(obs[len(obs)//6:-len(obs)//6]) + len(obs)//6
        maxI = np.argmax(obs[len(obs)//6:-len(obs)//6]) + len(obs)//6
        self.NearestPoint = getPoint(obs, minI)
        self.FurthestPoint = getPoint(obs, maxI)

        if disparityDistance <= self.WALL_FOLLOWING_THRESHOLD:
            print("\r\x1b[2Kdisparity extender", end="")
            print(f"{len(rightDisparities)+len(leftDisparities)}")
            self.Mode = 1

            # Extend left disparities
            for disparityIndex in leftDisparities:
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
            for disparityIndex in rightDisparities:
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
            # speedInterpolation = 2*abs(steeringAngle)/np.pi
            # speed = self.MIN_SPEED + speedInterpolation*(self.MAX_SPEED - self.MIN_SPEED)

            speed = 0
            forwardDistance = obs[len(obs)//2]
            if self.E_STOP_DIST <= forwardDistance < self.MIN_DIST:
                speed = self.MIN_SPEED
            elif  self.MIN_DIST <= forwardDistance <= self.MAX_DIST:
                interpolation = (forwardDistance - self.MIN_DIST)/self.MAX_DIST
                speed = self.MIN_SPEED + interpolation*(self.MAX_SPEED - self.MIN_SPEED)
            elif forwardDistance > self.MAX_DIST:
                speed = self.MAX_SPEED

            # If there is a wall close to the rear of the car in the direction of the steering, go straight instead
            # (Keep speed that was calculated)
            if steeringAngle >= 0:
                if min(obs[4*len(obs)//6:]) < self.WALL_DISTANCE_OVERRIDE:
                    steeringAngle = 0
            elif steeringAngle < 0:
                if min(obs[:2*len(obs)//6]) < self.WALL_DISTANCE_OVERRIDE:
                    steeringAngle = 0

            return [steeringAngle, speed]
            
        self.Mode = 0
        print("\r\x1b[2Kwall follow", end="")

        # Get wall look ahead
        wallI = None
        if self.FollowingRight:
            wallI = np.argmin(obs[:len(obs)//2])
            #wallI = 180
        else:
            wallI = np.argmin(obs[len(obs)//2:]) + len(obs)//2
            #wallI = 900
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
        speed = 0
        forwardDistance = obs[len(obs)//2]
        if self.E_STOP_DIST <= forwardDistance < self.MIN_DIST:
            speed = self.MIN_SPEED
        elif  self.MIN_DIST <= forwardDistance <= self.MAX_DIST:
            interpolation = (forwardDistance - self.MIN_DIST)/self.MAX_DIST
            speed = self.MIN_SPEED + interpolation*(self.MAX_SPEED - self.MIN_SPEED)
        elif forwardDistance > self.MAX_DIST:
            speed = self.MAX_SPEED

        return [angle, speed]

    def render(self, env, renderer):
        if self.Mode == 1: return
        carPos = 50 * np.array([env.poses_x[0], env.poses_y[0]])
        y = polar2Rect(1, env.poses_theta[0])
        x = np.array([y[1], -y[0]])
        carRot = np.column_stack([x, y])
        p0 = carPos + 50*carRot.dot(self.p0)
        p1 = carPos + 50*carRot.dot(self.p1)
        pMiddle = .5*p0 + .5*p1
        nearestPoint = carPos + 50*carRot.dot(self.NearestPoint)
        furthestPoint = carPos + 50*carRot.dot(self.FurthestPoint)
        wallPoint = carPos + 50*carRot.dot(self.WallPoint)
        targetPoint = carPos + 50*carRot.dot(self.TargetPoint)

        lineVertices = (
            carPos[0], carPos[1], p0[0], p0[1],
            carPos[0], carPos[1], p1[0], p1[1],
            carPos[0], carPos[1], wallPoint[0], wallPoint[1],
            p0[0], p0[1], p1[0], p1[1],
            pMiddle[0], pMiddle[1], targetPoint[0], targetPoint[1],
            carPos[0], carPos[1], furthestPoint[0], furthestPoint[1],
        )
        lineColors = (
            255, 255, 255,
            255, 255, 255,
            255, 255, 255,
            255, 255, 255,
            255, 255, 255,
            255, 255, 255,
            0, 255, 0,
            0, 255, 0,
            0, 255, 0,
            0, 255, 0,
            255, 0, 0,
            255, 0, 0,
        )

        pointSize = 2
        points = [targetPoint]
        pointVertices = []
        for point in points:
            pointVertices.extend([
                targetPoint[0] - pointSize, targetPoint[1] + pointSize,
                targetPoint[0] + pointSize, targetPoint[1] + pointSize,
                targetPoint[0] + pointSize, targetPoint[1] - pointSize,
                targetPoint[0] - pointSize, targetPoint[1] - pointSize,
             ])

        if self.LineVertexList:
            self.LineVertexList.vertices = lineVertices
        else:
            self.LineVertexList = renderer.batch.add(len(lineVertices)//2, pyglet.gl.GL_LINES, None, ('v2f', lineVertices), ('c3B', lineColors))

        if self.PointVertexList:
            self.PointVertexList.vertices = pointVertices
        else:
            self.PointVertexList = renderer.batch.add(4, pyglet.gl.GL_QUADS, None, ('v2f', pointVertices), ('c3B', (0, 255, 0)*4))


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
