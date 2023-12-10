from warnings import warn
from scipy.optimize import minimize
import numpy as np
from planners import index2Angle

obsIncrement = 10

# Determine distance bewteen an angle from a point and a circle
def distanceToCircle(curvature, pos, angle):
    r = 1/curvature
    return np.sqrt(r**2 + (r - pos)**2 - 2*r*(r - pos)*np.cos(angle - np.arcsin((1 - curvature*pos)*np.sin(angle))))

# Make angle relative to curvature and position's ref angle
# Standard ref angle is positive x axis
# Curvature flipping sign flips ref angle: Positive curvature goes left, negative goes right
# Pos relative to circle also flips sign: Positive pos is inside, negative pos is outside
# Therefore:
#   positive curvature, positive pos -> ref angle is unchanged
#   positive curvature, negative pos -> ref angle is flipped
#   negative curvature, positive pos -> ref angle is unchanged
#   negative curvature, negative pos -> ref angle is flipped
# This helper takes angle relative to standard reference (positive x) and gives the angle
# relative to what the reference would be under the given curvature and pos
def normalizeAngle(angle, curvature, pos):
    angle = np.fmod(angle, 2*np.pi)
    if angle < 0:
        angle += 2*np.pi
    if np.sign(pos) == 1:
        if 0 <= angle < np.pi:
            return angle
        else:
            return 2*np.pi - angle
    else:
        return angle - np.pi

# Returns the max angle from the reference angle where the distance from exterior point to circle is defined
def exteriorPointAngleLimit(curvature, pos):
    return np.arcsin(1/(curvature * (1/curvature - pos)))

# Given angle, width, position, car rotation, determine what the lidar reading should be under the approximation
def straightLineModel(angle, w, p, rot):
    globalRot = (rot + angle) % (2*np.pi)
    if (-3*np.pi/2 <= globalRot < -np.pi/2) or (np.pi/2 <= globalRot < 3*np.pi/2):
        return -p/np.cos(globalRot)
    elif (-np.pi/2 <= globalRot < np.pi/2) or (3*np.pi/2 <= globalRot < 5*np.pi/2):
        return (w - p)/np.cos(globalRot)

def curvedLineModel(angle, w, p, rot, curvature):
    curvature = np.clip(curvature, (-2/w)*0.99, (2/w)*0.99)
    r = 1/curvature
    r1 = r - np.sign(r)*w/2 # radius of inner curve
    r2 = r + np.sign(r)*w/2 # radius of outer curve

    globalAngle = angle + rot
    innerDistance = -p
    outerDistance = w - p
    if curvature < 0:
        innerDistance, outerDistance = outerDistance, innerDistance
    innerAngle = normalizeAngle(globalAngle, 1/r1, innerDistance)
    outerAngle = normalizeAngle(globalAngle, 1/r2, outerDistance)

    limit = exteriorPointAngleLimit(curvature, innerDistance)

    if abs(innerAngle) > limit:
        # This direction intersects with outer wall
        # return distanceToCircle(1/r2, outerDistance, outerAngle)
        return distanceToCircle(1/r2, outerDistance, outerAngle)
    else:
        # This direction intersects with inner wall
        # return distanceToCircle(1/r1, innerDistance, innerAngle)
        return distanceToCircle(1/r1, innerDistance, innerAngle)

def lidarModel(angle, w, p, rot, curvature):
    if abs(curvature) >= 0.001 and (0 < angle < np.pi):
        return curvedLineModel(angle, w, p, rot, curvature)
    else:
        return straightLineModel(angle, w, p, rot)

def errorFunction(x, obs, filteredIndices):
    if (abs(x[3]) > 2/x[0]): return np.inf
    # if x[3] < 0: return np.inf
    squaredErrs = 0
    errList = []
    for i in range(0, len(obs), obsIncrement):
        if i in filteredIndices: continue
        observedReading = obs[i]
        angle = index2Angle(i)
        modelReading = lidarModel(angle, x[0], x[1], x[2], x[3])
        squaredErr = (modelReading - observedReading)**2
        squaredErrs += squaredErr
    return squaredErrs

# This is gradient of straight line model only
def errorGrad(x, obs):
    wGrad = 0
    pGrad = 0
    rotGrad = 0
    for i in range(0, len(obs), obsIncrement):
        observedReading = obs[i]
        angle = index2Angle(i)
        globalRot = angle + x[2]
        modelReading = lidarModel(angle, x[0], x[1], x[2], x[3])
        dObs = 2*(modelReading - observedReading)

        pGrad += -dObs/np.cos(globalRot)
        if (-3*np.pi/2 <= globalRot < -np.pi/2) or (np.pi/2 <= globalRot < 3*np.pi/2):
            rotGrad += dObs * -x[1]*np.tan(globalRot)/np.cos(globalRot)
        elif (-np.pi/2 <= globalRot < np.pi/2) or (3*np.pi/2 <= globalRot < 5*np.pi/2):
            wGrad += dObs/np.cos(globalRot)
            rotGrad += dObs * (x[0]-x[1])*np.tan(globalRot)/np.cos(globalRot)

    return [wGrad, pGrad, rotGrad]


prevFailed = False
prevRes = None
def getParams(obs, prev=[3,1.5,0,0]):
    global prevFailed
    global prevRes
    if prevFailed:
        prev = [3, 1.5, 0, 0]

    filteredIndices = set()
    padding = 1
    for i in range(len(obs) - 1):
        current = obs[i]
        next = obs[i + 1]
        if abs(current - next) > 2 or current > 10:
            nearestIncrement = int(np.around(i/obsIncrement, decimals=0)*obsIncrement)
            for i in range(-padding, padding + 1):
                filteredIndices.add(nearestIncrement + i*obsIncrement)

    res = minimize(errorFunction, prev, args=(obs, filteredIndices), method='Nelder-Mead')

    if res.success:
        prevFailed = False
        prevRes = res.x
        return res.x, filteredIndices
    else:
        prevFailed = True
        warn("Minimzation failed")
        print(res)
        return prevRes, filteredIndices


if __name__ == "__main__":
    pass
    # For testing validity of lidar model and gradient
    # print(lidarModel(np.pi, 10, 5, 0))
    # print(errorGrad([10, 5, 0], [2])) # compare with computation in mathematica notebook
