from warnings import warn
from scipy.optimize import minimize
import numpy as np
from planners import index2Angle
from keras.models import load_model

numObservations = 1080
obsIndexStep = 1 # Lower number of observations to reduce computation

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
def straightTrackDistance(angle, w, p, rot, cap=30):
    globalRot = (rot + angle) % (2*np.pi)
    if (-3*np.pi/2 <= globalRot < -np.pi/2) or (np.pi/2 <= globalRot < 3*np.pi/2):
        result = -p/np.cos(globalRot)
    elif (-np.pi/2 <= globalRot < np.pi/2) or (3*np.pi/2 <= globalRot < 5*np.pi/2):
        result = (w - p)/np.cos(globalRot)
    return SetCap(result,cap)

def NonParallelTrackDistance(angle, w, p, rot, theta, cap=30):
    globalRot = (rot + angle) % (2*np.pi)
    if (-3*np.pi/2 <= globalRot < -np.pi/2) or (np.pi/2 <= globalRot < 3*np.pi/2):
        result = -p/np.cos(globalRot)
    elif (-np.pi/2 <= globalRot < np.pi/2) or (3*np.pi/2 <= globalRot < 5*np.pi/2):
        result = (np.sin(np.pi/2-angle)*(w-p))/(np.cos(rot-theta+angle))
    return SetCap(result,cap)
       
def SetCap(a, cap):
    result = min(a, cap)
    return result

def curvedTrackDistance(angle, w, p, rot, curvature):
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

    limit = exteriorPointAngleLimit(1/r1, innerDistance)
    if np.isnan(limit): print(f"limit is nan, radius = {r1}, innerDistance = {innerDistance}")


    if abs(innerAngle) > limit:
        # This direction intersects with outer wall
        val = distanceToCircle(1/r2, outerDistance, outerAngle)
        if np.isnan(val):
            print(f"outer distance is nan, radius = {r2}, outerDistance = {outerDistance}, outerAngle = {outerAngle/np.pi} π, limit = {limit/np.pi} π, actual angle = {angle/np.pi} π")
        return val
    else:
        # This direction intersects with inner wall
        # return distanceToCircle(1/r1, innerDistance, innerAngle)
        val = distanceToCircle(1/r1, innerDistance, innerAngle)
        if np.isnan(val):
            print(f"inner distance is nan, radius = {r1}, innerDistance = {innerDistance}, innerAngle = {innerAngle/np.pi} π, limit = {limit/np.pi} π, actual angle = {angle/np.pi} π")
            val = distanceToCircle(1/r2, outerDistance, outerAngle)
            if np.isnan(val):
                print(f"outer after inner distance is nan, radius = {r2}, outerDistance = {outerDistance}, outerAngle = {outerAngle/np.pi} π, limit = {limit/np.pi} π, actual angle = {angle/np.pi} π")
        return val

def lidarDistance(angle, w, p, rot, theta, curvature, cap=30):
    globalAngle = rot + angle
    if abs(curvature) >= 0.001 and np.sin(globalAngle) > 0:
        return curvedTrackDistance(angle, w, p, rot, curvature)
    else:
        return straightTrackDistance(angle, w, p, rot, cap)
        # return NonParallelTrackDistance(angle, w, p, rot, theta)

def errorFunction(x, obs, filteredIndices, straightLine):
    if not straightLine and (abs(x[3]) > 0.9* 2/x[0]) or (x[0] < 0) or (x[1] < 0) or (x[0] < x[1]): return np.inf
    # if (x[0] < 0) or (x[1] < 0) or (x[0] < x[1]): return np.inf
    # if not (-1 < 1/(x[3] * (1/x[3] - x[1])) < 1):
        # return np.inf
    # if x[3] < 0: return np.inf
    squaredErrs = 0
    if not straightLine:
        for i in range(0, len(obs), obsIndexStep):
            if i in filteredIndices: continue
            observedReading = obs[i]
            angle = index2Angle(i)
            idealReading = lidarDistance(angle, x[0], x[1], x[2], 0 if straightLine else x[3])
            squaredErr = (idealReading - observedReading)**2
            squaredErrs += squaredErr
    else:
        for i in range(0, len(obs), obsIndexStep):
            observedReading = obs[i]
            angle = index2Angle(i)
            idealReading = straightTrackDistance(angle, x[0], x[1], x[2])
            squaredErr = (idealReading - observedReading)**2
            squaredErrs += min(squaredErr, 15)
    return squaredErrs

# This is gradient of straight line model only
def errorGrad(x, obs):
    wGrad = 0
    pGrad = 0
    rotGrad = 0
    for i in range(0, len(obs), obsIndexStep):
        observedReading = obs[i]
        angle = index2Angle(i)
        globalRot = angle + x[2]
        idealReading = lidarDistance(angle, x[0], x[1], x[2], x[3])
        dObs = 2*(idealReading - observedReading)

        pGrad += -dObs/np.cos(globalRot)
        if (-3*np.pi/2 <= globalRot < -np.pi/2) or (np.pi/2 <= globalRot < 3*np.pi/2):
            rotGrad += dObs * -x[1]*np.tan(globalRot)/np.cos(globalRot)
        elif (-np.pi/2 <= globalRot < np.pi/2) or (3*np.pi/2 <= globalRot < 5*np.pi/2):
            wGrad += dObs/np.cos(globalRot)
            rotGrad += dObs * (x[0]-x[1])*np.tan(globalRot)/np.cos(globalRot)

    return [wGrad, pGrad, rotGrad]


prevFailed = False
prevRes = None
def minimizeEstimationError(obs, prev=[3,1.5,0,0]):
    global prevFailed
    global prevRes
    if prevRes is None: prevRes = prev

    filteredIndices = set()
    padding = 1
    for i in range(len(obs) - 1):
        current = obs[i]
        next = obs[i + 1]
        if abs(current - next) > 2 or current > 30:
            nearestIncrement = int(np.around(i/obsIndexStep, decimals=0)*obsIndexStep)
            for i in range(-padding, padding + 1):
                filteredIndices.add(nearestIncrement + i*obsIndexStep)

    straightPrev = prev[:3:]
    straightTrackRes = minimize(errorFunction, straightPrev, args=(obs, filteredIndices, True), method='Nelder-Mead')
    curvedTrackRes = None

    res = None
    x = None
    # if straightTrackRes.fun < curvedTrackRes.fun:
    # if straightTrackRes.fun < 100:
    straight = True

    # Determine whether or not to use straight or curved track estimation
    if straightTrackRes.fun < 30:
        straight = True
    else:
        prev = [3,1.5,0,0.1]
        curvedTrackLeftRes = minimize(errorFunction, prev, args=(obs, filteredIndices, False), method='Nelder-Mead')
        prev[3] *= -1
        curvedTrackRightRes = minimize(errorFunction, prev, args=(obs, filteredIndices, False), method='Nelder-Mead')
        curvedTrackRes = curvedTrackLeftRes
        if curvedTrackRightRes.fun < curvedTrackLeftRes.fun:
            curvedTrackRes = curvedTrackRightRes
        if curvedTrackRes.success and curvedTrackRes.fun < 0.8*straightTrackRes.fun:
        # if curvedTrackRes.success and curvedTrackRes.fun < 2:
            straight = False

    if straight:
        res = straightTrackRes
        x = straightTrackRes.x
        x = np.append(x, 0)
    else:
        res = curvedTrackRes
        x = curvedTrackRes.x

    if res.success:
        prevFailed = False
        prevRes = x
        return x, res, filteredIndices
    else:
        prevFailed = True
        warn("Minimzation failed")
        print(res)
        return x, res, filteredIndices

def minimizeEstimationErrorStraight(obs, prev=[3,1.5,0,0]):
    filteredIndices = set()
    padding = 1
    for i in range(len(obs) - 1):
        current = obs[i]
        next = obs[i + 1]
        if abs(current - next) > 2 or current > 30:
            nearestIncrement = int(np.around(i/obsIndexStep, decimals=0)*obsIndexStep)
            for i in range(-padding, padding + 1):
                filteredIndices.add(nearestIncrement + i*obsIndexStep)

    res = minimize(errorFunction, prev, args=(obs, filteredIndices, True), method='Nelder-Mead')
    if res.success:
        prevFailed = False
        prevRes = res.x
        return res.x, res, filteredIndices
    else:
        prevFailed = True
        warn("Minimzation failed")
        print(res)
        return res.x, res, filteredIndices


def getModelOutput(obs):
    model = load_model("lidar_model.keras")
    filteredObs = obs[::obsIndexStep]
    # for i in range(len(obs)):
        # obs[i] = min(obs[i], 30)

    lidarDistances = np.array(filteredObs).reshape((1, len(filteredObs)))
    # val = model.predict(lidarDistances, verbose=0)[0]
    val = model.predict(lidarDistances.reshape((1, 1080)))[0]
    print(type(val))
    return val



# preload models
multiple_models = {
    "w": list(),
    "p": list(),
    "rot": list()
}
for i in range(1, 6):
    multiple_models["w"].append(load_model(f"./models/lidar_model1_{i}.keras"))
    multiple_models["p"].append(load_model(f"./models/lidar_model2_{i}.keras"))
    multiple_models["rot"].append(load_model(f"./models/lidar_model3_{i}.keras"))

def getMultipleModelOutput(obs, a, b, c):
    model1 = multiple_models["w"][a]
    model2 = multiple_models["p"][b]
    model3 = multiple_models["rot"][c]
    filteredObs = obs[::obsIndexStep]
    lidarDistances = np.array(filteredObs).reshape((1, len(filteredObs)))
    val1 = model1.predict(lidarDistances, verbose=None)[0]
    val2 = model2.predict(lidarDistances, verbose=None)[0]
    val3 = model3.predict(lidarDistances, verbose=None)[0]
    val = np.concatenate((val1, val2, val3), axis=0)
    return val
