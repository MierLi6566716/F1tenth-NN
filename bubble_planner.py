import math
import numpy as np

class Bubble:
    steering_command = 0
    speed_command = 0
    # Define the safety radius and avoidance speed
    safety_radius = 1.3
    avoidance_speed = 0.5  # m/s

    # Function to detect obstacles within the safety radius
    def detect_obstacles(radius, obs):

        lidar_data = obs
        obstacles = []
        for i, distance in enumerate(lidar_data):
            angle = math.radians(i / 4)  # convert LIDAR angle to radians
            if distance <= radius:
                print("Obstacle at: " + str(angle*180/math.pi))
                obstacles.append((angle, distance))  # add obstacle location and distance to list
        return obstacles

    # Function to find the closest obstacle from a list of obstacles
    def find_closest_obstacle(obstacles):

        closest_obstacle = None
        for obstacle in obstacles:
            if closest_obstacle is None or obstacle[1] < closest_obstacle[1]:
                closest_obstacle = obstacle
        return closest_obstacle

    # Function to calculate the direction of an obstacle relative to the car
    def calculate_obstacle_direction(obstacle_location):

        obstacle_angle = obstacle_location[0]
        obstacle_distance = obstacle_location[1]
        if obstacle_angle > math.pi:
            obstacle_angle -= 2 * math.pi  # convert angle to range [-pi, pi]
        obstacle_direction = -obstacle_angle  # calculate opposite direction
        return obstacle_direction

    # Function to calculate the avoidance direction based on the obstacle direction
    def calculate_avoidance_direction(obstacle_direction):
 
        avoidance_direction = obstacle_direction + math.pi  # add pi radians (180 degrees)
        if avoidance_direction > math.pi:
            avoidance_direction -= 2 * math.pi  # convert direction to range [-pi, pi]
        return avoidance_direction

    # Function to set the steering command
    def set_steering_command(direction):
        global steering_command

        steering_gain = 1.0  # proportional gain for steering control
        steering_command = steering_gain * direction
        # Set the steering command to the car's steering system (e.g., PWM or ROS topic)

    # Function to set the speed command
    def set_speed_command(speed):
        global speed_command

        speed_gain = 1.2  # proportional gain for speed control
        speed_command = speed_gain * speed
        # Set the speed command to the car's motor system (e.g., PWM or ROS topic)

    def plan(self, obs):
        # Main loop for obstacle avoidance
        
        # Check for obstacles within safety radius
        obstacles = Bubble.detect_obstacles(Bubble.safety_radius, obs)
        
        # If no obstacles, keep moving forward
        if not obstacles:
            Bubble.set_steering_command(0.0)  # go straight
            Bubble.set_speed_command(1.0)  # full speed
        else:
            # Find the closest obstacle and its location relative to the car
            closest_obstacle = Bubble.find_closest_obstacle(obstacles)
            obstacle_direction = Bubble.calculate_obstacle_direction(closest_obstacle)
            
            # Calculate the avoidance direction and set steering command
            avoidance_direction = Bubble.calculate_avoidance_direction(obstacle_direction)
            Bubble.set_steering_command(avoidance_direction)
            
            # Set the speed command for avoidance
            Bubble.set_speed_command(Bubble.avoidance_speed)     
        return steering_command, speed_command