import os
import sys
import random 
import json
import math
import utils
import time
import config
import numpy
random.seed(73)

class Agent:
    def __init__(self, table_config) -> None:
        self.table_config = table_config
        self.prev_action = None
        self.curr_iter = 0
        self.state_dict = {}
        self.holes =[]
        self.ns = utils.NextState()


    def set_holes(self, holes_x, holes_y, radius):
        for x in holes_x:
            for y in holes_y:
                self.holes.append((x[0], y[0]))
        self.ball_radius = radius

    def calculate_distances(self, ball_pos):
        cue_ball = ball_pos['white']
        distances = {}

        for key, value in ball_pos.items():
            if (key != 'white' and key != 0) :
                distance = math.sqrt((cue_ball[0] - value[0])**2 + (cue_ball[1] - value[1])**2)
                distances[key] = distance

        # Sort the dictionary by key
        distances = dict(sorted(distances.items()))
        return distances

    def calculate_angle(self, cue_ball, ball, hole):
        # Create vectors
        vector_b_cb = (cue_ball[0] - ball[0], cue_ball[1] - ball[1])  # Vector from ball to cue_ball
        vector_b_h = (hole[0] - ball[0], hole[1] - ball[1])  # Vector from ball to hole

        # Calculate dot product
        dot_product = vector_b_cb[0]*vector_b_h[0] + vector_b_cb[1]*vector_b_h[1]

        # Calculate magnitudes
        magnitude_b_cb = math.sqrt(vector_b_cb[0]**2 + vector_b_cb[1]**2)
        magnitude_b_h = math.sqrt(vector_b_h[0]**2 + vector_b_h[1]**2)

        # Calculate angle (in radians)
        angle = math.acos(dot_product / (magnitude_b_cb * magnitude_b_h))

        # Convert to degrees
        angle = math.degrees(angle)

        return angle
    
    def angles_dict(self, ball_pos, holes):
        cue_ball = ball_pos['white']
        angles = {}

        for ball_key, ball_value in ball_pos.items():
            if ball_key != 'white' and ball_key != 0:
                ball_angles = {}
                for hole_index, hole_value in enumerate(holes):
                    angle = self.calculate_angle(cue_ball, ball_value, hole_value)
                    ball_angles[hole_index] = angle
                angles[ball_key] = ball_angles

        angles = dict(sorted(angles.items()))
        return angles
    
    def calculate_hole_distances(self, ball_pos, holes):
        hole_distances = {}
        for ball_key, ball_value in ball_pos.items():
            if ball_key != 'white' and ball_key != 0:
                ball_hole_distances = {}
                for hole_index, hole_value in enumerate(holes):
                    distance = math.sqrt((ball_value[0] - hole_value[0])**2 + (ball_value[1] - hole_value[1])**2)
                    ball_hole_distances[hole_index] = distance
                hole_distances[ball_key] = ball_hole_distances

        hole_distances = dict(sorted(hole_distances.items()))
        return hole_distances
    
    def calculate_shot_difficulty(self, cue_ball_ball_distance, ball_hole_distance, angle):
        max_distance = 1500  # replace with actual max distance
        distance_difficulty = (cue_ball_ball_distance + ball_hole_distance) / max_distance

        total_difficulty = 0
        if(angle<=90) :
            total_difficulty+= 1000
        angle_difficulty = abs(180 - angle) / 180

        total_difficulty += distance_difficulty + angle_difficulty
        return total_difficulty
    
    def difficulty_dict(self, ball_pos, holes):
        difficulties = {}
        for ball_key, ball_value in ball_pos.items():
            if ball_key != 'white' and ball_key != 0:
                ball_difficulties = {}
                for hole_index, hole_value in enumerate(holes):
                    cue_ball_ball_distance = math.sqrt((ball_value[0] - ball_pos['white'][0])**2 + (ball_value[1] - ball_pos['white'][1])**2)
                    ball_hole_distance = self.hole_distances[ball_key][hole_index]
                    angle = self.angles[ball_key][hole_index]
                    difficulty = self.calculate_shot_difficulty(cue_ball_ball_distance, ball_hole_distance, angle)
                    ball_difficulties[hole_index] = difficulty
                difficulties[ball_key] = ball_difficulties
            
        difficulties = dict(sorted(difficulties.items()))
        return difficulties
    
    def calculate_force(self, distance):
        max_distance = 500  # replace with actual max distance
        force = distance / max_distance
        return force
    
    def action(self, ball_pos=None):
        ## Code you agent here ##
        ## You can access data from config.py for geometry of the table, configuration of the levels, etc.
        ## You are NOT allowed to change the variables of config.py (we will fetch variables from a different file during evaluation)
        ## Do not use any library other than those that are already imported.
        ## Try out different ideas and have fun!

        # Calculate distances
        self.hole_distances = self.calculate_hole_distances(ball_pos, self.holes)
        # print(self.holes)
        
        # Calculate angles
        self.angles = self.angles_dict(ball_pos, self.holes)

        # Calculate difficulties
        difficulties = self.difficulty_dict(ball_pos, self.holes)

        # Print the difficulties for debugging
        # print(difficulties)

        # Find the shot with the lowest difficulty
        min_difficulty = float('inf')
        best_shot = None
        for ball_key, ball_difficulties in difficulties.items():
            for hole_index, difficulty in ball_difficulties.items():
                if difficulty < min_difficulty:
                    min_difficulty = difficulty
                    best_shot = (ball_key, hole_index)

        # print(best_shot)
        # Calculate the vector from the ball to the hole
        ball = ball_pos[best_shot[0]]
        hole = self.holes[best_shot[1]]
        vector_h_b = (ball[0] - hole[0], ball[1] - hole[1])
        mag_h_b = math.sqrt(vector_h_b[0]**2 + vector_h_b[1]**2)

        # Normalize the vector from the ball to the hole
        vector_h_b_norm = (vector_h_b[0] / mag_h_b, vector_h_b[1] / mag_h_b)

        # Scale the normalized vector by 2*radius
        scaled_vector = (vector_h_b_norm[0] * 2 * self.ball_radius, vector_h_b_norm[1] * 2 * self.ball_radius)

        # Add the scaled vector to the position of the ball
        pos_x,pos_y = (ball[0] + scaled_vector[0], ball[1] + scaled_vector[1])

        # Calculate the vector from the cue ball to the point (pos_x, pos_y)
        vector_c_p = (pos_x - ball_pos['white'][0], pos_y - ball_pos['white'][1])

        # Calculate the angle between the vector joining the cue ball and the point (pos_x, pos_y)
        angle = math.atan2(-vector_c_p[1], vector_c_p[0]) - math.pi/2

        if angle > math.pi:
            angle -= 2 * math.pi
        elif angle < -math.pi:
            angle += 2 * math.pi
        # Normalize the angle based on the given convention
        angle = angle / math.pi
        # print(angle)
        # Calculate the force for the best shot
        distance = math.sqrt(vector_c_p[0]**2 + vector_c_p[1]**2 + mag_h_b)
        force = self.calculate_force(distance)
        if(force < 0.35):
            force = 0.35
        elif(force > 1):
            force = 1
        # force = random.random()
        # print(force)
        return (angle, force)

