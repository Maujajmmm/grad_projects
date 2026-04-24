import numpy as np


def fit_log_function(input1, input2):
    # Solve for a
    a = input1
    # Solve for b
    b = (input2 / input1) ** (1 / 10)

    return a, round(b, 6)  # Round b for better readability




push_ups_a, push_ups_b = fit_log_function(10, 18)

pull_ups_a,  pull_ups_b = fit_log_function(1, 15)


squats_a, squats_b = fit_log_function(10, 40)

speed_a, speed_b = fit_log_function(1/10, 1/6)

bmi_a, bmi_b = fit_log_function(70, 75)


def push_up_score(num_push_ups):
    return np.log((num_push_ups+0.5)/push_ups_a)/np.log(push_ups_b)  #add 0.5 so we don't get log of 0. Plus it just gives people the benifit of the doubt


def pull_up_score(num_pull_ups):
    return np.log((num_pull_ups+0.5)/pull_ups_a)/np.log(pull_ups_b)

def squat_score(num_squats):
    return np.log((num_squats+0.5)/squats_a)/np.log(squats_b)

def mile_run_score(mile_time):
    speed = 1/mile_time
    return np.log(speed/speed_a)/np.log(speed_b)

def calculate_bmi(weight_lbs, height_feet, height_inches):
    # Convert height to inches
    total_height_inches = (height_feet * 12) + height_inches
    # Convert height to meters
    height_meters = total_height_inches * 0.0254
    # Convert weight to kilograms
    weight_kg = weight_lbs * 0.453592
    # Calculate BMI
    bmi = weight_kg / (height_meters ** 2)
    return round(bmi, 2)


def bmi_score(bmi):
    return np.log((100-bmi)/bmi_a)/np.log(bmi_b)

def calculate_fitness_score(num_push_ups, num_pull_ups, num_squats, mile_time, weight_lbs, height_feet, height_inches):
    push_up_happy = push_up_score(num_push_ups)
    pull_up_happy = pull_up_score(num_pull_ups)
    squat_happy = squat_score(num_squats)
    speed_happy = mile_run_score(mile_time)
    bmi_happy = bmi_score(calculate_bmi(weight_lbs, height_feet, height_inches))


    total_happy = push_up_happy + pull_up_happy + squat_happy + speed_happy + bmi_happy

    return total_happy, push_up_happy, pull_up_happy, squat_happy, speed_happy, bmi_happy
