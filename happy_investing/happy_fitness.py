import numpy as np

def fit_log_function(input1, input2):
    # Solve for a
    a = input1
    # Solve for b
    b = (input2 / input1) ** (1 / 10)
    return a, round(b, 6)  # Round b for better readability


# Male Parameters
male_push_ups_a, male_push_ups_b = fit_log_function(5, 18)
male_pull_ups_a, male_pull_ups_b = fit_log_function(1, 15)
male_squats_a, male_squats_b = fit_log_function(10, 40)
male_speed_a, male_speed_b = fit_log_function(1/10, 1/6)
male_bmi_a, male_bmi_b = fit_log_function(70, 75)

# Female Parameters
female_push_ups_a, female_push_ups_b = fit_log_function(1, 10)
female_dead_hang_a, female_dead_hang_b = fit_log_function(10, 30)
female_squats_a, female_squats_b = fit_log_function(1, 15)
female_speed_a, female_speed_b = fit_log_function(1/12, 1/7)
female_bmi_a, female_bmi_b = fit_log_function(68, 74)

# Scoring Functions
def push_up_score(num_push_ups, a, b):
    return np.log((num_push_ups + 0.5) / a) / np.log(b)

def pull_up_score(num_pull_ups, a, b):
    return np.log((num_pull_ups + 0.5) / a) / np.log(b)

def squat_score(num_squats, a, b):
    return np.log((num_squats + 0.5) / a) / np.log(b)

def mile_run_score(mile_time, speed_a, speed_b):
    speed = 1 / mile_time
    return np.log(speed / speed_a) / np.log(speed_b)

def dead_hang_score(dead_hang_time, a, b):
    return np.log(dead_hang_time / a) / np.log(b)

def calculate_bmi(weight_lbs, height_feet, height_inches):
    total_height_inches = (height_feet * 12) + height_inches
    height_meters = total_height_inches * 0.0254
    weight_kg = weight_lbs * 0.453592
    bmi = weight_kg / (height_meters ** 2)
    return round(bmi, 2)

def bmi_score(bmi, a, b):
    return np.log((100 - bmi) / a) / np.log(b)

# Function that Selects Parameters Based on Gender
def calculate_fitness_score(gender, num_push_ups, upper_body_metric, num_squats, mile_time, weight_lbs, height_feet, height_inches):
    if gender.lower() == "male":
        push_up_happy = push_up_score(num_push_ups, male_push_ups_a, male_push_ups_b)
        upper_body_happy = pull_up_score(upper_body_metric, male_pull_ups_a, male_pull_ups_b)
        squat_happy = squat_score(num_squats, male_squats_a, male_squats_b)
        speed_happy = mile_run_score(mile_time, male_speed_a, male_speed_b)
        bmi_happy = bmi_score(calculate_bmi(weight_lbs, height_feet, height_inches), male_bmi_a, male_bmi_b)
    elif gender.lower() == "female":
        push_up_happy = push_up_score(num_push_ups, female_push_ups_a, female_push_ups_b)
        upper_body_happy = dead_hang_score(upper_body_metric, female_dead_hang_a, female_dead_hang_b)
        squat_happy = squat_score(num_squats, female_squats_a, female_squats_b)
        speed_happy = mile_run_score(mile_time, female_speed_a, female_speed_b)
        bmi_happy = bmi_score(calculate_bmi(weight_lbs, height_feet, height_inches), female_bmi_a, female_bmi_b)
    else:
        raise ValueError("Invalid gender input. Please enter 'male' or 'female'.")

    total_happy = push_up_happy + upper_body_happy + squat_happy + speed_happy + bmi_happy

    return total_happy, push_up_happy, upper_body_happy, squat_happy, speed_happy, bmi_happy


print(calculate_fitness_score('male', 30, 15, 40, 8, 190, 6, 1))