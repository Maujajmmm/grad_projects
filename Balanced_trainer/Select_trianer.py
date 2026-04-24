import numpy as np
from scipy.optimize import lsq_linear

num_muscles = 12
# === MUSCLE DICTIONARY ===
muscle_dictionary = {
    # Shoulders
    'front_delt': np.array([1,0,0,0,0,0,0,0,0,0,0,0]),
    'side_delt': np.array([0,1,0,0,0,0,0,0,0,0,0,0]),
    'rear_delt': np.array([0,0,1,0,0,0,0,0,0,0,0,0]),

    # Arms
    'tricep': np.array([0,0,0,1,0,0,0,0,0,0,0,0]),
    'bicep': np.array([0,0,0,0,1,0,0,0,0,0,0,0]),

    # Chest
    'pec': np.array([0,0,0,0,0,1,0,0,0,0,0,0]),

    # Back
    'lat': np.array([0,0,0,0,0,0,1,0,0,0,0,0]),
    'traps': np.array([0,0,0,0,0,0,0,1,0,0,0,0]),

    # Legs
    'quads': np.array([0,0,0,0,0,0,0,0,1,0,0,0]),
    'glutes': np.array([0,0,0,0,0,0,0,0,0,1,0,0]),
    'hamstrings': np.array([0,0,0,0,0,0,0,0,0,0,1,0]),
    'calves': np.array([0,0,0,0,0,0,0,0,0,0,0,1]),
}


# === LIFT DICTIONARY ===
lift_dictionary = {
    # --- Shoulders ---
    'barbell_overhead_press': {
        'primary': ['front_delt'],
        'secondary': ['side_delt', 'tricep']
    },
    'dumbbell_overhead_press': {
        'primary': ['front_delt'],
        'secondary': ['side_delt', 'tricep']
    },
    'machine_shoulder_press': {
        'primary': ['front_delt'],
        'secondary': ['side_delt', 'tricep']
    },
    'arnold_press': {
        'primary': ['front_delt', 'side_delt'],
        'secondary': ['tricep']
    },
    'pike_push_up': {
        'primary': ['front_delt'],
        'secondary': ['side_delt', 'tricep']
    },
    'dumbbell_lateral_raise': {
        'primary': ['side_delt'],
        'secondary': []
    },
    'machine_lateral_raise': {
        'primary': ['side_delt'],
        'secondary': []
    },
    'cable_lateral_raise': {
        'primary': ['side_delt'],
        'secondary': []
    },
    'dumbbell_front_raise': {
        'primary': ['front_delt'],
        'secondary': []
    },
    'barbell_upright_row': {
        'primary': ['side_delt', 'traps'],
        'secondary': ['front_delt']
    },
    'seated_rear_delt_fly': {
        'primary': ['rear_delt'],
        'secondary': ['traps']
    },
    'machine_rear_delt_fly': {
        'primary': ['rear_delt'],
        'secondary': ['traps']
    },
    'face_pull': {
        'primary': ['rear_delt', 'traps'],
        'secondary': []
    },

    # --- Chest ---
    'barbell_bench_press': {
        'primary': ['pec'],
        'secondary': ['front_delt', 'tricep']
    },
    'dumbbell_bench_press': {
        'primary': ['pec'],
        'secondary': ['front_delt', 'tricep']
    },
    'machine_chest_press': {
        'primary': ['pec'],
        'secondary': ['front_delt', 'tricep']
    },
    'incline_barbell_bench_press': {
        'primary': ['pec', 'front_delt'],
        'secondary': ['tricep']
    },
    'incline_dumbbell_bench_press': {
        'primary': ['pec', 'front_delt'],
        'secondary': ['tricep']
    },
    'decline_barbell_bench_press': {
        'primary': ['lower_pec'],
        'secondary': ['tricep']
    },
    'chest_fly_dumbbell': {
        'primary': ['pec'],
        'secondary': ['front_delt']
    },
    'machine_chest_fly': {
        'primary': ['pec'],
        'secondary': ['front_delt']
    },
    'push_up': {
        'primary': ['pec', 'tricep'],
        'secondary': ['front_delt']
    },
    'weighted_dips': {
        'primary': ['lower_pec', 'tricep'],
        'secondary': ['front_delt']
    },

    # --- Back ---
    'pull_up': {
        'primary': ['lat'],
        'secondary': ['bicep', 'rear_delt', 'traps']
    },
    'chin_up': {
        'primary': ['bicep', 'lat'],
        'secondary': ['rear_delt']
    },
    'assisted_pull_up_machine': {
        'primary': ['lat'],
        'secondary': ['bicep']
    },
    'lat_pulldown_wide': {
        'primary': ['lat'],
        'secondary': ['bicep', 'rear_delt']
    },
    'lat_pulldown_close': {
        'primary': ['lat'],
        'secondary': ['bicep']
    },
    'barbell_bent_over_row': {
        'primary': ['lat', 'rear_delt'],
        'secondary': ['bicep', 'traps']
    },
    'dumbbell_one_arm_row': {
        'primary': ['lat'],
        'secondary': ['rear_delt', 'bicep']
    },
    't_bar_row': {
        'primary': ['lat', 'rear_delt'],
        'secondary': ['traps', 'bicep']
    },
    'seated_cable_row': {
        'primary': ['lat', 'rear_delt'],
        'secondary': ['bicep', 'traps']
    },
    'machine_row': {
        'primary': ['lat'],
        'secondary': ['rear_delt', 'bicep']
    },
    'hammer_strength_row': {
        'primary': ['lat'],
        'secondary': ['rear_delt', 'bicep']
    },
    'meadows_row': {
        'primary': ['lat'],
        'secondary': ['rear_delt', 'bicep']
    },
    'barbell_shrug': {
        'primary': ['traps'],
        'secondary': []
    },
    'dumbbell_shrug': {
        'primary': ['traps'],
        'secondary': []
    },
    'face_pull': {
        'primary': ['rear_delt', 'traps'],
        'secondary': []
    },
    'back_extension (hyperextension)': {
        'primary': ['glutes', 'hamstrings'],
        'secondary': ['erector_spinae']  # conservative: listed as secondary muscle group if you want strict set
    },

    # --- Arms (Biceps & Triceps) ---
    # Biceps
    'barbell_curl': {
        'primary': ['bicep'],
        'secondary': []
    },
    'dumbbell_curl': {
        'primary': ['bicep'],
        'secondary': []
    },
    'incline_dumbbell_curl': {
        'primary': ['bicep'],
        'secondary': []
    },
    'preacher_curl (barbell_or_machine)': {
        'primary': ['bicep'],
        'secondary': []
    },
    'concentration_curl': {
        'primary': ['bicep'],
        'secondary': []
    },
    'hammer_curl': {
        'primary': ['bicep'],    # often engages brachialis strongly; conservative: keep bicep primary
        'secondary': []
    },
    'cable_curl': {
        'primary': ['bicep'],
        'secondary': []
    },
    'ez_bar_curl': {
        'primary': ['bicep'],
        'secondary': []
    },

    # Triceps
    'tricep_pushdown': {
        'primary': ['tricep'],
        'secondary': []
    },
    'rope_tricep_pushdown': {
        'primary': ['tricep'],
        'secondary': []
    },
    'overhead_tricep_extension': {
        'primary': ['tricep'],
        'secondary': []
    },
    'skullcrusher (ez_bar_or_dumbbell)': {
        'primary': ['tricep'],
        'secondary': []
    },
    'close_grip_bench_press': {
        'primary': ['tricep'],
        'secondary': ['pec', 'front_delt']
    },
    'dips (parallel_bars)': {
        'primary': ['tricep'],
        'secondary': ['pec']  # chest contribution depends on torso angle; conservative: tricep primary
    },
    'machine_tricep_extension': {
        'primary': ['tricep'],
        'secondary': []
    },
    'tricep_kickback': {
        'primary': ['tricep'],
        'secondary': []
    },

    # Combined / Upper-arm hybrid pulls/pushes
    'pullover (dumbbell_or_machine)': {
        'primary': ['lat', 'pec'],   # pullover EMG shows mixed activation; conservative classification
        'secondary': []
    },

    # --- Legs / Lower-Body ---
    # Squat family
    'back_squat': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
    'front_squat': {
        'primary': ['quads'],
        'secondary': ['glutes' ]
    },
    'goblet_squat': {
        'primary': ['quads'],
        'secondary': ['glutes']
    },
    'hack_squat': {
        'primary': ['quads'],
        'secondary': ['glutes']
    },
    'hack_squat_machine': {
        'primary': ['quads'],
        'secondary': ['glutes']
    },
    'smith_machine_squat': {
        'primary': ['quads', 'glutes'],
        'secondary': []
    },

    # Hip hinge family
    'romanian_deadlift': {
        'primary': ['hamstrings', 'glutes'],
        'secondary': []
    },
    'stiff_leg_deadlift': {
        'primary': ['hamstrings'],
        'secondary': ['glutes']
    },
    'good_morning': {
        'primary': ['hamstrings', 'glutes'],
        'secondary': ['erector_spinae']
    },
    'kettlebell_swing': {
        'primary': ['glutes', 'hamstrings'],
        'secondary': []
    },

    # Deadlift variants (conservative classification: hips/glutes/hamstrings primary)
    'conventional_deadlift': {
        'primary': ['glutes', 'hamstrings'],
        'secondary': ['quads', 'traps']
    },
    'sumo_deadlift': {
        'primary': ['glutes', 'quads'],
        'secondary': ['hamstrings']
    },
    'trap_bar_deadlift': {
        'primary': ['glutes', 'quads'],
        'secondary': ['hamstrings']
    },

    # Unilateral & stepping
    'walking_lunge': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
    'reverse_lunge': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
    'bulgarian_split_squat': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
    'step_up': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },

    # Machine / isolation leg work
    'leg_press': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
    'leg_extension': {
        'primary': ['quads'],
        'secondary': []
    },
    'seated_leg_curl': {
        'primary': ['hamstrings'],
        'secondary': []
    },
    'lying_leg_curl': {
        'primary': ['hamstrings'],
        'secondary': []
    },
    'hip_thrust': {
        'primary': ['glutes'],
        'secondary': ['hamstrings']
    },
    'glute_bridge': {
        'primary': ['glutes'],
        'secondary': ['hamstrings']
    },
    'abductor_machine': {
        'primary': ['glutes'],
        'secondary': []
    },
    'adductor_machine': {
        'primary': [],
        'secondary': []  # adductors not enumerated in your muscle list; left blank conservatively
    },

    # Calves
    'standing_calf_raise': {
        'primary': ['calves'],
        'secondary': []
    },
    'seated_calf_raise': {
        'primary': ['calves'],
        'secondary': []
    },

    # Core-associated leg moves (listed conservatively)
    'box_jump': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings', ]
    },

    # --- Olympic / Power (explosive & competition lifts) ---
    'power_clean': {
        'primary': ['quads', 'glutes'],
        'secondary': ['traps', 'rear_delt']
    },
    'clean_and_jerk': {
        'primary': ['quads', 'glutes', 'shoulder_complex'],  # "shoulder_complex" can be front_delt + traps during jerk
        'secondary': ['traps', 'tricep']
    },
    'snatch': {
        'primary': ['glutes', 'hamstrings'],
        'secondary': ['traps', 'rear_delt']
    },
    'hang_clean': {
        'primary': ['quads', 'glutes'],
        'secondary': ['traps']
    },
    'clean_pull': {
        'primary': ['quads', 'glutes', 'traps'],
        'secondary': []
    },
    'power_snatch': {
        'primary': ['glutes', 'hamstrings'],
        'secondary': ['traps']
    },
    'push_press': {
        'primary': ['quads', 'front_delt'],
        'secondary': ['tricep', 'glutes']
    },
    'push_jerk': {
        'primary': ['quads', 'front_delt'],
        'secondary': ['tricep']
    },
    'jerk (split_or_power)': {
        'primary': ['front_delt', 'quads'],
        'secondary': ['tricep', 'glutes']
    },

    # Explosive lower-body power & assistance
    'power_clean_from_hang': {
        'primary': ['quads', 'glutes'],
        'secondary': ['traps']
    },
    'hang_snatch': {
        'primary': ['glutes', 'hamstrings'],
        'secondary': ['traps']
    },
    'box_jump (plyo)': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },

    # Assistance & machine power variants
    'sled_push': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
    'sled_sprint (weighted)': {
        'primary': ['quads', 'glutes'],
        'secondary': []
    },

    # Hammer Strength / Machine versions (conservative mapping)
    'hammer_strength_bench_press': {
        'primary': ['pec'],
        'secondary': ['front_delt', 'tricep']
    },
    'hammer_strength_overhead_press': {
        'primary': ['front_delt'],
        'secondary': ['side_delt', 'tricep']
    },
    'hammer_strength_row': {
        'primary': ['lat'],
        'secondary': ['rear_delt', 'bicep']
    },
    'hammer_strength_leg_press': {
        'primary': ['quads', 'glutes'],
        'secondary': ['hamstrings']
    },
}

lift_list = ['dumbbell_overhead_press', 'overhead_tricep_extension', 'sumo_deadlift', 'barbell_bench_press', 'incline_barbell_bench_press', 'pull_up','barbell_curl',
             'hip_thrust', 'cable_lateral_raise', 'machine_rear_delt_fly',  'seated_cable_row', 'push_up']

muscle_desired = np.array([15, 20, 15, 15, 15, 15, 15, 15, 6, 6, 5, 0])

def construct_matrix(list_of_excersices):
    muscle_list = []
    for lift in list_of_excersices:
        muscle_array = np.zeros(num_muscles)
        for plift in lift_dictionary[lift]['primary']:
            muscle_array += muscle_dictionary[plift]
        for slift in lift_dictionary[lift]['secondary']:
            muscle_array += 0.5*muscle_dictionary[slift]
        muscle_list.append(muscle_array)
    return np.array(muscle_list)

# Ax=b, AtAx=Atb, (AtA)-1AtAx = (AtA)-1Atb
print(construct_matrix(lift_list))
A = construct_matrix(lift_list).T
AT = A.T
b = muscle_desired
ATA = AT@A
# ATAinverse = np.linalg.inv(ATA)
# solution = ATAinverse@AT@b
#
# print(solution)
epsilon = 1e-9
res = lsq_linear(A, b, bounds=(epsilon, np.inf), lsmr_tol='auto', verbose=1)
x_pos = res.x
print("status:", res.status, "cost:", res.cost)
print("x (strictly >= epsilon):", x_pos)
print(A@(x_pos/4).round()*4)
print(sum(x_pos))
empt_dic= {}
for item1, item2 in zip(lift_list, x_pos):
    empt_dic[item1] = round(item2/4)
print(empt_dic)
print(sum(empt_dic.values()))