import numpy as np

def fit_log_function(input1, input2):
    # Solve for a
    a = input1
    # Solve for b
    b = (input2 / input1) ** (1 / 10)

    return a, round(b, 6)  # Round b for better readability


friend_a, friend_b = fit_log_function(1, 4)


def relationship_score(number_of_close_friends):
    return np.log((number_of_close_friends+0.5)/friend_a)/np.log(friend_b)