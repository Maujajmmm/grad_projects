import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import imageio

my_data =  np.tan((np.random.random((1000,3))-0.5)*np.pi)

lower_bound = np.abs(4*my_data[:,0]*my_data[:,2])**0.5
b_column = np.abs(my_data[:,1])+lower_bound
my_data[:,1] = b_column
# print(min(b_column**2-4*my_data[:,0]*my_data[:,2]))

labels = (my_data[:,1] - (my_data[:,1]**2-4*my_data[:,0]*my_data[:,2])**0.5)/2*my_data[:,0]

# print(labels)


weight_1 = np.random.random((200,3))
bias_1 = np.random.random((200))
weight_2 = np.random.random((200,1))
bias_2 = np.random.random((1))

def relu(array):
    return np.maximum(0,array)

def relu_prime(array):
    return array>0
# print(relu(labels))

def forward_pass(input, weight_1, weight_2, bias_1, bias_2):
    s1 = np.matmul(weight_1, input.T)
    z1 = s1 + bias_1
    a1 = relu(z1)
    s2 = np.matmul(a1.T, weight_2)
    output = s2 + bias_2
    # print(output.shape)
    return np.squeeze(output)

# print(forward_pass(my_data[0,:], weight_1, weight_2, bias_1, bias_2))

def update_parameters(input, weight_1, weight_2, bias_1, bias_2, y, alpha):

    s1 = np.matmul(weight_1, input.T)
    z1 = s1 + bias_1[:, None]
    a1 = relu(z1)
    s2 = np.matmul(a1.T, weight_2)
    output = s2 + bias_2[:, None]

    d_l2 = np.squeeze(output) - y
    # print(a1.shape)
    # print(d_l2.shape)
    dw2 = np.matmul(a1,d_l2) #a1 is a 10x1, dl_2 is a 1x1
    # print(dw2.shape)
    db2 = d_l2
    d_l1 = (weight_2 * d_l2) * relu_prime(z1) #dl_2 is a 1x1 and weight_2 is a 10x1
    # print(np.expand_dims(input, 1))
    # print(d_l1.shape)
    dw1 = np.matmul(d_l1, input) # input is a 3x1 and dl_1 is a 10x1
    db1 = d_l1

    new_weight_1 = weight_1 - alpha*dw1
    # print(new_weight_1.shape)
    # print(weight_1.shape)
    # print(dw2.shape)
    # print(weight_2.shape)
    new_weight_2 = weight_2 - alpha*dw2[:,None]
    # print(new_weight_2.shape)
    # print(new_weight_2.shape)
    new_bias_1 = bias_1 - alpha*np.sum(db1, axis = 1)
    # print(bias_1.shape)
    # print(new_bias_1.shape)
    new_bias_2 = bias_2 - alpha*np.sum(db2, axis=0)
    # print(bias_2.shape)
    # print(new_bias_2.shape)
    return new_weight_1, new_weight_2, new_bias_1, new_bias_2



# Example data
time = np.linspace(-4, 4, 200)
sample = np.array([1, 0, -4])  # [a, b, c]
label_sample = (sample[1] - (sample[1]**2 - 4*sample[0]*sample[2])**0.5) / (2*sample[0])

frames = []  # store image file paths

# loop
for i in range(10000):
    # update weights
    weight_1, weight_2, bias_1, bias_2 = update_parameters(
        my_data[i%1000],
        weight_1, weight_2,
        bias_1, bias_2,
        labels[i%1000],
        0.0000001
    )
    # print(weight_1.shape)
    # print(weight_2.shape)
    # print(bias_1.shape)
    # print(bias_2.shape)

    if i % 100 == 0:
        # Plot ground truth quadratic
        plt.figure(figsize=(6, 4))
        plt.plot(time, sample[0]*time**2 + sample[1]*time + sample[2])

        # Forward pass predictions (vectorized over time)
        preds = float(forward_pass(sample,weight_1,weight_2, bias_1, bias_2))
        print(preds)
        plt.scatter(preds, 0)
        plt.xlim(-4,4)
        plt.title(f"Training Progress (i={i})")
        # plt.legend()
        plt.grid(True)

        # Save frame
        filename = f"frame_{i}.png"
        plt.savefig(filename)
        plt.close()
        frames.append(filename)

# Build GIF
with imageio.get_writer("training.gif", mode="I", duration=0.1, loop=0) as writer:
    for f in frames:
        image = imageio.imread(f)
        writer.append_data(image)