import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import imageio
import os
file_name = []
file_name1 = []
file_name2 = []
T = 10
E = 1.4
#V(142.91, 0) = 5.55
current_price = 1.4291
r = 0.036
sigma = 0.3219
N = 100
t_min = 0
t_max = 10/252
t_space = np.linspace(t_min, t_max, N)
t_space10 = t_space*252
t_list = t_space.tolist()
h = (t_max-t_min)/N

M = 100
S_min = 0
S_max = current_price*3
S_space = np.linspace(S_min, S_max, M)
S_space100 = 100*S_space
S_list = S_space.tolist()
k = (S_max-S_min)/M

class Net(torch.nn.Module):  # Initiate the network
    def __init__(self):
        super(Net, self).__init__()
        self.linear1 = nn.Linear(2, 128)
        # self.linear25 = nn.Linear(16,16)
        # self.linear35 = nn.Linear(16,16)
        self.linear2 = nn.Linear(128, 1)

    def forward(self, x):
        h_relu = F.sigmoid(self.linear1(x))
        # middle2 = F.sigmoid(self.linear25(middle))
        # middle3 = F.sigmoid(self.linear35(middle2))
        y_pred = self.linear2(h_relu)
        return y_pred
        #return torch.tensor([(x[0][0]*y_pred[0][0]*y_pred[0][0] + x[0][1]*y_pred[0][0] + x[0][2]) , (x[0][0]*y_pred[0][1]*y_pred[0][1] + x[0][1]*y_pred[0][1] + x[0][2])], requires_grad=True)


def plot_final_time(network,epoch):
    Call_price_list = []
    for S in S_list:
        Call_price_list.append(float(network(torch.tensor([S,0])).detach().numpy())*100)
    plt.plot(S_space100,np.asarray((Call_price_list)))
    plt.scatter([142.91], [5.55])
    plt.plot([142.91], [float(network(torch.tensor([1.4291,0])).detach().numpy())*100])
    plt.ylim([0,300])
    filename = f'{epoch}.png'
    plt.savefig(filename)
    file_name.append(filename)
    plt.close()

def plot_tfinal(network,epoch):
    Call_price_list = []
    for S in S_list:
        Call_price_list.append(float(network(torch.tensor([S,10/252])).detach().numpy())*100)
    plt.plot(S_space100,np.asarray((Call_price_list)))
    plt.ylim([0,300])
    filename = f'{epoch}.png'
    plt.savefig(filename)
    file_name1.append(filename)
    plt.close()

def plot_upper_lower(network, epoch):
    Call_price_list = []
    Call_price_list2 = []
    for t in t_list:
        Call_price_list.append(float(network(torch.tensor([0,t])).detach().numpy())*100)
        Call_price_list2.append(float(network(torch.tensor([S_max, t])).detach().numpy()) * 100)
    plt.plot(t_space10,np.asarray((Call_price_list)))
    plt.plot(t_space10, np.asarray((Call_price_list2)))
    plt.ylim([-10,300])
    filename = f'{epoch}.png'
    plt.savefig(filename)
    file_name2.append(filename)
    plt.close()
network = Net()
network.train()
optimizer = optim.Adam(network.parameters(), lr=.0075)
max_epoch = 150
test_point = torch.tensor([1.4291,0.])
boundary1 = torch.tensor([0.,0.])
boundary2 = torch.tensor([S_max,0.])
boundary3 = torch.tensor([S_max,10/252])
boundary4 = torch.tensor([0.,10/252])

# rands = torch.tensor([100,5/252])
for epoch in range(max_epoch):
    for t in t_list:
        for S in S_list:
            S_t = torch.tensor([S, t], requires_grad= True)
            S_t_plus1 = torch.tensor([S, t+h], requires_grad=True)
            S_t_minus1 = torch.tensor([S, t-h], requires_grad= True)
            S_plus1_t = torch.tensor([S+k, t], requires_grad=True)
            S_minus1_t = torch.tensor([S-k, t], requires_grad=True)
            rand = np.random.rand()
            optimizer.zero_grad()
            if t == t_max:
                loss = (network(S_t)-torch.tensor([max(S-E,0)]))**2
                loss.backward()
                optimizer.step()
            elif S == 0:
                loss = 100*(network(S_t)) ** 2
                loss.backward()
                optimizer.step()
            elif S == S_max:
                loss = (network(S_t)-torch.tensor([S_max-E]))**2
                loss.backward()
                optimizer.step()
            else:
                if rand > 0.9:
                    loss = ((network(S_t_plus1)-network(S_t_minus1))/(2*h) + 0.5*sigma**2*S**2*(network(S_plus1_t)-2*network(S_t)+network(S_minus1_t))/k**2
                            -r*(network(S_t)-S*(network(S_plus1_t)-network(S_minus1_t))/(2*k)))**2
                    loss.backward()
                    optimizer.step()
    plot_final_time(network, epoch)
    #plot_tfinal(network, epoch+1000)
    #plot_upper_lower(network, epoch+500)

with imageio.get_writer('My_gif_high_learning_rate.gif', mode ='I') as writer:
    for filename in file_name:
        image = imageio.imread(filename)
        writer.append_data(image)
for filename in set(file_name):
    os.remove(filename)
with imageio.get_writer('mygif2.gif', mode ='I') as writer:
    for filename in file_name1:
        image = imageio.imread(filename)
        writer.append_data(image)
# for filename in set(file_name1):
#     os.remove(filename)
# with imageio.get_writer('mygif3.gif', mode = 'I') as writer:
#     for filename in file_name2:
#         image = imageio.imread(filename)
#         writer.append_data(image)
# for filename in set(file_name2):
#     os.remove(filename)
# for i in range(90001):
#     a = 1
#     c = 10*random.random()-5
#     if a*c < 0:
#         b = 10*random.random()-5
#     elif random.random()>0.5:
#         b = (1+random.random())*4*((a*c)**2)**0.25
#     else:
#         b = -(1 + random.random()) * 4 * ((a * c) ** 2) ** 0.25
#
#     Yt_train = torch.tensor([a,b,c], requires_grad=True)
#     root_1 = (-b-(b**2-4*a*c)**0.5)/(2*a)
#     root_2 = (-b+(b**2-4*a*c)**0.5)/(2*a)
#     target = torch.tensor([root_1, root_2], requires_grad=True)
#     optimizer.zero_grad()  # zero the gradient buffers
#     y_pred = network(Yt_train)
#     loss = criterion(y_pred, target)
#     if i%200 == 0:
#         y_pred1 = network(testpoint1)
#         y_pred2 = network(testpoint2)
#         make_plot(y_pred1, y_pred2, i)
#
#     loss.backward()
#     optimizer.step()  # Does the update

# with imageio.get_writer('mygif2.gif', mode = 'I') as writer:
#     for filename in file_name:
#         image = imageio.imread(filename)
#         writer.append_data(image)
#
# for filename in set(file_name):
#     os.remove(filename)
