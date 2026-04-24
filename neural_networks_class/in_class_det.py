import numpy as np
# import torch

# A = np.array([[0,1,0,3],[0,0,1,4],[1,3,0,0],[0,1,0,3]])
#
#
# B = torch.ones((3,4,5))
# C = torch.ones((5,7))
# print(B)
# print(C)
# D = torch.matmul(B,C)
# print(D)


X = np.array([[1.2,0.6,1],[2.2,0.6,1],[-2.8,-0.4,0],[-1.8,-2.4,-3],[2.2,1.6,1]])
# print(X)

C = 1/4*np.matmul(np.transpose(X),X)

eig_values, eig_vectors = np.linalg.eig(C)
print(eig_values)
print(eig_vectors)
# print(eig_vectors[:,0:2])
A = eig_vectors[:,0:2]
AT = np.transpose(A)
projection_matrix = np.matmul(np.linalg.inv(np.matmul(AT,A)),AT)
print(projection_matrix)
data_1 = np.array([9,8,8])
print(np.matmul(projection_matrix,data_1))

prjected_data = np.matmul(projection_matrix,data_1)

recreated_data = np.matmul(A,prjected_data)
print(recreated_data)