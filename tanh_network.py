import numpy as np

# دالة التفعيل tanh
def tanh(x):
    return np.tanh(x)

# مثال لقيم input
x = np.array([[0.6],
              [0.1]])

# أوزان عشوائية من -0.5 لـ 0.5
W1 = np.random.uniform(-0.5, 0.5, (2, 2))
W2 = np.random.uniform(-0.5, 0.5, (1, 2))

# الـ bias
b1 = 0.5
b2 = 0.7

b1 = np.full((2,1), b1)
b2 = np.full((1,1), b2)

# forward pass
z1 = np.dot(W1, x) + b1
a1 = tanh(z1)

z2 = np.dot(W2, a1) + b2
output = tanh(z2)

print("Output of the network:")
print(output)