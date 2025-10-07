# %% [markdown]
# # Basic CNN for traffic sign recognition
# ## Christian Igel, 2022
# 
# This notebook provides a template for a small CNN for the German Traffic Sign Recognition Benchmark. The data is described in:
# 
# Johannes Stallkamp, Marc Schlipsing, Jan Salmen, and Christian Igel. Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition. *Neural Networks* **32**, pp. 323-332, 2012
# 
# This notebook is a template, without modification the model does not even come close to the state-of-the-art. 
# 
# Please [contact me](mailto:igel@diku.dk) if you have suggestions for improving the notebook.

# %% [markdown]
# Do the imports first:

# %%
import os
import matplotlib.pyplot as plt
import numpy as np

import torch 
import torch.optim as optim

import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms
from torch.utils.data.dataset import Dataset
from torchvision.datasets.utils import download_url, extract_archive

# %% [markdown]
# Check if a GPU is available:

# %%
gpu = torch.cuda.is_available()
device = torch.device("cuda:0" if gpu else "cpu")
print("device:", device)

# %% [markdown]
# The GTSRB data wrapped in a `Dataset`. This is implemented in the file `GTSRBTrafficSigns.py`. Let's import the class:

# %%
from GTSRBTrafficSigns import GTSRBTrafficSigns

# %%
dataset_train = GTSRBTrafficSigns()

# %% [markdown]
# Define the data loader for training:

# %%
batch_size = 128
generator_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=4)

# %%
print("Number of training patterns:", dataset_train.__len__())

# %% [markdown]
# Let's visualize some input images. This visualization is very important, among others to verify that the data augmentation works as expected.

# %%
# functions to show an image
def imshow(img):
    img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


# get some random training images
dataiter = iter(generator_train)
images, labels = next(dataiter)

# show images
imshow(torchvision.utils.make_grid(images))

# %% [markdown]
# Let's look at each image in the batch with its label:

# %%
for i in range(batch_size):
  imshow(images[i])
  print(labels[i].item(), "\n\n")


# %% [markdown]
# Define the neural network:

# %%
class Net(nn.Module):
    def __init__(self, img_size=28):
        super(Net, self).__init__()
        
        W = 5
        MAPS = 64
        POOL_SIZE = 2
        
        self.conv1 = nn.Conv2d(3, MAPS, W, bias=False)
        self.pool1 = nn.MaxPool2d(POOL_SIZE)
        self.conv2 = nn.Conv2d(64, MAPS, W, bias=False)
        self.pool2 = nn.MaxPool2d(POOL_SIZE)
        self.fc2   = nn.Linear(1024, 43) 

    def forward(self, x):
        elu1 = nn.ELU()
        elu2 = nn.ELU()
        flat = nn.Flatten()
        
        x = elu1(self.conv1(x))
        x = self.pool1(x)
        x = elu2(self.conv2(x))
        x = self.pool2(x)
        x = flat(x)
        x = self.fc2(x)
        return x



# %% [markdown]
# Instantiate the neural network and potentially move it to GPU:

# %%
net = Net()
if(gpu):
  net.to(device)
print(net)

# %% [markdown]
# Define loss and optimization algorithm:

# %%
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001, eps=0.1)

# %% [markdown]
# These lines can be used to continue training:

# %%
cont = False
if cont:
  net.load_state_dict(torch.load('traffic_simple'))

# %% [markdown]
# Do the training:

# %%
no_epochs = 200
for epoch in range(no_epochs):  # Loop over the dataset multiple times
    running_loss = 0.0
    for i, data in enumerate(generator_train, 0):
        # Get the inputs; data is a list of [inputs, labels]
        if (gpu):
          inputs, labels = data[0].to(device), data[1].to(device)
        else:
          inputs, labels = data
        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward + backward + optimize
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Print statistics
        reporting_interval = 100
        running_loss += loss.item()
        if i % reporting_interval == reporting_interval-1:  # Print every reporting_interval mini-batches
            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, i + 1, running_loss / reporting_interval))
            running_loss = 0.0
        print(f"{i} - ", end="")

print('\nFinished Training')

# %% [markdown]
# Evaluate on test set:

# %%
dataset_test = GTSRBTrafficSigns(train=False)
generator_test = torch.utils.data.DataLoader(dataset_test, batch_size=batch_size, shuffle=False, num_workers=4)
print("Number of test patterns:", dataset_test.__len__())

# %%
correct = 0
total = 0
with torch.no_grad():
    for data in generator_test:
        if (gpu):
          images, labels = data[0].to(device), data[1].to(device)
        else:
          images, labels = data
        outputs = net(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print('Accuracy of the network on test images: %.2f %%' % (100 * correct / total))

# %% [markdown]
# Save network:

# %%
torch.save(net.state_dict(), 'traffic_simple')


