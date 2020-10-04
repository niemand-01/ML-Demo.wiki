# 目标 

这里是pytorch 一般写在train()函数里面的基本框架。和Keras简单的model.compile()不同，pytorch很多情况下要自己写循环，自己定义一些东西。
这样虽然简洁度不高，但是自由度可以发挥很多。

# 正文

## model
继承nn.Module
```
class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()
        # 1 input image channel, 6 output channels, 3x3 square convolution
        # kernel
        self.conv1 = nn.Conv2d(1, 6, 3)
        self.conv2 = nn.Conv2d(6, 16, 3)
        # an affine operation: y = Wx + b
        self.fc1 = nn.Linear(16 * 6 * 6, 120)  # 6*6 from image dimension
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        # Max pooling over a (2, 2) window
        x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))
        # If the size is a square you can only specify a single number
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, self.num_flat_features(x))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def num_flat_features(self, x):
        size = x.size()[1:]  # all dimensions except the batch dimension
        num_features = 1
        for s in size:
            num_features *= s
        return num_features
```
## loss,Optimizer
常见的loss有
```
criterion = 
nn.L1loss
nn.MSELoss
nn.CrossentropyLoss
nn.KLDivLoss
```
常见的Optimizer有：
```
Import torch.optim as optim
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = optim.Adam([var1, var2], lr=0.0001)
```
loss看:[这里](https://pytorch.org/docs/stable/nn.html#loss-functions)

optimizer看:[这里](https://pytorch.org/docs/stable/optim.html#)
## train
```
EPOCHS =2
running_loss = 0.0
for epoch in range(EPOCHS):
  for i, (inputs,labels) in enumerate(trainloader,0):
    # assign variables to device
    inputs = inputs.to(device)
    labels = labels.to(device)
    

    # zero the paramter gradients 清零
    optimizer.zero_grad()

    # forward
    outputs = net(inputs)
    loss = criterion(outputs,labels)

    # backward,optimize
    loss.backward()
    optimizer.step()

    # print statistics(metrics)
    running_loss += loss.item()
    if i % 2000 == 1999:
      print('[%d, %5d] loss: %.3f'%(epoch + 1, i + 1, running_loss / 2000))
      running_loss = 0.0
```
