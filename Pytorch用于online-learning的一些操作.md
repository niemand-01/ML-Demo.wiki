# 基本架构
```
class ODL(nn.Module):
  def __init__(self,):
  def update_weights():
  def zero_grads():
  def forward():
  def validate_input_x():
  def validate_input_y():
  def _partial_fit(): # partial_fit的实现
  def partial_fit(): # 先validate data再调用实现
  def _predict(): #predict的实现
  def predict(): # 先validate data再调用实现
  def save_to_json():
  def load_from_json():
```
# 导入的包
```
#python原生
import collections
import json
import random

#pytorch包
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
```
# 基本细节
## 生成全局公用的device
```
self.device = torch.device("cuda:0" if torch.cuda.is_available() and use_cuda else "cpu"))
```
## 单个进入graph计算的参数
- 使用Parameter(对比tf.placeholder)
- 不计算gradient:requires_grad=False
- 使用device:to(self.device)
```
# Parameter(Tensor).to(device)
self.b = Parameter(torch.Tensor(b),requires_grad=False).to(self.device)
```

## 利用nn.ModuleList来管理我们定义的layer
- 我们可以用普通array index的方式index我们的layer (好像不这样也可以index?)
```
self.hidden_layers = []
for i in range(max_num):
  self.hidden_layers.append(nn.Linear(out_dim,n_classes))
self.hidden_layers = nn.ModuleList(self.hidden_layers).to(self.device)
```

## 获取layer中的weight和bias,以及他们的grad
- .data输出的是torch.Tensor，因为没有.data的格式是Parameter
- 输出的时候要加.cpu().numpy()
- 获取gradient就加.grad
```
# weight gradient
self.output_layer[1].weight.grad.data
# 输出的时候要加上
self.output_layer[1].weight.grad.data.cpu().numpy()

# bias gradient
self.output_layer[1].bias.grad.data

# weight 
self.output_layer[1].weight.data

# bias 
self.output_layer[1].bias.data
```
- 一般torch.Tensor操作都是矩阵操作
```
example = self.output_layer[1].weight.data * self.output_layer[1].bias.data
```

## numpy转换Tensor
- 所有参入backpropagation的参数都要to device!!
```
torch.from_numpy(Y).to(self.device)
```

## F中的激活函数(在forward中被定义)
```
F.relu(layer(X))
```

## nn中的loss
- loss也要to device!!
```
nn.CrossEntropy().to(self.device)
```

## torch.no_grad()
- 一般用在evaluation的过程中，不update gradient
- 一般不在里面加上backward()，因为不会计算gradient，但如果Tensor在scope外面被定义而且requires_grad=True，那么这个Tensor就可以被update
- with expression: 这个expression一定是个有__enter__和__Exit__函数的类
```
a = torch.tensor(1,requires_grad=True)
with torch.no_grad():
  a.backward() #可以计算  
```


# 更多的Tensor操作
## 新建tensor
```
# 最推荐用的
tensor.tensor(a)
# 其中可以直接用数组
tensor.tensor([1,2,3])
# 也可以用size
tensor.tensor((2,3)).zero_()


tensor.as_tensor(a)

# == tensor.FloatTensor
tensor.Tensor(a)

tensor.new_tensor(a)
```
## 初始化我们的tensor
- 填充所有值为1
```
torch.Tensor(a).fill_(1)
```
## Tensor.view()
- 共享同一内存：快速reshape不用copy
```
out.view(1,10)
```

## Tensor.long()
- 快速变long型
- 推广：各种类型变换都有实现
```
out.long()
```

## Tensor的数值计算
- 基本Numpy的所有操作都有对应Tensor实现
- Tensor.mean()
- torch.sum(a)
- torch.pow(a,b)
- torch.max(a,b)


## Tensor.cpu().numpy()
- 输出的时候获取确定值

## Tensor.backward()
- [官网API](https://pytorch.org/docs/stable/autograd.html#torch.Tensor.backward)
- 从该Tensor开始计算backward

## torch.stack()
```
output = []
torch.stack(output)
```

# 模型参数IO
## save_to_json
```  
def export_params_to_json(self):
    state_dict = self.state_dict() #nn.Module自带获取参数方法
    params_gp = {}
    for key, tensor in state_dict.items():
      params_gp[key] = tensor.cpu().numpy().tolist()

    return json.dumps(params_gp)
```

## load_from_json
```
 def load_params_from_json(self, json_data):
    params = json.loads(json_data)
    o_dict = collections.OrderedDict() #记住写入顺序的Dict
    for key, tensor in params.items():
      o_dict[key] = torch.tensor(tensor).to(self.device)
    self.load_state_dict(o_dict) #nn.Module里面load的方法
```