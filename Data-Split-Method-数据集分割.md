# 前言

常见的分割train-test-validation的比例是：6：2：2。

其中train是用来训练Model的

test是用来测试model的generalization的，

validation是用来给Model hyperparamter tuning的。

# 常见方法：
## sklearn
```
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test 
    = train_test_split(X, y, test_size=0.2, random_state=1)

 X_train, X_val, y_train, y_val 
    = train_test_split(X_train, y_train, test_size=0.25, random_state=1) # 0.25 x 0.8 = 0.2
```

## keras 
不在fit里面给定validation_data而是直接从traindata里面分割0.2出来
```
history=model.fit(X, encoded_Y, batch_size=50, nb_epoch=500, validation_split = 0.2, verbose=1)
```

## pytorch
```
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
```