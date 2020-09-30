# 建立model的基本方法
## Sequential
* add方法
```
model = tf.keras.Sequential()
model.add(layer1)
model.add(layer2)
```
* 直接在里面
```
model = tf.keras.Sequential([
              layer1,
              layer2,
])
```
## 使用Model类
* 直接使用Model()
```
inputs = tf.keras.Input(shape=(3,))
x = tf.keras.layers.Dense(4,activation=tf.nn.relu)(inputs)
outputs = tf.keras.layers.Dense(5,activation=tf.nn.softmax)(x)
model = tf.keras.Model(inputs=inputs,outputs=outputs)
```
* 自定义class继承Model
```
class MyModel(tf.keras.Model):
   def __inti__(self):
     super().__init__()
   def call(self,inputs,training=False):
     x = tf.keras.layers.Dense(4,activation=tf.nn.relu)(inputs)
     outputs = tf.keras.layers.Dense(5,activation=tf.nn.softmax)(x)
     if training:
        outputs = tf.keras.layers.Dropout(0.5)(x,training=training)
     return outputs
model = MyModel()
```
## 查看model概况
```
Model.summary(line_length=None, positions=None, print_fn=None)
```