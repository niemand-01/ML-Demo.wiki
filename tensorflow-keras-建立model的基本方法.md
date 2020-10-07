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

## 编译model
```
Model.compile(
    optimizer="rmsprop",
    loss=None,
    metrics=None,
    loss_weights=None,
    weighted_metrics=None,
    run_eagerly=None,
    steps_per_execution=None,
    **kwargs
)
```
### 举例：
```
model.compile(
      optimizer = keras.optimizers.Adam(learning_rate=hp_learning_rate),
      loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True),
      metrics = ['accuracy']
  )
```

## fit model
```
Model.fit(
    x=None,
    y=None,
    batch_size=None,
    epochs=1,
    verbose=1,
    callbacks=None,
    validation_split=0.0,
    validation_data=None,
    shuffle=True,
    class_weight=None,
    sample_weight=None,
    initial_epoch=0,
    steps_per_epoch=None,
    validation_steps=None,
    validation_batch_size=None,
    validation_freq=1,
    max_queue_size=10,
    workers=1,
    use_multiprocessing=False,
)
```
### 举例：
```
model.fit(train_images,train_labels,
          batch_size=10,
          epochs=epoch_num,
          callbacks=[update_lr,saveModel,earlyStopping],
          validation_data=(test_images,test_labels))
```
### 常见callbacks见这里