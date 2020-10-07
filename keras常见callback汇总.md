# 常见callbacks
## Base Callback class
```
class myCallBackClass(tf.keras.callbacks.Callback):
  def __init__(self):
 
  def on_train_end(*args,**kwargs):

  def on_epoch_end(*args,**kwargs):

  def on_batch_end(*args,**kwargs):
  
```
## ModelCheckpoint
```
tf.keras.callbacks.ModelCheckpoint(
    filepath,
    monitor="val_loss",
    verbose=0,
    save_best_only=False,
    save_weights_only=False,
    mode="auto",
    save_freq="epoch",
    options=None,
    **kwargs
)
```
### example
```
saveModel = callbacks.ModelCheckpoint("vgg16_1.hdf5",
                    monitor='val_loss',
                    save_best_only=True,
                    save_weights_only=False,
                    mode="auto",
                    save_freq="epoch")
```
## TensorBoard
```
tf.keras.callbacks.TensorBoard(
    log_dir="logs",
    histogram_freq=0,
    write_graph=True,
    write_images=False,
    update_freq="epoch",
    profile_batch=2,
    embeddings_freq=0,
    embeddings_metadata=None,
    **kwargs
)
```
## EarlyStopping

```
earlyStopping = callbacks.EarlyStopping(
    monitor= "val_accuracy",
    # minimum improvement
    min_delta=0,
    # Number of epochs with no improvements  
    patience=40,
    verbose=1,
    mode='auto'

)
```
## LearningRateScheduler
```
def VGGScheduler(epoch,learning_rate):
  if epoch<epoch_num*0.4:
    return learning_rate
  if epoch<epoch_num*0.8:
    return learning_rate*0.1
  return learning_rate*0.01
update_lr = callbacks.LearningRateScheduler(VGGScheduler)
```

## CSVLogger
```
tf.keras.callbacks.CSVLogger(filename, separator=",", append=False)
```