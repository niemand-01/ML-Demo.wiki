
# 记录一些常见layers
下面是索引
  * [core layers](#core-layers)
    + [Input](#input)
    + [Dense](#dense)
    + [Conv2D](#conv2d)
    + [MaxPooling2D](#maxpooling2d)
    + [AveragePooling2D](#averagepooling2d)
    + [LSTM/GRU](#lstm-gru)
    + [Bidirectional](#bidirectional)
    + [BatchNormalization](#batchnormalization)
    + [Dropout](#dropout)
    + [GaussianNoise](#gaussiannoise)
    + [Reshape](#reshape)
    + [Flatten](#flatten)
    + [Cropping2D](#cropping2d)
    + [Conv2DTranspose](#conv2dtranspose)
    + [Concatenate](#concatenate)
    + [ReLU](#relu)
    + [SoftMax](#softmax)
    + [LeakyReLU](#leakyrelu)
    + [ELU](#elu)
## core layers
### Input
```
tf.keras.Input(
    shape=None,
    batch_size=None,
    name=None,
    dtype=None,
    sparse=False,
    tensor=None,
    ragged=False,
    **kwargs
)
```
### Dense
```
tf.keras.layers.Dense(
    units,
    activation=None,
    use_bias=True,
    kernel_initializer="glorot_uniform",
    bias_initializer="zeros",
    kernel_regularizer=None,
    bias_regularizer=None,
    activity_regularizer=None,
    kernel_constraint=None,
    bias_constraint=None,
    **kwargs
)
```

### Conv2D
```
tf.keras.layers.Conv2D(
    filters,
    kernel_size,
    strides=(1, 1),
    padding="valid",
    data_format=None,
    dilation_rate=(1, 1),
    groups=1,
    activation=None,
    use_bias=True,
    kernel_initializer="glorot_uniform",
    bias_initializer="zeros",
    kernel_regularizer=None,
    bias_regularizer=None,
    activity_regularizer=None,
    kernel_constraint=None,
    bias_constraint=None,
    **kwargs
)
```
### MaxPooling2D
```
tf.keras.layers.MaxPooling2D(
    pool_size=(2, 2), strides=None, padding="valid", data_format=None, **kwargs
)
```

### AveragePooling2D
```
tf.keras.layers.AveragePooling2D(
    pool_size=(2, 2), strides=None, padding="valid", data_format=None, **kwargs
)
```

### LSTM/GRU
```
tf.keras.layers.LSTM(
    units,
    activation="tanh",
    recurrent_activation="sigmoid",
    use_bias=True,
    kernel_initializer="glorot_uniform",
    recurrent_initializer="orthogonal",
    bias_initializer="zeros",
    unit_forget_bias=True,
    kernel_regularizer=None,
    recurrent_regularizer=None,
    bias_regularizer=None,
    activity_regularizer=None,
    kernel_constraint=None,
    recurrent_constraint=None,
    bias_constraint=None,
    dropout=0.0,
    recurrent_dropout=0.0,
    implementation=2,
    return_sequences=False,
    return_state=False,
    go_backwards=False,
    stateful=False,
    time_major=False,
    unroll=False,
    **kwargs
)
```
### Bidirectional
![wiki](https://upload.wikimedia.org/wikipedia/commons/thumb/3/35/Structural_diagrams_of_unidirectional_and_bidirectional_recurrent_neural_networks.png/525px-Structural_diagrams_of_unidirectional_and_bidirectional_recurrent_neural_networks.png)
  * layer: keras.layers.RNN instance, such as keras.layers.LSTM or keras.layers.GRU. 
```
tf.keras.layers.Bidirectional(
    layer, merge_mode="concat", weights=None, backward_layer=None, **kwargs
)
```
### BatchNormalization
```
tf.keras.layers.BatchNormalization(
    axis=-1,
    momentum=0.99,
    epsilon=0.001,
    center=True,
    scale=True,
    beta_initializer="zeros",
    gamma_initializer="ones",
    moving_mean_initializer="zeros",
    moving_variance_initializer="ones",
    beta_regularizer=None,
    gamma_regularizer=None,
    beta_constraint=None,
    gamma_constraint=None,
    renorm=False,
    renorm_clipping=None,
    renorm_momentum=0.99,
    fused=None,
    trainable=True,
    virtual_batch_size=None,
    adjustment=None,
    name=None,
    **kwargs
)
```

### Dropout
```
tf.keras.layers.Dropout(rate, noise_shape=None, seed=None, **kwargs)
```
### GaussianNoise
```
tf.keras.layers.GaussianNoise(stddev, **kwargs)
```
### Reshape
```
tf.keras.layers.Reshape(target_shape, **kwargs)
```
### Flatten
```
tf.keras.layers.Flatten(data_format=None, **kwargs)
```

### Cropping2D
* Cropping layer for 2D input (e.g. picture).
* It crops along spatial dimensions, i.e. height and width.
```
tf.keras.layers.Cropping2D(
    cropping=((0, 0), (0, 0)), data_format=None, **kwargs
)
```

### Conv2DTranspose
* Transposed convolution layer (sometimes called Deconvolution).
```
tf.keras.layers.Conv2DTranspose(
    filters,
    kernel_size,
    strides=(1, 1),
    padding="valid",
    output_padding=None,
    data_format=None,
    dilation_rate=(1, 1),
    activation=None,
    use_bias=True,
    kernel_initializer="glorot_uniform",
    bias_initializer="zeros",
    kernel_regularizer=None,
    bias_regularizer=None,
    activity_regularizer=None,
    kernel_constraint=None,
    bias_constraint=None,
    **kwargs
)
```

### Concatenate
```
tf.keras.layers.Concatenate(axis=-1, **kwargs)
```

### ReLU
```
tf.keras.layers.ReLU(max_value=None, negative_slope=0, threshold=0, **kwargs)
```

### SoftMax
```
tf.keras.layers.Softmax(axis=-1, **kwargs)
```

### LeakyReLU
```
tf.keras.layers.LeakyReLU(alpha=0.3, **kwargs)
```

### ELU
```
tf.keras.layers.ELU(alpha=1.0, **kwargs)
```

for more details pls check : [keras.layers api](https://keras.io/api/layers/)



