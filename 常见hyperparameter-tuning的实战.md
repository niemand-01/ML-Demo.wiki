# 背景
hp-tunning在ml领域一般有2种方法：
- 随机搜索random search
  对应的方法在sklearn里面是sklearn.model_selection.RandomizedSearchCV
- 网格搜索grid search
  对应的方法在sklearn里面是sklearn.model_selection.GridSearchCV

具体使用方法参考这篇[kaggle](https://www.kaggle.com/tboyle10/hyperparameter-tuning/notebook)

# hp-tunning在torch和tf里面的应用：
## torch: 
### Raytune
- 主要看main func里面的这些参数,定义了下面4个hp(search space)
```
config = {
        "l1": tune.sample_from(lambda _: 2 ** np.random.randint(2, 9)),
        "l2": tune.sample_from(lambda _: 2 ** np.random.randint(2, 9)),
        "lr": tune.loguniform(1e-4, 1e-1),
        "batch_size": tune.choice([2, 4, 8, 16])
    }
```
- 使用了scheduler停止运算如果hp导致的loss很差
```
    # A scheduler decides which trials to run, stop, or pause
    scheduler = ASHAScheduler(
        metric="loss",
        mode="min",
        max_t=max_num_epochs,
        grace_period=1,
        reduction_factor=2)
```
- 打印进度
```
    # print progress
    reporter = CLIReporter(
        # parameter_columns=["l1", "l2", "lr", "batch_size"],
        metric_columns=["loss", "accuracy", "training_iteration"])
```
- 真正开始tuning,其中data_dir存放了训练集,config是Hp,scheduler和reporter都定义了，sample应该是batchsize
```   
    # run tuning
    result = tune.run(
        partial(train, data_dir=data_dir),
        resources_per_trial={"cpu": 2, "gpu": gpus_per_trial},
        config=config,
        num_samples=num_samples,
        scheduler=scheduler,
        progress_reporter=reporter)
```
- 看一下train函数:简单的将参数换成了hp，对train和valid分别optimize，并且及时存档checkpoint,记录optimizer和net的数据
```
def train(config,checkpoint_dir=None,data_dir=None):
  # config func is a python-built-in func for exposed params configuration
  net = Net(config["l1"],config["l2"])

  # optimizer
  optimizer = optim.SGD(net.parameters(),lr=config["lr"],momentum=0.9)
  # loss
  criterion = nn.CrossEntropyLoss()

  # device
  device = "cpu"

  # save checkpoint 
  if checkpoint_dir:
    model_state,optimizer_state = torch.load(
        os.path.join(checkpoint_dir,"checkpoint")
    )
    net.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)

  # divide train/validation set = 80/20
  trainset,testset = load_data(data_dir)
  test_abs = int(len(trainset)*0.8)
  # split 20% of trainset to validationset
  train_subset,val_subset = random_split(
      trainset,[test_abs,len(trainset)-test_abs]
  )

  # load generator
  trainloader = torch.utils.data.DataLoader(
      train_subset,
      batch_size = int(config["batch_size"]),
      shuffle = True,
      num_workers = 8
  )
  validloader = torch.utils.data.DataLoader(
      val_subset,
      batch_size = int(config["batch_size"]),
      shuffle = True,
      num_workers = 8
  )

  for epoch in range(10):
    running_loss = 0.0
    epoch_steps = 0

    # each epoch traindata
    for i, data in enumerate(trainloader,0):
      # get the inputs; data is a list of [inputs, labels]
      inputs, labels = data
      inputs, labels = inputs.to(device), labels.to(device)

      # zero the parameter gradients
      optimizer.zero_grad()

      # forward + backward + optimize
      outputs = net(inputs)
      loss = criterion(outputs, labels)
      loss.backward()
      optimizer.step()

      # print statistics
      running_loss += loss.item()
      epoch_steps += 1
      if i % 2000 == 1999:  
        # print every 2000 mini-batches
        print("[%d, %5d] loss: %.3f" % (epoch + 1, i + 1,running_loss / epoch_steps))
        running_loss = 0.0

    # each epoch validdata
    # Validation loss
    val_loss = 0.0
    val_steps = 0
    total = 0
    correct = 0
    for i, data in enumerate(validloader, 0):
      # disable gradient calculation
      with torch.no_grad():
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = net(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        loss = criterion(outputs, labels)
        val_loss += loss.cpu().numpy()
        val_steps += 1


    # communication with raytune
    with tune.checkpoint_dir(epoch) as checkpoint_dir:
      path = os.path.join(checkpoint_dir, "checkpoint")
      torch.save((net.state_dict(), optimizer.state_dict()), path)

    tune.report(loss=(val_loss / val_steps), accuracy=correct / total)
    print("Finished Training")
```

## tf:
### HParam
- 更偏向于一个记录param的工具，对于原先框架没有太大改动
- 定义HP
```
# define our hyperparameters
HP_NUM_UNITS = hp.HParam('num_units',hp.Discrete([16,32]))
HP_DROPOUT = hp.HParam('dropout',hp.RealInterval(0.1,0.2))
HP_OPTIMIZER = hp.HParam('optimizer',hp.Discrete(['adam','sgd']))
```
- 记录param log 初始化
```
with tf.summary.create_file_writer('logs/hparam_tuning').as_default():
  hp.hparams_config(
      hparams = [HP_NUM_UNITS,HP_DROPOUT,HP_OPTIMIZER],
      metrics = [hp.Metric(METRIC_ACCURACY,display_name='accuracy')]
  )
```
- 运行时候也要打开logwriter,并且表明记录
```
# define run
def run(run_dir,hparams):
  with tf.summary.create_file_writer(run_dir).as_default():
    # record the values used in this trial
    hp.hparams(hparams) 
    accuracy = model(hparams)
    tf.summary.scalar(METRIC_ACCURACY,accuracy,step=1)
```
- 在model里面仅仅将hp参数化传递进去
```
def model(hparams):
  model = tf.keras.Sequential([
        Flatten(),
        Dense(hparams[HP_NUM_UNITS],activation=tf.nn.relu),
        Dropout(hparams[HP_DROPOUT]),
        Dense(10,activation=tf.nn.softmax)
  ])
  model.compile(
    optimizer = hparams[HP_OPTIMIZER],
    loss= 'sparse_categorical_crossentropy',
    metrics = ['accuracy']
  )
  # run with 1 epoch to speed up for demo
  model.fit(x_train,y_train,epochs=1)
  _,accuracy = model.evaluate(x_test,y_test)
  return accuracy
```
- 最后需要手动循环所有Hp:
```
for num_units in HP_NUM_UNITS.domain.values:
  for dropout_rate in (HP_DROPOUT.domain.min_value,HP_DROPOUT.domain.max_value):
    for optimizer in HP_OPTIMIZER.domain.values:
      hparams = {
          HP_NUM_UNITS:num_units,
          HP_DROPOUT:dropout_rate,
          HP_OPTIMIZER:optimizer,
      }

      run_name = "run-%d" % session_num
      print('--- starting trial:%s'%run_name)
      print({h.name:hparams[h] for h in hparams})
      run('logs/hparam_tuning/'+run_name,hparams)
      session_num += 1
```

### Kerastuner
- 直接在model里面定义hp，不用实现初始化
```
# model
def model(hp):
  hp_units = hp.Int('units',min_value=32,max_value=512,step = 32)
  model = keras.Sequential([
          keras.layers.Flatten(input_shape=(28,28)),
          keras.layers.Dense(units=hp_units,activation='relu'),
          keras.layers.Dense(10)
  ])

  hp_learning_rate = hp.Choice('learning_rate',values = [1e-2,1e-3,1e-4])

  model.compile(
      optimizer = keras.optimizers.Adam(learning_rate=hp_learning_rate),
      loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True),
      metrics = ['accuracy']
  )

  return model
```
- 不一样的点在于model.fit方法被kt.Hyperband.search替代：
```
# hyperband instantiate
tuner = kt.Hyperband(model,
            objective = 'val_accuracy',
            max_epochs =10,
            factor =3,
            directory = 'logs/hptuning',
            project_name='intro_to_kt')

tuner.search(img_train,y_train,epochs = 10,validation_data = (img_test,y_test), callbacks = [ClearTrainingOutput()])
```
