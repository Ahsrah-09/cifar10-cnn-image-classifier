# CIFAR-10 Image Classification with a Convolutional Neural Network

A **convolutional neural network (CNN)** built with TensorFlow/Keras that classifies 32x32 colour images from the CIFAR-10 dataset into 10 classes. The notebook trains for 10 epochs and reaches **70.8% test accuracy**, about seven times better than random guessing (10%).

## Dataset

**CIFAR-10**, loaded with `keras.datasets.cifar10`: 60,000 colour images of 32x32 pixels in 10 mutually exclusive classes, 6,000 per class. 50,000 images are for training and 10,000 for testing.

Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Model

| Layer | Output shape | Parameters |
|---|---|---|
| Conv2D, 32 filters (3x3), ReLU | 30 x 30 x 32 | 896 |
| MaxPooling2D (2x2) | 15 x 15 x 32 | 0 |
| Conv2D, 64 filters (3x3), ReLU | 13 x 13 x 64 | 18,496 |
| MaxPooling2D (2x2) | 6 x 6 x 64 | 0 |
| Conv2D, 64 filters (3x3), ReLU | 4 x 4 x 64 | 36,928 |
| Flatten | 1,024 | 0 |
| Dense, 64 units, ReLU | 64 | 65,600 |
| Dense, 10 units (logits) | 10 | 650 |
| **Total** | | **122,570** |

Training: Adam optimiser, sparse categorical cross-entropy (`from_logits=True`), batch size 32 (the Keras default), 10 epochs, pixels scaled to 0 to 1.

## Results (from the notebook's own training log)

| Epoch | Train accuracy | Validation accuracy | Validation loss |
|---|---|---|---|
| 1 | 44.2% | 55.6% | 1.233 |
| 5 | 69.7% | 66.1% | 0.999 |
| 8 | 75.1% | 70.3% | **0.873** (lowest) |
| 10 | 77.5% | **70.8%** | 0.876 |

Final test accuracy: **70.79%**. Training took about 13 minutes (73 to 87 seconds per epoch).

![Training curves](assets/training_curves.png)

**Reading the curves.** The gap between training and validation accuracy grows from about 0 to 6.7 points, and the validation loss bottoms out at epoch 8 while the training loss keeps falling, so the model is starting to **overfit**. Validation loss also rose at epochs 5 and 6 before recovering.

> I could not re-run the training in my environment, because the CIFAR-10 download host was blocked. The numbers above are copied from the notebook's saved output. I did check the architecture with random data: the model builds and has exactly 122,570 parameters.

## Known issues in the original notebook

- **`model.summary()` is printed too early.** It runs before the `Flatten` and `Dense` layers are added, so it shows 56,320 parameters instead of the real 122,570.
- **The test set is also the validation set.** `validation_data=(test_images, test_labels)` means the reported "test accuracy" is the same data used to watch training. It did not drive any model choice here, so the effect is small, but a separate validation split is better practice.
- **The accuracy plot hides the start.** `plt.ylim([0.5, 1])` cuts off the first epoch's training accuracy (44.2%).
- **No per-class results.** There is no confusion matrix or per-class accuracy, so we cannot see which classes (probably cat, dog, bird) are confused, and no sample predictions.
- **Overfitting is not addressed.** There is no data augmentation, dropout, batch normalisation or early stopping.
- **No saved model and no written conclusions.**
- **Housekeeping:** unused imports (`pandas`, `cv2`, `random`) and the dataset download took 32 minutes in the saved run.

## Extra: script and possible improvements

`train_cnn.py` runs the notebook's model from the command line and saves the trained model and a curves plot. With `--improved` it trains a variant with data augmentation, batch normalisation and dropout, the usual first remedies for overfitting. **That variant is a suggestion; I have not benchmarked it**, so its accuracy is unknown. I only checked that both versions build and train on random data (`--smoke-test`).

## How to run

```bash
git clone https://github.com/<your-username>/cifar10-cnn-image-classifier.git
cd cifar10-cnn-image-classifier
pip install -r requirements.txt
python train_cnn.py                   # about 13 minutes, CIFAR-10 downloads automatically
python train_cnn.py --smoke-test      # quick check on random data
jupyter notebook "Deep_learning(Mini_project_CNN).ipynb"
```

## Files

| File | Purpose |
|---|---|
| `Deep_learning(Mini_project_CNN).ipynb` | Original notebook (from the Skillit repository) |
| `train_cnn.py` | The same model as a script, plus an optional improved variant |
| `Project_Report.pdf` | Project report |
| `assets/training_curves.png` | Accuracy and loss per epoch |

## License

MIT
