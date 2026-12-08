# Machine Learning from Scratch

Two handwritten-digit classifiers written by hand in Python: k-nearest neighbours and one-vs-rest logistic regression trained with batch gradient descent. Both are trained on 8×8 digit images, tuned on a validation split, and compared on a separate test set using a confusion matrix, per-class precision/recall/F1 and bootstrap confidence intervals.

This was a lab assignment (Assignment 5) for the AI/ML lab course (UAI302P) at Thapar Institute of Engineering & Technology (TIET), Patiala. The rule was to build the core algorithms by hand, without OpenCV, scikit-learn or NumPy shortcuts such as `np.histogram`, `np.median` or `np.convolve`. NumPy is used only to store arrays and for basic element-wise arithmetic (including `np.exp` and `np.log`) and plain sums. Matplotlib is used only to draw the plots.

## What's implemented

The notebook has five parts: A (exploration), B (preparation), C (k-nearest neighbours), D (logistic regression) and E (evaluation, plus written answers to five questions about the results).

### Data loading and exploration

- `load_file`: reads a comma-separated data file line by line and splits each row into 64 pixel values and a label.
- `unique_labels`: collects the distinct labels with a plain list and membership check.
- `count_per_class`: counts the samples of each digit with a list of 10 counters.
- `class_means`: computes the mean image of each digit by summing rows per class and dividing by the class count.
- `pixel_variance`: computes the mean and then the variance of each of the 64 pixels over the training set, with two loops over the samples.
- `euclidean`: Euclidean distance, as the square root of the summed squared differences. It is used for the class-mean distance table and later for k-NN.

The notebook then builds a 10×10 table of distances between the class-mean images and finds the closest pair with a double loop.

### Preparation

- Every feature is scaled to the range 0–1 by dividing by 16, the largest pixel value.
- `fisher_yates`: shuffles a list of indices with the Fisher–Yates algorithm, using Python's `random` module with a fixed seed.
- `train_val_split`: uses the shuffled indices to hold out 20% of the training file as a validation set.

### k-nearest neighbours

- `manhattan`: Manhattan distance, as the sum of absolute differences.
- `k_smallest`: finds the indices of the k smallest distances by repeatedly scanning for the smallest one not yet chosen.
- `knn_predict`: majority vote among the k nearest training images. A tie is broken in favour of the class of the nearest neighbour among the tied classes.
- `knn_predict_all`: runs `knn_predict` on every image in a set.
- `accuracy`: the fraction of predictions that match the true labels, counted in a loop.

k is chosen from 1, 3, 5, 7 and 9, with both Euclidean and Manhattan distance, by validation accuracy.

### Logistic regression

- `sigmoid`: `1 / (1 + e^(-z))`.
- `cross_entropy`: mean binary cross-entropy loss, with a small epsilon (1e-12) inside the logs.
- `gradient`: the gradients of the loss with respect to the weights and bias, as the average of error × input.
- `train_binary`: trains one binary classifier with batch gradient descent, starting from zero weights and recording the loss at every iteration.
- `train_ovr`: trains 10 one-vs-rest classifiers, one per digit.
- `predict_ovr`: predicts the digit whose classifier gives the highest sigmoid probability.

Each model is trained for 300 iterations at learning rates 0.01, 0.1 and 1.0, and the best rate is chosen by validation accuracy.

### Evaluation

- `confusion_matrix`: builds the 10×10 matrix of actual against predicted digits.
- `show_cm`: plots a confusion matrix with the count written in each cell.
- `most_confused_pair`: finds the pair of digits with the most mix-ups in both directions.
- `per_class_metrics`: precision, recall and F1 for each digit, from the true positives, false positives and false negatives in the confusion matrix.
- `insertion_sort`: a plain insertion sort, used to order the bootstrap accuracies.
- `bootstrap_ci`: a 95% confidence interval for test accuracy, made by resampling the test results with replacement 1,000 times and taking the 2.5th and 97.5th percentiles of the sorted accuracies.

## Results

All numbers below are copied from the notebook's saved outputs.

### Exploration (Part A)

- Training file: 3823 samples, 64 features, 10 classes. Test file: 1797 samples, 64 features, 10 classes.
- Samples per digit range from 376 to 389 in the training file and from 174 to 183 in the test file.
- 11 pixels have a variance below 0.1, all in the leftmost and rightmost columns of the 8×8 grid: pixels 0, 8, 16, 24, 32, 40, 48 and 56 (column 0) and 31, 39 and 47 (column 7). Pixels 0 and 39 have a variance of 0.0.
- The closest pair of class-mean images is 3 and 9, at a distance of 21.94. The next closest are 5 and 9 (23.83) and 1 and 8 (23.90).

![Mean image of each digit in the training set](images/class_mean_images.png)
*Mean image of each digit over the training file.*

![Variance of each of the 64 pixels over the training set, as an 8×8 heat map](images/pixel_variance.png)
*Variance of each pixel over the training set. The outer columns are almost black, which means those pixels barely change from one image to the next.*

### Preparation (Part B)

The split gave 3059 training and 764 validation samples. Each digit makes up between 9.58% and 10.49% of the training split and between 7.72% and 11.39% of the validation split.

### k-nearest neighbours (Part C)

Validation accuracy for each k and distance:

| k | Euclidean | Manhattan |
|--:|----------:|----------:|
| 1 | 0.983     | 0.9804    |
| 3 | 0.983     | 0.9817    |
| 5 | 0.9804    | 0.9791    |
| 7 | 0.9804    | 0.9751    |
| 9 | 0.9777    | 0.9699    |

Best setting: k = 1 with Euclidean distance (validation accuracy 0.983). **Test accuracy: 0.9789.**

![k-NN validation accuracy against k for Euclidean and Manhattan distance](images/knn_validation_accuracy.png)
*Validation accuracy is highest at k = 1 or 3 and drops for larger k. Euclidean distance scores higher than Manhattan at every k.*

### Logistic regression (Part D)

| Learning rate | First loss | Final loss (300 iterations) | Validation accuracy |
|--------------:|-----------:|----------------------------:|--------------------:|
| 0.01          | 0.6931     | 0.2762                      | 0.8979              |
| 0.1           | 0.6931     | 0.1265                      | 0.9411              |
| 1.0           | 0.6931     | 0.0483                      | 0.9555              |

The loss is the mean over the 10 one-vs-rest classifiers. Best learning rate: 1.0 (validation accuracy 0.9555). **Test accuracy: 0.9304.**

For the 11 low-variance pixels, the largest absolute weight across the 10 classifiers is 0 for pixels 0, 39 and 56, and at most 0.0762 (pixel 40) for the rest.

![Training loss against iteration for learning rates 0.01, 0.1 and 1.0](images/logreg_training_loss.png)
*Mean training loss of the 10 classifiers. All three curves start at 0.6931, and the larger learning rates bring the loss down much faster.*

![Learned weights of each digit's classifier shown as 8×8 images](images/logreg_weights.png)
*Learned weights of each digit's classifier (learning rate 1.0), shown as 8×8 images on a shared colour scale: red is positive, blue is negative.*

### Evaluation (Part E)

Both models confuse **1 and 8** most often: k-NN mixed them up 9 times on the test set and logistic regression 19 times.

![Confusion matrices of k-NN and logistic regression on the test set](images/confusion_matrices.png)
*Test-set confusion matrices. Rows are the actual digits and columns the predicted ones.*

Per-class precision, recall and F1 on the test set:

| Digit | k-NN precision | k-NN recall | k-NN F1 | LogReg precision | LogReg recall | LogReg F1 |
|------:|---------------:|------------:|--------:|-----------------:|--------------:|----------:|
| 0     | 1.000          | 1.000       | 1.000   | 0.994            | 0.983         | 0.989     |
| 1     | 0.943          | 0.995       | 0.968   | 0.861            | 0.885         | 0.873     |
| 2     | 1.000          | 0.994       | 0.997   | 0.966            | 0.966         | 0.966     |
| 3     | 0.978          | 0.978       | 0.978   | 0.976            | 0.896         | 0.934     |
| 4     | 0.978          | 0.983       | 0.981   | 0.946            | 0.972         | 0.959     |
| 5     | 0.973          | 0.984       | 0.978   | 0.913            | 0.984         | 0.947     |
| 6     | 1.000          | 1.000       | 1.000   | 0.983            | 0.956         | 0.969     |
| 7     | 0.989          | 0.989       | 0.989   | 0.943            | 0.927         | 0.935     |
| 8     | 0.965          | 0.943       | 0.953   | 0.880            | 0.845         | 0.862     |
| 9     | 0.965          | 0.922       | 0.943   | 0.851            | 0.889         | 0.870     |

Test accuracy with a 95% bootstrap confidence interval (1,000 resamples):

| Model                          | Test accuracy | 95% CI           |
|--------------------------------|--------------:|------------------|
| k-NN (k = 1, Euclidean)        | 0.9789        | 0.9716 to 0.985  |
| Logistic regression (lr = 1.0) | 0.9304        | 0.9182 to 0.9421 |

## Key learnings

- **A simple k-NN beat this logistic regression.** k-NN reached 0.9789 test accuracy against 0.9304, and the two 95% confidence intervals do not overlap. That holds only for these settings: logistic regression ran for 300 iterations without regularisation, and its loss was still falling. k-NN is also slower at prediction time, because it compares every new image with all 3,059 training images.
- **Validation accuracy was optimistic for new writers.** Both models scored lower on the test set, which was written by different people: k-NN fell from 0.983 to 0.9789 and logistic regression from 0.9555 to 0.9304. The validation set came from the same writers as the training data.
- **Pixels that never change get no weight.** Each weight's gradient is the average of error × pixel value, so a pixel that is always 0 has a zero gradient and its weight stays at its starting value of 0. Pixels 0 and 39 (variance 0.0) ended with weights of exactly 0.
- **The learning rate set the speed of training.** With learning rate 1.0 the loss reached 0.0483 in 300 iterations, against 0.2762 at 0.01, which left the slower model under-trained (validation accuracy 0.8979 against 0.9555). Scaling the features to 0–1 kept the gradients small, and none of the curves oscillated.
- **Class-mean distances are only a rough guide to confusion.** The most confused pair, 1 and 8, is the third-closest pair of mean images, but the closest pair, 3 and 9, is not the most confused, because the models classify individual images rather than averages.

## Project structure

```
.
├── project.ipynb   # the full assignment: code, saved outputs and written answers (Parts A–E)
├── data/           # the digit data, one image per line: 64 pixel values (0–16), then the label
│   ├── optdigits.tra   # training file, 3823 samples
│   └── optdigits.tes   # test file, 1797 samples
├── images/         # plots taken from the notebook's saved outputs, used in this README
└── README.md
```

## How to run

The notebook was last run with **Python 3.12.10** (from the notebook metadata).

Libraries imported by the notebook:

- `numpy`
- `matplotlib`
- `Pillow` (imported as `PIL`; no cell uses it, but the import cell needs it installed)
- `math` and `random` (Python standard library)

Steps:

1. Clone the repository and change into its folder.
2. Install the dependencies:
   ```bash
   pip install numpy matplotlib pillow jupyter
   ```
3. Check that `optdigits.tra` and `optdigits.tes` are in `data/`. The notebook loads them with the relative paths `data/optdigits.tra` and `data/optdigits.tes`, so it has to be started from the repository root.
4. Start Jupyter with `jupyter notebook project.ipynb` and run all cells from top to bottom.

The shuffle and the bootstrap use fixed seeds, so the split and the confidence intervals should come out the same on every run.

## Dataset

The data is the optdigits handwritten-digit set: 8×8 images in which each pixel is a count from 0 to 16, stored as 64 comma-separated values followed by the digit label (0–9). The training file has 3823 samples and the test file 1797. According to the notebook, the training and test samples were written by different people.

**Source:** UCI Machine Learning Repository, [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

## Author

**Aryan Goyal**
B.E. Artificial Intelligence & Data Science, Thapar Institute of Engineering & Technology (TIET), Patiala

- GitHub: [AryanGoyal17](https://github.com/AryanGoyal17)
- LinkedIn: [linkedin.com/in/aryan-goyal17](https://www.linkedin.com/in/aryan-goyal17)
