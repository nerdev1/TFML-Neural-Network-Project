# %%
import numpy as np
import matplotlib.pyplot as plt
import tensorflow.keras.utils as config

config.set_random_seed(42)  # seeds Python, NumPy and TensorFlow

# %%
# Step 1 : Data Preprocessing

# Import the MNIST dataset from tensorflow
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import mnist


(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()

# Split the training data into 50k images for training and 10k images for validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=10000,
    random_state=42,
    stratify=y_train_full,
)

# Flatten images from (N, 28, 28) to (N, 784)
X_train = X_train.reshape(-1, 784)
X_val = X_val.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)

# Normalize pixel values from [0, 255] to [0.0, 1.0]
X_train = X_train / 255.0
X_val = X_val / 255.0
X_test = X_test / 255.0

# One-hot encode labels (e.g. 3 -> [0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]

y_train_oh = one_hot(y_train)
y_val_oh = one_hot(y_val)
y_test_oh = one_hot(y_test)

print(X_train.shape)
print(y_test_oh.shape)

# %%
# Step 2 : Feature Extraction

def extract_features(images):
    imgs = images.reshape(-1, 28, 28)

    # Average every 2x2 square of pixels (the size changes from 28x28 to 14x14 (196 features))
    newImgs = (
        imgs[:, 0::2, 0::2] +  # top left cells
        imgs[:, 0::2, 1::2] +  # top right cells
        imgs[:, 1::2, 0::2] +  # bottom left cells
        imgs[:, 1::2, 1::2]    # bottom right cells
    ) / 4.0

    return newImgs.reshape(-1, 196)

X_train = extract_features(X_train)
X_val = extract_features(X_val)
X_test = extract_features(X_test)

print(X_train.shape)

# %%
# Step 3 : Activation Fucntions and Their Derivates

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def sigmoid(z):
    # Clip the value of z to prevent overflow errors
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def softmax(z):
    # Subtract the max to prevent the np.exp() from going to infinity
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# %%
# Step 4 : Neural Network Implementation

def cross_entropy_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-9, 1.0 - 1e-9)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

class NeuralNetwork:
    def __init__(self, layer_sizes, activation_function):
        """
        layer_sizes : A list of neuron counts for each layer (e.g. [784, 16, 16, 10])
        activation_function : The name of the activation function you want to use ('relu' or 'sigmoid')
        """
        
        self.layer_sizes = layer_sizes
        self.activation_function = activation_function
        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            in_size = layer_sizes[i]
            out_size = layer_sizes[i + 1]
            
            W = np.random.randn(in_size, out_size) * 0.1
            B = np.zeros((1, out_size))
            
            self.weights.append(W)
            self.biases.append(B)

    def forward_pass(self, X):
        a_list = [X]
        z_list = []
        A = X
        num_layers = len(self.weights)

        for i in range(num_layers):
            Z = np.dot(A, self.weights[i]) + self.biases[i]

            if i == num_layers - 1:
                A = softmax(Z)
            elif self.activation_function == "relu":
                A = relu(Z)
            else:
                A = sigmoid(Z)

            a_list.append(A)
            z_list.append(Z)
            
        return A, a_list, z_list

    def backward_propagation(self, y_true, a_list, z_list, learning_rate):
        num_layers = len(self.weights)
        m = y_true.shape[0]
        dZ = a_list[-1] - y_true

        for i in reversed(range(num_layers)):
            dW = np.dot(a_list[i].T, dZ) / m
            dB = np.sum(dZ, axis=0, keepdims=True) / m

            if i > 0:
                dA_prev = np.dot(dZ, self.weights[i].T)
                if self.activation_function == "relu":
                    dZ = dA_prev * relu_derivative(z_list[i - 1])
                else:
                    dZ = dA_prev * sigmoid_derivative(z_list[i - 1])

            self.weights[i] -= learning_rate * dW
            self.biases[i] -= learning_rate * dB

    def train(self, X_train, y_train_oh, X_val, y_val_oh, epochs=10, batch_size=64, learning_rate=0.1):
        num_samples = X_train.shape[0]
        
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []

        # Training loop
        for epoch in range(epochs):
            indices = np.random.permutation(num_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train_oh[indices]

            for start in range(0, num_samples, batch_size):
                X_batch = X_shuffled[start : start + batch_size]
                y_batch = y_shuffled[start : start + batch_size]

                _, a_list, z_list = self.forward_pass(X_batch)
                self.backward_propagation(y_batch, a_list, z_list, learning_rate)

            train_probs, _, _ = self.forward_pass(X_train)
            train_loss = cross_entropy_loss(y_train_oh, train_probs)
            train_acc = np.mean(np.argmax(train_probs, axis=1) == np.argmax(y_train_oh, axis=1)) * 100

            val_probs, _, _ = self.forward_pass(X_val)
            val_loss = cross_entropy_loss(y_val_oh, val_probs)
            val_acc = np.mean(np.argmax(val_probs, axis=1) == np.argmax(y_val_oh, axis=1)) * 100

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)

            print(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - "
                f"Train Acc: {train_acc:.2f}% - Val Acc: {val_acc:.2f}%"
            )

        return train_losses, val_losses, train_accs, val_accs

    def predict(self, sample):
        sample = sample.reshape(1, -1)
        probs, _, _ = self.forward_pass(sample)
        predicted_class = np.argmax(probs)
        return predicted_class

# %%
# Step 5 : Plotting Results Implementation

def plot_results(train_losses, val_losses, train_accs, val_accs):
    epochs = range(1, len(train_losses) + 1)

    # Figure 1: Training Loss vs Validation Loss
    plt.figure()
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

    # Figure 2: Training Accuracy vs Validation Accuracy
    plt.figure()
    plt.plot(epochs, train_accs, label="Training Accuracy")
    plt.plot(epochs, val_accs, label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.show()

# %%
# Step 6 : Training, Testing and Plotting Results

hidden_layers = [16, 16]
activation_function = "relu"
layer_sizes = [X_train.shape[1]] + hidden_layers + [y_train_oh.shape[1]]

nn = NeuralNetwork(layer_sizes, activation_function)
train_losses, val_losses, train_accs, val_accs = nn.train(
    X_train, y_train_oh, X_val, y_val_oh, epochs=10, batch_size=64, learning_rate=0.1
)

test_probs, _, _ = nn.forward_pass(X_test)
test_preds = np.argmax(test_probs, axis=1)
test_acc = np.mean(test_preds == y_test) * 100

print(f"\nFinal Test Accuracy: {test_acc:.2f}%")

sample_index = 9
print(f"\nTesting image #{sample_index} (Actual digit: {y_test[sample_index]}):")
print(f"Predicted digit: {nn.predict(X_test[sample_index])}\n")

plot_results(train_losses, val_losses, train_accs, val_accs)

# %%
# Step 7 : Comparing With TensorFlow

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import SGD

tf_model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(16, activation="relu"),
    Dense(16, activation="relu"),
    Dense(y_train_oh.shape[1], activation="softmax"),
])

tf_model.compile(
    optimizer=SGD(learning_rate=0.1),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history = tf_model.fit(
    X_train,
    y_train_oh,
    validation_data=(X_val, y_val_oh),
    epochs=10,
    batch_size=64,
)

tf_test_loss, tf_test_acc = tf_model.evaluate(X_test, y_test_oh, verbose=0)
print(f"\nTensorFlow Final Test Accuracy: {tf_test_acc * 100:.2f}%")

tf_test_preds = np.argmax(tf_model.predict(X_test, verbose=0), axis=1)

tf_train_accs = [acc * 100 for acc in history.history["accuracy"]]
tf_val_accs = [acc * 100 for acc in history.history["val_accuracy"]]

plot_results(
    history.history["loss"],
    history.history["val_loss"],
    tf_train_accs,
    tf_val_accs,
)

# %%
# Step 8: Evaluation and Comparison

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
import matplotlib.pyplot as plt
import numpy as np

# Make sure both models are evaluated on the same test set
scratch_test_accuracy = accuracy_score(y_test, test_preds) * 100
tensorflow_test_accuracy = accuracy_score(y_test, tf_test_preds) * 100

# 1. Classification Reports
print("=" * 60)
print("FROM SCRATCH NEURAL NETWORK - CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, test_preds, digits=4, zero_division=0))

print("=" * 60)
print("TENSORFLOW NEURAL NETWORK - CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, tf_test_preds, digits=4, zero_division=0))

# 2. Confusion Matrices
class_names = [str(i) for i in range(10)]
cm_scratch = confusion_matrix(y_test, test_preds, labels=np.arange(10))
cm_tensorflow = confusion_matrix(y_test, tf_test_preds, labels=np.arange(10))

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, cm, title in [
    (axes[0], cm_scratch, "Scratch NN Confusion Matrix"),
    (axes[1], cm_tensorflow, "TensorFlow Confusion Matrix")
]:
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    threshold = cm.max() / 2.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col, row, f"{cm[row, col]}",
                ha="center", va="center",
                color="white" if cm[row, col] > threshold else "black",
                fontsize=7
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("confusion_matrices_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

# 3. Test Accuracy Comparison
model_names = ["Scratch NN", "TensorFlow NN"]
test_accuracies = [scratch_test_accuracy, tensorflow_test_accuracy]

plt.figure(figsize=(8, 5))
bars = plt.bar(
    model_names,
    test_accuracies,
    color=["steelblue", "seagreen"],
    width=0.55
)
plt.ylim(0, 100)
plt.ylabel("Test Accuracy (%)")
plt.title("Test Accuracy Comparison")
plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, test_accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.5,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontweight="bold"
    )

plt.tight_layout()
plt.savefig("test_accuracy_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

# 4. Final comparison summary
print("\nFINAL MODEL COMPARISON")
print(f"Scratch NN Test Accuracy: {scratch_test_accuracy:.2f}%")
print(f"TensorFlow Test Accuracy: {tensorflow_test_accuracy:.2f}%")

difference = abs(scratch_test_accuracy - tensorflow_test_accuracy)
if scratch_test_accuracy > tensorflow_test_accuracy:
    print(f"Scratch NN performed better by {difference:.2f} percentage points.")
elif tensorflow_test_accuracy > scratch_test_accuracy:
    print(f"TensorFlow NN performed better by {difference:.2f} percentage points.")
else:
    print("Both models achieved the same test accuracy.")