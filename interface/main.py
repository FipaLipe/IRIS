import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
import struct
from array import array
from os.path import join
from pathlib import Path
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import gaussian_filter
import pickle

TIME_RESOLUTION = 0.01

THRESHOLD_VOLTAGE = 0
SCALE_VOLTAGE = 11
CURVATURE = 1

IMAGE_THRESHOLD = 90

# BETA = 0.56
# TAU = 2.6
# K = 700

BETA = 0.76
TAU = 9
K = 766

FLUSH_TIME = 200
FINAL_COLS = 10

VOLTAGE = 2.5

NEURON_COUNT = 400
WEIGHT_COUNT = 1200
TRAIN_BATCH_SIZE = 60000
TEST_BATCH_SIZE = 10000

MAX_ITERATION = 400

# Load MNIST dataset


class MnistDataloader(object):
    def __init__(
        self,
        training_images_filepath,
        training_labels_filepath,
        test_images_filepath,
        test_labels_filepath,
    ):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath

    def read_images_labels(self, images_filepath, labels_filepath):
        labels = []
        with open(labels_filepath, "rb") as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError(
                    "Magic number mismatch, expected 2049, got {}".format(magic)
                )
            labels = array("B", file.read())

        with open(images_filepath, "rb") as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError(
                    "Magic number mismatch, expected 2051, got {}".format(magic)
                )
            image_data = array("B", file.read())
        images = []
        for i in range(size):
            images.append([0] * rows * cols)
        for i in range(size):
            img = np.array(image_data[i * rows * cols : (i + 1) * rows * cols])
            img = img.reshape(28, 28)
            images[i][:] = img

        return images, labels

    def load_data(self):
        x_train, y_train = self.read_images_labels(
            self.training_images_filepath, self.training_labels_filepath
        )
        x_test, y_test = self.read_images_labels(
            self.test_images_filepath, self.test_labels_filepath
        )
        return (x_train, y_train), (x_test, y_test)


input_path = join(Path(__file__).parent.parent.resolve(), "MNIST")
training_images_filepath = join(
    input_path, "train-images-idx3-ubyte", "train-images-idx3-ubyte"
)
training_labels_filepath = join(
    input_path, "train-labels-idx1-ubyte", "train-labels-idx1-ubyte"
)
test_images_filepath = join(
    input_path, "t10k-images-idx3-ubyte", "t10k-images-idx3-ubyte"
)
test_labels_filepath = join(
    input_path, "t10k-labels-idx1-ubyte", "t10k-labels-idx1-ubyte"
)

mnist_dataloader = MnistDataloader(
    training_images_filepath,
    training_labels_filepath,
    test_images_filepath,
    test_labels_filepath,
)

(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
x_train = np.array(x_train)
y_train = np.array(y_train)
x_test = np.array(x_test)
y_test = np.array(y_test)


def get_images_batch(batch_size=600, mode="TRAIN", rng=np.random, one_hot=True):
    [x, y] = [x_train, y_train] if mode == "TRAIN" else [x_test, y_test]

    random_idx = rng.choice(len(x), size=batch_size, replace=False)

    x_batch = x[random_idx]
    y_batch = np.eye(10)[y[random_idx]] if one_hot else y[random_idx]

    return x_batch, y_batch


# -=-=-=-=-=-=-=-=-=-


# Reservoir
def IGT_exponent(
    v,
    threshold_voltage=THRESHOLD_VOLTAGE,
    scale_voltage=SCALE_VOLTAGE,
    curvature=CURVATURE,
):
    return np.exp(
        -(
            (np.maximum(0, (np.absolute(v) - threshold_voltage)) / scale_voltage)
            ** curvature
        )
    )


def evolve_IGT(k, v, In_1, beta, tau, time_resolution):
    one_vector = np.ones_like(In_1)
    current_in_infinity = k * (one_vector - IGT_exponent(v))

    return current_in_infinity + (In_1 - current_in_infinity) * np.exp(
        -((time_resolution / tau) ** beta)
    )


def current_to_voltage(
    current_in_infinity,
    k,
    threshold_voltage=THRESHOLD_VOLTAGE,
    scale_voltage=SCALE_VOLTAGE,
    curvature=CURVATURE,
):
    return (
        np.power(
            np.log(1 / np.maximum(1e-9, (1 - (current_in_infinity / k)))), 1 / curvature
        )
        * scale_voltage
        + threshold_voltage
    )


def run_reservoir(
    images,
    labels,
    normalized_reservoir,
    reservoir_state,
    weight_input,
    weight_output,
    zeros_flush,
    bias_output=np.array([]),
    mode="TRAIN",
    image_threshold=IMAGE_THRESHOLD,
    neuron_count=NEURON_COUNT,
    k=K,
    beta=BETA,
    tau=TAU,
    time_resolution=TIME_RESOLUTION,
    final_cols=FINAL_COLS,
    voltage=VOLTAGE,
    binarize=True,
    dtype=np.uint8,
    scaler=None,
    pca=None,
    max_iterations=MAX_ITERATION,
):

    # G = nx.from_numpy_array(np.abs(weight_reservoir), create_using=nx.DiGraph)
    # pos = nx.spring_layout(G, seed=42)

    # fig, ax = plt.subplots(figsize=(6, 6))

    states = []
    predicted_results = []

    confusion_matrix = np.zeros((labels.shape[1], labels.shape[1]))
    correct_predictions_count = 0

    current_state = reservoir_state.copy()

    for i, img in enumerate(images):
        if i % 100 == 0:
            print(f"\rImagem {i}/{len(images)}", end="", flush=True)
        snapshots_diff = []
        prev = None

        image = (
            image_to_pulses(
                img,
                intervals=1,
                threshold=image_threshold,
                binarize=binarize,
                dtype=dtype,
            )
            * voltage
        )

        for j, data in enumerate(image):
            data = data.reshape(data.size, 1)

            result_current = normalized_reservoir @ current_state

            current_state = evolve_IGT(
                k,
                current_to_voltage(result_current, k) + (weight_input @ data),
                current_state,
                beta,
                tau,
                time_resolution,
            )

            # if j in (3, 7, 10):
            #     snap = current_state.flatten().copy()
            #     snapshots_diff.append(snap - prev if prev is not None else snap)
            #     prev = snap

            # ax.clear()
            # node_colors = current_state.flatten()
            # nx.draw(
            #     G, pos, ax=ax,
            #     node_color=node_colors, cmap=plt.cm.viridis,
            #     with_labels=False, node_size=200, arrows=False
            # )
            # clear_output(wait=True)
            # display(fig)

        for _ in range(final_cols):
            result_current = normalized_reservoir @ current_state

            current_state = evolve_IGT(
                k,
                current_to_voltage(result_current, k) + (weight_input @ zeros_flush),
                current_state,
                beta,
                tau,
                time_resolution,
            )

        # print(f"add {current_state.flatten()} nos {states}")
        states.append(np.concatenate([current_state.flatten()] + snapshots_diff))
        predicted_results.append(labels[i])

        if mode == "TEST":
            states_scaled = scaler.transform(states[i].reshape(1, -1))
            # states_reduced = pca.transform(states_scaled)

            y = (weight_output @ states_scaled.reshape(-1, 1)) + bias_output.reshape(
                -1, 1
            )

            predicted_label = np.argmax(y)
            expected_label = np.argmax(labels[i])

            confusion_matrix[expected_label][predicted_label] += 1

            correct_predictions_count += expected_label == predicted_label

        # for _ in range(FLUSH_TIME):
        #     result_current = normalized_reservoir @ current_state

        #     current_state = evolve_IGT(
        #         K,
        #         current_to_voltage(result_current, K) + (weight_input @ zeros_flush),
        #         current_state,
        #         beta,
        #         tau,
        #         time_resolution
        #     )

        # print(np.average(current_state))

        current_state = np.zeros((neuron_count, 1))

    states = np.array(states)
    predicted_results = np.array(predicted_results)

    if mode == "TRAIN":
        scaler = StandardScaler()
        # pca = PCA(n_components=min(0.95, 100), whiten=True, random_state=42)

        states_scaled = scaler.fit_transform(states)
        # states_reduced = pca.fit_transform(states_scaled)

        clf = LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 6), max_iter=max_iterations, n_jobs=-1
        )  # , multi_class='multinomial'
        clf.fit(states_scaled, labels.argmax(axis=1))

        weight_output = clf.coef_
        bias_output = clf.intercept_

        return weight_output, bias_output, current_state, scaler, pca

    if mode == "TEST":
        confusion_matrix = confusion_matrix / confusion_matrix.sum(
            axis=1, keepdims=True
        )

        return correct_predictions_count, confusion_matrix


# -=-=-=-=-=-==-=-=-=-=--
# Image utils


def image_to_pulses(
    img,
    intervals=0,
    binarize=True,
    threshold=IMAGE_THRESHOLD,
    dtype=np.uint8,
    mode="LINEAR",
    voltage=VOLTAGE,
):
    if mode == "LINEAR":
        pulse_trains = img.flatten()

        if binarize:
            pulse_trains = binarize_image(pulse_trains, threshold)

        zeros = np.zeros((1 + intervals) * len(pulse_trains), dtype=dtype)
        zeros[:: (1 + intervals)] = pulse_trains
        pulse_trains = zeros

        pulse_trains = pulse_trains.reshape(
            (img.shape[0], img.shape[1] * (1 + intervals))
        ).T

        return pulse_trains

    if mode == "ISOMETRIC":
        h, w = img.shape
        pulse_train_new = img.flatten()

        if binarize:
            pulse_trains = binarize_image(pulse_trains, threshold)

        pulse_train_new = (
            pulse_train_new.reshape(h // 2, 2, w // 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(-1)
        ).flatten()

        pulse_train_new = (pulse_train_new / 255) * voltage

        zeros = np.zeros((1 + intervals) * len(pulse_train_new), dtype=np.float64)
        zeros[:: (1 + intervals)] = pulse_train_new
        pulse_train_new = zeros

        pulse_train_new = pulse_train_new.reshape(
            (7 * img.shape[0], len(pulse_train_new) // (7 * img.shape[0]))
            # (img.shape[0], img.shape[1] * (1 + intervals))
        )

        return pulse_train_new


def center_surround(image, sigma=0.8):
    blur = gaussian_filter(image, sigma=sigma)

    Xcs = image - blur
    Xon = np.maximum(Xcs, 0)

    Xon = (Xon > 160).astype(np.uint8)

    return Xon


def percentil_strech(image, low=5, high=95, eps=1e-8):
    low_mask = np.percentile(image, low)
    high_mask = np.percentile(image, high)

    treated_image = (image - low_mask) / (high_mask - low_mask + eps)

    return np.clip(treated_image, 0, 1)


def gamma_scaling(image, gamma=0.7):
    return np.clip(image, 0, 1) ** gamma


def lateral_inibition(image, sigma=0.8, k=1.2):
    blur = gaussian_filter(image, sigma=sigma)

    final_image = image + k * (image - blur)

    final_image = (final_image > 1.04).astype(np.uint8)

    return np.clip(final_image, 0, 1)


def binarize_image(img, threshold=IMAGE_THRESHOLD):
    return (img > threshold).astype(np.ubyte)


def binarize_images(imgs, threshold=IMAGE_THRESHOLD):
    return [binarize_image(img, threshold) for img in imgs]


def downscale_image(img, shape):
    return img[:: img.shape[0] // shape[0], :: img.shape[1] // shape[1]]


def downscale_images(imgs, shape):
    return [downscale_image(img, shape) for img in imgs]


# -=-=-=-=-=-=-=-=-=-=-=-=-

np.set_printoptions(threshold=np.inf)
rng = np.random.default_rng(seed=42)

zeros_flush = np.zeros((28, 1))

time_space = np.linspace(
    0, zeros_flush.shape[0] * TIME_RESOLUTION, zeros_flush.shape[0]
)

# Input weights
weight_input = rng.normal(0, 1, size=(NEURON_COUNT, 28))

# Neurons' states
current_state = np.zeros((NEURON_COUNT, 1))

# Intern weights
# weight_reservoir = rng.normal(0, 1, size=(NEURON_COUNT, NEURON_COUNT))
# weight_reservoir = np.where(np.abs(weight_reservoir) < 2, 0, weight_reservoir)

# make a fully connected graph with 400 nodes and 1200 edges, with random weights
weight_reservoir = np.zeros((NEURON_COUNT, NEURON_COUNT))
edges = rng.choice(NEURON_COUNT * NEURON_COUNT, size=WEIGHT_COUNT, replace=False)
for edge in edges:
    i = edge // NEURON_COUNT
    j = edge % NEURON_COUNT
    weight_reservoir[i][j] = rng.normal(0, 1)

pd.DataFrame(weight_reservoir).to_csv(
    "assets/weight_reservoir.csv", index=False, header=False
)
pd.DataFrame(weight_reservoir).to_csv(
    "assets/weight_reservoir_treated.csv", index=False, header=False
)

# Readout weights
weight_output = rng.normal(0, 1, size=(10, NEURON_COUNT))

sum_matrix = np.ones_like(current_state) @ (
    np.ones_like(current_state).T @ abs(weight_reservoir)
)
sum_matrix = 1.0 / np.maximum(sum_matrix, 1e-12)
normalized_reservoir = sum_matrix * weight_reservoir

true_results = []
states = []

images, labels = get_images_batch(TRAIN_BATCH_SIZE, rng=rng)

time_to_train = time.time()

weight_output, bias_output, current_state, scaler, pca = run_reservoir(
    images,
    labels,
    normalized_reservoir,
    current_state,
    weight_input,
    weight_output,
    zeros_flush,
    neuron_count=NEURON_COUNT,
    k=K,
    beta=BETA,
    tau=TAU,
    time_resolution=TIME_RESOLUTION,
    final_cols=FINAL_COLS,
)

time_to_train = time.time() - time_to_train

images_test, labels_test = get_images_batch(TEST_BATCH_SIZE, mode="TEST", rng=rng)

correct_predictions_count, confusion_matrix = run_reservoir(
    images_test,
    labels_test,
    normalized_reservoir,
    current_state,
    weight_input,
    weight_output,
    zeros_flush,
    bias_output=bias_output,
    mode="TEST",
    neuron_count=NEURON_COUNT,
    k=K,
    beta=BETA,
    tau=TAU,
    time_resolution=TIME_RESOLUTION,
    final_cols=FINAL_COLS,
    scaler=scaler,
    pca=pca,
)

print(f"""-------------------------
VARIABLES:

Beta = {BETA}
Tau = {TAU}
K = {K}

Neuron count = {NEURON_COUNT}

Flush time = {FLUSH_TIME}

Train batch size = {TRAIN_BATCH_SIZE}
Test batch size = {TEST_BATCH_SIZE}

Image threshold = {IMAGE_THRESHOLD}

Time to train = {time_to_train:.2f}s

-------------------------
ACCURACY:
""")
print(
    f"{correct_predictions_count} / {len(labels_test)} : {100*(correct_predictions_count/len(labels_test)):.2f} %"
)

plt.matshow(confusion_matrix)
plt.colorbar()
plt.xlabel("Rótulo esperado")
plt.ylabel("Rótulo predito")
plt.xticks(np.arange(confusion_matrix.shape[0]))
plt.yticks(np.arange(confusion_matrix.shape[1]))
plt.savefig("assets/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix)

# values_format 控制数字格式，text_kw 控制字体大小
disp.plot(cmap="viridis", values_format=".2f", text_kw={"fontsize": 8})

plt.xlabel("Rótulo esperado")
plt.ylabel("Rótulo predito")

plt.savefig("assets/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()


# put weight_output, bias_output, current_state, scaler, pca, correct_predictions_count, confusion_matrix in a pickle file
with open("assets/reservoir_params.pkl", "wb") as f:
    pickle.dump(
        {
            "weight_output": weight_output,
            "bias_output": bias_output,
            "current_state": current_state,
            "scaler": scaler,
            "pca": pca,
            "correct_predictions_count": correct_predictions_count,
            "confusion_matrix": confusion_matrix,
        },
        f,
    )

# read the pickle file
# with open("assets/reservoir_params.pkl", "rb") as f:
#     params = pickle.load(f)
