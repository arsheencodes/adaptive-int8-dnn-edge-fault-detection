import os
import sys
import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODEL_PATH = os.path.join(ROOT, "results", "early_exit_cnn.keras")
DATASET_PATH = os.path.join(
    ROOT, "data", "cwru_bearing_dataset",
    "CWRU_48k_load_1_CNN_data.npz"
)

STAGE_DIR = os.path.join(ROOT, "quantization", "stages")
REPORT_PATH = os.path.join(ROOT, "results", "fair_latency_results.txt")

EXIT1_THRESHOLD = 0.90
EXIT2_THRESHOLD = 0.95

WARMUP_RUNS = 30
REPEATS = 5
MAX_SAMPLES = 300

os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_data():
    from src.dataset import load_cwru_dataset

    data = load_cwru_dataset(DATASET_PATH)

    X_test = np.asarray(data[2], dtype=np.float32)
    y_test = np.asarray(data[5])
    class_names = data[6]

    if y_test.ndim > 1 and y_test.shape[-1] > 1:
        y_test = np.argmax(y_test, axis=1)

    y_test = y_test.reshape(-1).astype(int)

    return X_test, y_test, class_names


# ============================================================
# CREATE KERAS STAGES
# ============================================================

def create_keras_predictor():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    block1 = model.get_layer("block1_pool").output
    exit1_output = model.get_layer("exit1_output").output

    block2 = model.get_layer("block2_pool").output
    exit2_output = model.get_layer("exit2_output").output

    final_output = model.get_layer("final_output").output

    stage1 = tf.keras.Model(model.input, block1)
    exit1 = tf.keras.Model(block1, exit1_output)

    stage2 = tf.keras.Model(block1, block2)
    exit2 = tf.keras.Model(block2, exit2_output)

    stage3 = tf.keras.Model(block2, final_output)

    def predict(sample):
        x = tf.convert_to_tensor(
            np.asarray(sample, dtype=np.float32)[None, ...]
        )

        # First stage
        features1 = stage1(x, training=False)
        probabilities1 = exit1(features1, training=False).numpy()[0]

        if np.max(probabilities1) >= EXIT1_THRESHOLD:
            return int(np.argmax(probabilities1)), 1

        # Second stage runs only when Exit 1 rejects.
        features2 = stage2(features1, training=False)
        probabilities2 = exit2(features2, training=False).numpy()[0]

        if np.max(probabilities2) >= EXIT2_THRESHOLD:
            return int(np.argmax(probabilities2)), 2

        # Final stage runs only when Exit 2 rejects.
        probabilities3 = stage3(features2, training=False).numpy()[0]

        return int(np.argmax(probabilities3)), 3

    return predict


# ============================================================
# CREATE TFLITE RUNNERS
# ============================================================

def create_tflite_runner(filename):
    from ai_edge_litert.interpreter import Interpreter

    path = os.path.join(STAGE_DIR, filename)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Stage model not found: {path}\n"
            "Run quantization/staged_tflite.py first."
        )

    interpreter = Interpreter(model_path=path)
    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    def run(data):
        data = np.asarray(data, dtype=np.float32)

        if data.shape == tuple(input_detail["shape"][1:]):
            data = data[None, ...]

        dtype = input_detail["dtype"]

        if dtype in (np.int8, np.uint8):
            scale, zero_point = input_detail["quantization"]

            if scale <= 0:
                raise ValueError(
                    f"Invalid quantization scale: {filename}"
                )

            data = np.round(data / scale + zero_point)

            limits = np.iinfo(dtype)
            data = np.clip(data, limits.min, limits.max)

        interpreter.set_tensor(
            input_detail["index"],
            data.astype(dtype)
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            output_detail["index"]
        )

        if output_detail["dtype"] in (np.int8, np.uint8):
            scale, zero_point = output_detail["quantization"]

            if scale > 0:
                output = (
                    output.astype(np.float32) - zero_point
                ) * scale

        return output.astype(np.float32)

    return run


# ============================================================
# CREATE CONDITIONAL TFLITE PREDICTOR
# ============================================================

def create_tflite_predictor():
    stage1 = create_tflite_runner("stage1.tflite")
    exit1 = create_tflite_runner("exit1.tflite")

    stage2 = create_tflite_runner("stage2.tflite")
    exit2 = create_tflite_runner("exit2.tflite")

    stage3 = create_tflite_runner("stage3.tflite")

    def predict(sample):
        x = np.asarray(sample, dtype=np.float32)[None, ...]

        features1 = stage1(x)
        probabilities1 = exit1(features1)[0]

        if np.max(probabilities1) >= EXIT1_THRESHOLD:
            return int(np.argmax(probabilities1)), 1

        features2 = stage2(features1)
        probabilities2 = exit2(features2)[0]

        if np.max(probabilities2) >= EXIT2_THRESHOLD:
            return int(np.argmax(probabilities2)), 2

        probabilities3 = stage3(features2)[0]

        return int(np.argmax(probabilities3)), 3

    return predict


# ============================================================
# EVALUATE ACCURACY AND EXIT DISTRIBUTION
# ============================================================

def evaluate(predict, X, y, name):
    predictions = []
    exits = {1: 0, 2: 0, 3: 0}

    print(f"\nEvaluating {name}...")

    for i, sample in enumerate(X):
        prediction, exit_id = predict(sample)

        predictions.append(prediction)
        exits[exit_id] += 1

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(X)}", end="\r")

    print()

    predictions = np.asarray(predictions)
    accuracy = accuracy_score(y, predictions)

    print(f"{name} accuracy: {accuracy * 100:.4f}%")
    print("Exit distribution:", exits)

    return {
        "predictions": predictions,
        "accuracy": float(accuracy),
        "exits": exits
    }


# ============================================================
# LATENCY BENCHMARK
# ============================================================

def benchmark(predict, samples, name):
    print(f"\nBenchmarking {name}...")

    # Warm-up: not included in recorded latency.
    for i in range(min(WARMUP_RUNS, len(samples))):
        predict(samples[i])

    all_times = []

    for repeat in range(REPEATS):
        print(f"Repeat {repeat + 1}/{REPEATS}")

        # Use the same sample order for both methods.
        for sample in samples:
            start = time.perf_counter()
            predict(sample)

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000.0

            all_times.append(elapsed_ms)

    values = np.asarray(all_times)

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "maximum": float(np.max(values))
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("FAIR KERAS VS TFLITE STAGED LATENCY BENCHMARK")
    print("=" * 65)

    X_test, y_test, _ = load_data()

    print("Test samples:", len(X_test))

    keras_predict = create_keras_predictor()
    tflite_predict = create_tflite_predictor()

    # Evaluate the complete test set.
    keras_result = evaluate(
        keras_predict, X_test, y_test, "Keras staged"
    )

    tflite_result = evaluate(
        tflite_predict, X_test, y_test, "TFLite staged"
    )

    agreement = float(np.mean(
        keras_result["predictions"] ==
        tflite_result["predictions"]
    ) * 100.0)

    # Identical test subset for both latency measurements.
    samples = X_test[:min(MAX_SAMPLES, len(X_test))]

    print("\nSamples per latency repeat:", len(samples))
    print("Number of repeats:", REPEATS)

    keras_latency = benchmark(
        keras_predict, samples, "Keras staged"
    )

    tflite_latency = benchmark(
        tflite_predict, samples, "TFLite staged"
    )

    reduction = (
        (keras_latency["mean"] - tflite_latency["mean"])
        / keras_latency["mean"]
    ) * 100.0

    accuracy_difference = (
        tflite_result["accuracy"] -
        keras_result["accuracy"]
    ) * 100.0

    report = f"""
FAIR STAGED LATENCY BENCHMARK
=============================

Test set size: {len(X_test)}
Latency samples per repeat: {len(samples)}
Warm-up runs: {min(WARMUP_RUNS, len(samples))}
Timed repeats: {REPEATS}

Keras staged accuracy: {keras_result['accuracy'] * 100:.4f}%
TFLite staged accuracy: {tflite_result['accuracy'] * 100:.4f}%
Accuracy difference: {accuracy_difference:+.4f} percentage points
Prediction agreement: {agreement:.2f}%

Keras exit distribution: {keras_result['exits']}
TFLite exit distribution: {tflite_result['exits']}

Keras mean latency: {keras_latency['mean']:.4f} ms/sample
TFLite mean latency: {tflite_latency['mean']:.4f} ms/sample

Keras median latency: {keras_latency['median']:.4f} ms/sample
TFLite median latency: {tflite_latency['median']:.4f} ms/sample

Keras P95 latency: {keras_latency['p95']:.4f} ms/sample
TFLite P95 latency: {tflite_latency['p95']:.4f} ms/sample

Keras maximum latency: {keras_latency['maximum']:.4f} ms/sample
TFLite maximum latency: {tflite_latency['maximum']:.4f} ms/sample

Measured TFLite latency reduction vs Keras staged:
{reduction:.2f}%

NOTE:
Both methods use conditional staged inference and the same test
samples. Measurements include framework/interpreter overhead.
These are host-computer results, not hardware deployment results.
"""

    print("\n" + report)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("Results saved to:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()