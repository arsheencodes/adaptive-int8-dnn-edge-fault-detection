"""
Adaptive Early-Exit CNN: Raspberry Pi Deployment
=================================================

Runs conditional staged inference using five TFLite models.

Stages:
    stage1.tflite -> exit1.tflite
    stage2.tflite -> exit2.tflite
    stage3.tflite -> final prediction

Measures:
    - Prediction
    - Selected exit
    - Inference latency
    - Exit distribution
    - Accuracy, when labelled test data is provided

Run:
    python deploy_raspberry_pi.py --model-dir ./models

Optional labelled evaluation:
    python deploy_raspberry_pi.py \
        --model-dir ./models \
        --data ./CWRU_48k_load_1_CNN_data.npz
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

EXIT1_THRESHOLD = 0.90
EXIT2_THRESHOLD = 0.95

MODEL_FILES = [
    "stage1.tflite",
    "exit1.tflite",
    "stage2.tflite",
    "exit2.tflite",
    "stage3.tflite",
]

WARMUP_RUNS = 20
MAX_EVALUATION_SAMPLES = 0  # 0 means use the complete test set


# ============================================================
# TFLITE / LITERT COMPATIBILITY
# ============================================================

def create_interpreter(model_path):
    """Create an interpreter using an available supported runtime."""

    try:
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(model_path=str(model_path))
        runtime_name = "LiteRT"
    except ImportError:
        try:
            import tensorflow as tf

            interpreter = tf.lite.Interpreter(
                model_path=str(model_path)
            )
            runtime_name = "TensorFlow Lite"
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "No compatible TFLite runtime was found.\n"
                "Install a compatible LiteRT or TensorFlow Lite "
                "runtime for your Raspberry Pi."
            ) from exc

    interpreter.allocate_tensors()

    return interpreter, runtime_name


# ============================================================
# MODEL RUNNER
# ============================================================

class TFLiteRunner:
    """Runs one TFLite model and handles input/output quantization."""

    def __init__(self, model_path):
        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        self.interpreter, self.runtime_name = create_interpreter(
            self.model_path
        )

        self.input_details = (
            self.interpreter.get_input_details()[0]
        )

        self.output_details = (
            self.interpreter.get_output_details()[0]
        )

    @staticmethod
    def quantize_input(data, detail):
        dtype = detail["dtype"]
        data = np.asarray(data, dtype=np.float32)

        if dtype in (np.int8, np.uint8):
            scale, zero_point = detail["quantization"]

            if scale <= 0:
                raise ValueError(
                    "Input quantization scale is invalid."
                )

            data = np.round(data / scale + zero_point)

            limits = np.iinfo(dtype)
            data = np.clip(data, limits.min, limits.max)

        return data.astype(dtype)

    @staticmethod
    def dequantize_output(output, detail):
        if output.dtype in (np.int8, np.uint8):
            scale, zero_point = detail["quantization"]

            if scale > 0:
                output = (
                    output.astype(np.float32) - zero_point
                ) * scale
            else:
                output = output.astype(np.float32)
        else:
            output = output.astype(np.float32)

        return output

    def run(self, data):
        expected_shape = tuple(
            self.input_details["shape"][1:]
        )

        data = np.asarray(data, dtype=np.float32)

        if data.shape == expected_shape:
            data = data[None, ...]

        expected_batch_shape = tuple(
            self.input_details["shape"]
        )

        if tuple(data.shape) != expected_batch_shape:
            raise ValueError(
                f"Incorrect input shape for {self.model_path.name}. "
                f"Expected {expected_batch_shape}, got {data.shape}."
            )

        data = self.quantize_input(
            data, self.input_details
        )

        self.interpreter.set_tensor(
            self.input_details["index"], data
        )

        self.interpreter.invoke()

        output = self.interpreter.get_tensor(
            self.output_details["index"]
        )

        return self.dequantize_output(
            output, self.output_details
        )


# ============================================================
# STAGED INFERENCE PIPELINE
# ============================================================

class AdaptiveEarlyExit:
    """Executes later stages only when earlier exits reject."""

    def __init__(self, model_dir):
        model_dir = Path(model_dir)

        print("\nLoading staged models...")

        self.stage1 = TFLiteRunner(
            model_dir / "stage1.tflite"
        )

        self.exit1 = TFLiteRunner(
            model_dir / "exit1.tflite"
        )

        self.stage2 = TFLiteRunner(
            model_dir / "stage2.tflite"
        )

        self.exit2 = TFLiteRunner(
            model_dir / "exit2.tflite"
        )

        self.stage3 = TFLiteRunner(
            model_dir / "stage3.tflite"
        )

        self.runtime_name = self.stage1.runtime_name

        print("Runtime:", self.runtime_name)
        print("All five models loaded successfully.")

    @staticmethod
    def confidence(probabilities):
        probabilities = np.asarray(
            probabilities, dtype=np.float32
        ).reshape(-1)

        return float(np.max(probabilities))

    def predict(self, sample):
        start = time.perf_counter()

        # Stage 1 and Exit 1
        features1 = self.stage1.run(sample)
        probabilities1 = self.exit1.run(features1)[0]

        confidence1 = self.confidence(probabilities1)

        if confidence1 >= EXIT1_THRESHOLD:
            return {
                "prediction": int(np.argmax(probabilities1)),
                "exit": 1,
                "confidence": confidence1,
                "latency_ms": (
                    time.perf_counter() - start
                ) * 1000.0,
            }

        # Stage 2 and Exit 2
        features2 = self.stage2.run(features1)
        probabilities2 = self.exit2.run(features2)[0]

        confidence2 = self.confidence(probabilities2)

        if confidence2 >= EXIT2_THRESHOLD:
            return {
                "prediction": int(np.argmax(probabilities2)),
                "exit": 2,
                "confidence": confidence2,
                "latency_ms": (
                    time.perf_counter() - start
                ) * 1000.0,
            }

        # Final stage
        probabilities3 = self.stage3.run(features2)[0]

        return {
            "prediction": int(np.argmax(probabilities3)),
            "exit": 3,
            "confidence": self.confidence(probabilities3),
            "latency_ms": (
                time.perf_counter() - start
            ) * 1000.0,
        }


# ============================================================
# DATA LOADING
# ============================================================

def load_test_data(data_path):
    """
    Loads labelled test samples.

    IMPORTANT:
    The NPZ must contain X_test and y_test, or X and y.
    If your dataset uses different keys, inspect them first.
    """

    data_path = Path(data_path)

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    with np.load(data_path, allow_pickle=False) as data:
        keys = list(data.files)

        print("\nDataset keys:", keys)

        if "X_test" in keys and "y_test" in keys:
            X = data["X_test"]
            y = data["y_test"]
        elif "X" in keys and "y" in keys:
            X = data["X"]
            y = data["y"]
        else:
            raise ValueError(
                "Could not identify X_test/y_test or X/y in the NPZ. "
                "Inspect the dataset keys and connect the correct "
                "test arrays before evaluating accuracy."
            )

    if y.ndim > 1 and y.shape[-1] > 1:
        y = np.argmax(y, axis=1)

    y = y.reshape(-1).astype(int)

    if len(X) != len(y):
        raise ValueError(
            "The number of samples and labels does not match."
        )

    return X.astype(np.float32), y


# ============================================================
# BENCHMARK
# ============================================================

def evaluate(model, X, y=None):
    predictions = []
    exits = {1: 0, 2: 0, 3: 0}
    latencies = []
    confidences = []

    total = len(X)

    print(f"\nRunning inference on {total} samples...")

    for i, sample in enumerate(X):
        result = model.predict(sample)

        predictions.append(result["prediction"])
        exits[result["exit"]] += 1
        latencies.append(result["latency_ms"])
        confidences.append(result["confidence"])

        if (i + 1) % 100 == 0 or i + 1 == total:
            print(
                f"Processed {i + 1}/{total}",
                end="\r",
                flush=True,
            )

    predictions = np.asarray(predictions)
    latencies = np.asarray(latencies, dtype=np.float64)

    print("\n\nRESULTS")
    print("=" * 45)

    accuracy = None

    if y is not None:
        if len(y) != len(predictions):
            raise ValueError(
                "Prediction and label counts differ."
            )

        accuracy = float(
            np.mean(predictions == y) * 100.0
        )

        print(f"Accuracy: {accuracy:.4f}%")

    print("\nExit distribution:")

    for exit_id, count in exits.items():
        percentage = count / total * 100.0

        print(
            f"Exit {exit_id}: {count} samples "
            f"({percentage:.2f}%)"
        )

    early_exit_rate = (
        (exits[1] + exits[2]) / total
    ) * 100.0

    print(f"\nEarly-exit rate: {early_exit_rate:.2f}%")
    print(f"Mean latency: {np.mean(latencies):.4f} ms/sample")
    print(f"Median latency: {np.median(latencies):.4f} ms/sample")
    print(f"P95 latency: {np.percentile(latencies, 95):.4f} ms/sample")
    print(f"Maximum latency: {np.max(latencies):.4f} ms/sample")

    return {
        "accuracy_percent": accuracy,
        "exit_distribution": exits,
        "early_exit_rate_percent": early_exit_rate,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "maximum_latency_ms": float(np.max(latencies)),
        "predictions": predictions.tolist(),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Early-Exit CNN deployment"
    )

    parser.add_argument(
        "--model-dir",
        default="./models",
        help="Directory containing the five TFLite models",
    )

    parser.add_argument(
        "--data",
        default=None,
        help="Optional NPZ containing labelled test data",
    )

    parser.add_argument(
        "--output",
        default="deployment_results.json",
        help="Path for saving benchmark results",
    )

    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()

    missing = [
        name for name in MODEL_FILES
        if not (model_dir / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing model files:\n"
            + "\n".join(missing)
            + f"\nExpected directory: {model_dir}"
        )

    print("=" * 55)
    print("ADAPTIVE EARLY-EXIT CNN DEPLOYMENT")
    print("=" * 55)

    print("Operating system:", platform.platform())
    print("Architecture:", platform.machine())
    print("Python:", platform.python_version())
    print("Model directory:", model_dir)

    model = AdaptiveEarlyExit(model_dir)

    # Warm-up using a correctly shaped zero-valued input.
    input_shape = tuple(
        model.stage1.input_details["shape"][1:]
    )

    warmup_sample = np.zeros(
        input_shape, dtype=np.float32
    )

    print(f"\nWarm-up runs: {WARMUP_RUNS}")

    for _ in range(WARMUP_RUNS):
        model.predict(warmup_sample)

    print("Warm-up complete.")

    if args.data:
        X, y = load_test_data(args.data)

        if MAX_EVALUATION_SAMPLES:
            X = X[:MAX_EVALUATION_SAMPLES]
            y = y[:MAX_EVALUATION_SAMPLES]

        results = evaluate(model, X, y)

    else:
        print(
            "\nNo labelled dataset supplied. "
            "Running a smoke test only."
        )

        result = model.predict(warmup_sample)

        print("Prediction:", result["prediction"])
        print("Selected exit:", result["exit"])
        print("Confidence:", result["confidence"])
        print("Latency:", result["latency_ms"], "ms")

        results = {
            "smoke_test": result,
            "note": (
                "This is a smoke test, not an accuracy evaluation. "
                "A zero input does not represent a real bearing sample."
            ),
        }

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nResults saved to:", output_path)
    print("\nDEPLOYMENT TEST COMPLETED")


if __name__ == "__main__":
    main()