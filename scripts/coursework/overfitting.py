import csv
import json
import subprocess
import time
from pathlib import Path

base = Path("results/coursework/concrete/overfitting")

epochs_values = [25, 50, 100, 200, 400, 800]

with open("results/coursework/concrete/epochs/best.json") as file:
    config = json.load(file)

with open(base / "summary.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "epochs",
        "train_mse",
        "validation_mse",
        "time_seconds"
    ])

    for i, epochs in enumerate(epochs_values, start=1):
        print(f"\nExperiment {i}/{len(epochs_values)}")
        print(f"Epochs: {epochs}", flush=True)

        run_dir = base / f"epochs_{epochs}"
        run_dir.mkdir(parents=True, exist_ok=True)

        config["model"]["params"]["epochs"] = epochs

        config_path = run_dir / "model.json"

        with open(config_path, "w") as config_file:
            json.dump(config, config_file, indent=4)

        start = time.perf_counter()

        result = subprocess.run(
            [
                "./build/evaluate_model",
                "--train", str(base / "train.csv"),
                "--test", str(base / "validation.csv"),
                "--schema", str(base / "schema.json"),
                "--preprocessing-config",
                "configs/coursework/preprocessing.json",
                "--model-config", str(config_path),
                "--metrics-output",
                str(run_dir / "metrics.csv"),
                "--predictions-output",
                str(run_dir / "predictions.csv")
            ],
            capture_output=True,
            text=True,
            check=True
        )

        elapsed = time.perf_counter() - start

        print(result.stdout)

        for line in result.stdout.splitlines():
            parts = line.split()

            if len(parts) == 3 and parts[0] == "mse":
                train_mse = float(parts[1])
                validation_mse = float(parts[2])
                break
        else:
            raise RuntimeError("MSE not found")

        writer.writerow([
            epochs,
            train_mse,
            validation_mse,
            elapsed
        ])

        file.flush()

        print(f"Time: {elapsed:.2f} seconds")

print("\nExperiment completed.")
print(f"Results: {base / 'summary.csv'}")