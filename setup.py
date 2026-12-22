"""Download the training data for a user who has access to the project."""
import os


def main():
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY in your environment before downloading data.")
    from roboflow import Roboflow

    client = Roboflow(api_key=key)
    project = client.workspace("lsc-kik8c").project("bowling-pin-detection")
    dataset = project.version(1).download("yolov8")
    print("Dataset path:", dataset.location)


if __name__ == "__main__":
    main()
