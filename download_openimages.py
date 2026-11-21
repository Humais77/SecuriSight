import fiftyone as fo
import fiftyone.zoo as foz
import os

# Download 10,000 additional images
dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    max_samples=10000,
    shuffle=True,
    seed=123,
    label_types=["detections"],
    dataset_name="open-images-v7-train-10000"
)

print("Downloaded samples:", len(dataset))
# Your local PC destination
output_dir = r"F:\New folder (2)\datasets\REAL\OpenImages"

os.makedirs(output_dir, exist_ok=True)

dataset.export(
    export_dir=output_dir,
    dataset_type=fo.types.ImageDirectory
)

print("Export completed:", output_dir)