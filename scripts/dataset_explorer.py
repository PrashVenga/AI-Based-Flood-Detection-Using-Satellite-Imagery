import json
import os

print("=" * 50)
print("SEN12FLOOD Dataset Explorer")
print("=" * 50)

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build the path to the JSON file
json_path = os.path.join(
    script_dir,
    "..",
    "dataset",
    "SEN12FLOOD",
    "S1list.json"
)

# Normalize the path
json_path = os.path.normpath(json_path)

print("JSON Path:")
print(json_path)

print("File Exists:", os.path.exists(json_path))

# Load JSON
with open(json_path, "r") as file:
    data = json.load(file)

print("\n✅ Dataset loaded successfully!")
print(f"Total Locations: {len(data)}")

total_observations = 0
flood_count = 0
non_flood_count = 0

for location in data.values():
    for key, value in location.items():
        if isinstance(value, dict) and "FLOODING" in value:
            total_observations += 1

            if value["FLOODING"] == True:
                flood_count += 1
            else:
                non_flood_count += 1

print("\nDataset Summary")
print("-" * 50)
print(f"Total Observations: {total_observations}")
print(f"Flood Observations: {flood_count}")
print(f"Non-Flood Observations: {non_flood_count}")


dates = []

for location in data.values():
    for value in location.values():
        if isinstance(value, dict) and "date" in value:
            dates.append(value["date"])

print(f"Earliest Date: {min(dates)}")
print(f"Latest Date: {max(dates)}")