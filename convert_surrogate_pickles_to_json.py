import json
import pickle
from pathlib import Path


def make_json_serializable(value):
    """Convert common Python objects into JSON-serializable formats."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            make_json_serializable(key): make_json_serializable(val)
            for key, val in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [make_json_serializable(item) for item in value]
    if hasattr(value, "__dict__"):
        return make_json_serializable(vars(value))
    return str(value)


def convert_pickle_file(pickle_path: Path, json_path: Path) -> None:
    with pickle_path.open("rb") as handle:
        data = pickle.load(handle)

    serializable_data = make_json_serializable(data)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(serializable_data, handle, indent=2, ensure_ascii=False)

    print(f"Converted: {pickle_path.name} -> {json_path.name}")


def main():
    root = Path(__file__).resolve().parent
    input_dir = root / "data" / "surrogate_dataset"
    if not input_dir.exists():
        raise FileNotFoundError(f"Directory not found: {input_dir}")

    for path in sorted(input_dir.glob("*.pkl")) + sorted(input_dir.glob("*.pickle")):
        output_path = path.with_suffix(".json")
        convert_pickle_file(path, output_path)

    print("Done.")


if __name__ == "__main__":
    main()
