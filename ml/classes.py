"""Crops and classes used by Ugao (21 PlantVillage classes across 4 crops)."""

# Folder-name prefix of each supported crop in the PlantVillage dataset
CROP_PREFIXES = {
    "Apple": "Apple___",
    "Corn": "Corn_(maize)___",
    "Potato": "Potato___",
    "Tomato": "Tomato___",
}

CROPS = list(CROP_PREFIXES)


def crop_of(class_name: str) -> str:
    for crop, prefix in CROP_PREFIXES.items():
        if class_name.startswith(prefix):
            return crop
    raise ValueError(f"Class {class_name!r} does not belong to a supported crop")


def is_supported(class_name: str) -> bool:
    return any(class_name.startswith(p) for p in CROP_PREFIXES.values())


def crop_class_indices(classes: list[str]) -> dict[str, list[int]]:
    """Map each crop to the indices of its classes in `classes`."""
    out = {crop: [] for crop in CROPS}
    for i, name in enumerate(classes):
        out[crop_of(name)].append(i)
    return out
