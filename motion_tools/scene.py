"""Versioned object scene contract shared by preparation and training."""

import re
from pathlib import Path

import numpy as np


def asset_names(names):
    used = set()
    result = []
    for i, name in enumerate(names):
        safe = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower() or f"object_{i}"
        while safe in used:
            safe += f"_{i}"
        used.add(safe)
        result.append(f"motion_object_{safe}")
    return result


def read_scene(path):
    """Read prepared N,T arrays, retaining support for the legacy basket file."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "scene_object_names" not in data:
            if np.asarray(data["object_pos"]).ndim != 2:
                raise ValueError("Expected prepared scene_object_pos arrays with object and frame axes.")
            names = [str(np.asarray(data.get("object_name", "object")).item())]
            pos = data["object_pos"][None]
            quat = data["object_quat"][None]
        else:
            names = data["scene_object_names"].astype(str).tolist()
            pos, quat = data["scene_object_pos"], data["scene_object_quat"]
        n = len(names)
        primary = int(np.asarray(data.get("scene_primary_object_index", 0)).item())
        if not 0 <= primary < n or pos.shape != (n, pos.shape[1], 3) or quat.shape != (*pos.shape[:2], 4):
            raise ValueError("Invalid scene object axes or primary index")
        dynamic = np.asarray(data.get("scene_object_dynamic", np.arange(n) == primary), dtype=bool)
        if dynamic.shape != (n,) or (dynamic.any() and not dynamic[primary]):
            raise ValueError("When a scene has dynamic objects, its primary object must be dynamic")
        result = dict(names=names, assets=asset_names(names), pos=pos, quat=quat, primary=primary, dynamic=dynamic)
        for field, default in [("lin_vel", np.zeros_like(pos)), ("ang_vel", np.zeros_like(pos))]:
            result[field] = np.asarray(data.get(f"scene_object_{field}", default))
        for field in ["urdf_paths", "sizes", "masses", "collision_enabled", "contact_activity"]:
            key = f"scene_object_{field}"
            result[field] = np.asarray(data[key]) if key in data else None
        result["version"] = int(np.asarray(data.get("scene_schema_version", 0)).item())
        if result["version"] not in (0, 1):
            raise ValueError(f"Unsupported scene schema version: {result['version']}")
        for field, shape in [
            ("pos", pos.shape),
            ("quat", (*pos.shape[:2], 4)),
            ("lin_vel", pos.shape),
            ("ang_vel", pos.shape),
        ]:
            value = result[field]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid scene {field}")
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=1e-4):
            raise ValueError("Scene quaternions must be normalized wxyz")
        if result["version"]:
            for field, shape in [
                ("urdf_paths", (n,)),
                ("sizes", (n, 3)),
                ("masses", (n,)),
                ("collision_enabled", (n,)),
                ("contact_activity", (n, pos.shape[1], 2)),
            ]:
                if result[field] is None or result[field].shape != shape:
                    raise ValueError(f"Invalid/missing scene_object_{field}; expected {shape}")
            for field in ["sizes", "masses"]:
                if not np.isfinite(result[field]).all() or np.any(result[field] <= 0):
                    raise ValueError(f"Scene {field} must be finite and positive")
            if not np.isfinite(result["contact_activity"]).all():
                raise ValueError("Non-finite contact activity")
    return result
