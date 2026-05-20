"""YCB asset locator. Reads info_pick_v0.json metadata."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path

YCB_ROOT_DEFAULT = Path("/media/run/Work/TyGrit/assets/maniskill/data/assets/mani_skill2_ycb")


@dataclass(frozen=True)
class YcbObject:
    obj_id: str
    visual_mesh: Path
    collision_mesh: Path
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    density: float  # kg/m^3
    scale: float

    @property
    def extent(self) -> tuple[float, float, float]:
        return tuple(self.bbox_max[i] - self.bbox_min[i] for i in range(3))


def load_object(obj_id: str, root: Path | str = YCB_ROOT_DEFAULT) -> YcbObject:
    """Locate a YCB object's mesh + metadata.

    obj_id e.g. '003_cracker_box'. Mesh paths are absolute.
    """
    root = Path(root)
    info_path = root / "info_pick_v0.json"
    info = json.loads(info_path.read_text())
    if obj_id not in info:
        raise KeyError(f"object {obj_id!r} not in {info_path}. Available: {sorted(info)[:5]}…")
    meta = info[obj_id]
    bbox = meta["bbox"]
    scales = meta.get("scales", [1.0])
    obj_dir = root / "models" / obj_id
    visual = obj_dir / "textured.obj"
    coll = obj_dir / "collision.ply"
    if not visual.exists() or not coll.exists():
        raise FileNotFoundError(f"missing mesh files under {obj_dir}")
    return YcbObject(
        obj_id=obj_id,
        visual_mesh=visual,
        collision_mesh=coll,
        bbox_min=tuple(bbox["min"]),
        bbox_max=tuple(bbox["max"]),
        density=float(meta.get("density", 100.0)),
        scale=float(scales[0]),
    )


def list_objects(root: Path | str = YCB_ROOT_DEFAULT) -> list[str]:
    root = Path(root)
    info = json.loads((root / "info_pick_v0.json").read_text())
    return sorted(info.keys())
