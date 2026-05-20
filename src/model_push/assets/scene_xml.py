"""Build an MJCF XML string for the push scene: plane + YCB object + mocap pusher.

The YCB object's collision mesh (collision.ply) is the only collision shape
for the body. The visual mesh (textured.obj) is added with `contype=0
conaffinity=0` so it shows up in renders without affecting dynamics. The
pusher is a small kinematic cylinder driven by a mocap body — no actuators.
"""
from __future__ import annotations
from pathlib import Path
from textwrap import dedent

from .mesh_utils import ensure_mujoco_compatible_mesh
from .ycb import YcbObject


def build_scene_xml(
    obj: YcbObject,
    *,
    initial_pos: tuple[float, float, float] = (0.0, 0.0, 0.05),
    initial_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    pusher_radius: float = 0.02,
    pusher_initial_pos: tuple[float, float, float] = (0.5, 0.5, 0.02),
    table_friction: tuple[float, float, float] = (0.6, 0.5, 0.001),
    object_friction: tuple[float, float, float] = (0.6, 0.5, 0.001),
    timestep: float = 0.002,
    iterations: int = 10,
    solver_tolerance: float = 1e-6,
    density_override: float | None = None,
    cone: str = "pyramidal",
    convex_hull_collision: bool = False,
    goal_xy: tuple[float, float] | None = None,
    goal_yaw: float = 0.0,
    goal_z: float | None = None,
) -> str:
    """Return an MJCF XML string that loads the object via absolute mesh path.

    initial_pos[2] should be chosen so the object rests on the plane — usually
    just above the table height; the simulator will settle it.
    """
    # MJX has a degenerate sphere-mesh contact for the raw YCB collision PLYs
    # (emits "coplanar face >20 verts" and produces zero contact response for
    # all actions). Pre-computing the convex hull eliminates this. Visual mesh
    # keeps its true geometry for rendering.
    coll_path = str(ensure_mujoco_compatible_mesh(
        obj.collision_mesh, obj.scale, convex_hull=convex_hull_collision
    ).resolve())
    vis_path = str(ensure_mujoco_compatible_mesh(obj.visual_mesh, obj.scale).resolve())

    # Find the texture PNG that ships next to the YCB visual mesh, if any.
    # YCB layout is: textured.obj + textured.mtl + texture_map.png (sometimes
    # material_0.png). MuJoCo doesn't read MTL files — we must declare the
    # texture explicitly.
    import math
    from pathlib import Path as _P
    tex_material_block = ""
    tex_material_attr = 'material="obj_mat"'
    vis_dir = _P(obj.visual_mesh).parent
    for cand in ["texture_map.png", "material_0.png"]:
        cand_path = vis_dir / cand
        if cand_path.exists():
            tex_material_block = (
                f'<texture name="obj_tex" type="2d" file="{cand_path.resolve()}"/>\n'
                f'    <material name="obj_textured_mat" texture="obj_tex" '
                f'specular="0.2" shininess="0.3"/>'
            )
            tex_material_attr = 'material="obj_textured_mat"'
            break

    # Goal-pose visualization (translucent green ghost mesh), purely for
    # rendering — no collision, no inertia. Group 2 is visible by default.
    goal_block = ""
    if goal_xy is not None:
        gz = goal_z if goal_z is not None else initial_pos[2]
        gqw = math.cos(goal_yaw / 2.0)
        gqz = math.sin(goal_yaw / 2.0)
        goal_block = f"""
    <body name="goal_ghost" pos="{goal_xy[0]:.6f} {goal_xy[1]:.6f} {gz:.6f}"
          quat="{gqw:.6f} 0 0 {gqz:.6f}" mocap="true">
      <geom name="goal_ghost_geom" type="mesh" mesh="obj_vis"
            contype="0" conaffinity="0" material="goal_mat" group="2"/>
    </body>"""
    density = density_override if density_override is not None else obj.density
    fx, fy, ft = object_friction
    tfx, tfy, tft = table_friction
    pq = " ".join(f"{x:.6f}" for x in initial_pos)
    pqu = " ".join(f"{x:.6f}" for x in initial_quat)
    pp = " ".join(f"{x:.6f}" for x in pusher_initial_pos)
    obj_friction = f"{fx} {fy} {ft}"
    table_friction_str = f"{tfx} {tfy} {tft}"

    xml = f"""
<mujoco model="push_scene">
  <option timestep="{timestep}" iterations="{iterations}" solver="Newton"
          tolerance="{solver_tolerance}" integrator="implicitfast"
          cone="{cone}" jacobian="dense"/>

  <compiler angle="radian" meshdir="" autolimits="true"/>

  <visual>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4" specular="0.0 0.0 0.0"/>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map shadowscale="0.5"/>
  </visual>

  <asset>
    <mesh name="obj_coll" file="{coll_path}" scale="{obj.scale} {obj.scale} {obj.scale}"/>
    <mesh name="obj_vis"  file="{vis_path}"  scale="{obj.scale} {obj.scale} {obj.scale}"/>
    <material name="table_mat" rgba="0.85 0.85 0.88 1"/>
    <material name="obj_mat"   rgba="0.85 0.6 0.3 1"/>
    <material name="pusher_mat" rgba="0.2 0.2 0.9 1"/>
    <material name="goal_mat"  rgba="0.2 0.85 0.3 0.35"/>
    {tex_material_block}
  </asset>

  <default>
    <default class="object">
      <geom friction="{obj_friction}" density="{density}"
            solref="0.01 1" solimp="0.9 0.95 0.001"/>
    </default>
    <default class="pusher">
      <geom friction="{obj_friction}" solref="0.01 1" solimp="0.9 0.95 0.001"/>
    </default>
  </default>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="table" type="plane" size="1 1 0.05" pos="0 0 0" friction="{table_friction_str}"
          material="table_mat" condim="3"/>

    <body name="object" pos="{pq}" quat="{pqu}">
      <freejoint name="object_free"/>
      <geom name="object_coll" class="object" type="mesh" mesh="obj_coll" condim="3"
            group="3"/>
      <geom name="object_vis"  type="mesh" mesh="obj_vis" contype="0" conaffinity="0"
            mass="0" {tex_material_attr} group="2"/>
    </body>

    <body name="pusher" mocap="true" pos="{pp}">
      <geom name="pusher_geom" class="pusher" type="sphere"
            size="{pusher_radius}"
            material="pusher_mat" condim="3"/>
    </body>
{goal_block}
  </worldbody>
</mujoco>
""".strip()
    return dedent(xml)
