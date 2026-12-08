"""Repair impossible cylinder/box witnesses over the interior of a terrain tile.

Keep ordinary GPU contacts. For a thin Roban foot cylinder lying completely
over a large box's top face, the exact cylinder/plane witnesses are also the
cylinder/box witnesses. Both shapes, friction, and solver parameters are retained.
"""
import warp as wp
from mujoco_warp._src import collision_convex
from mujoco_warp._src.collision_gjk import ccd, support
from mujoco_warp._src.collision_primitive import Geom
from mujoco_warp._src.types import GeomType

@wp.func
def terrain_ccd(tolerance: float, cutoff: float, gjk_iterations: int, epa_iterations: int,
                geom1: Geom, geom2: Geom, geomtype1: int, geomtype2: int,
                x_1: wp.vec3, x_2: wp.vec3, vert: wp.array(dtype=wp.vec3),
                vert_index: wp.array(dtype=int), face: wp.array(dtype=int),
                face_pr: wp.array(dtype=wp.vec3), face_norm2: wp.array(dtype=float),
                horizon: wp.array(dtype=int)):
    dist, count, p1, p2, index = ccd(tolerance, cutoff, gjk_iterations, epa_iterations,
                                      geom1, geom2, geomtype1, geomtype2, x_1, x_2,
                                      vert, vert_index, face, face_pr, face_norm2, horizon)
    if geomtype1 == GeomType.CYLINDER and geomtype2 == GeomType.BOX:
        radius = wp.length(wp.vec2(geom1.size[0],geom1.size[1]))
        center = wp.transpose(geom2.rot) @ (geom1.pos-geom2.pos)
        if (geom1.margin == 0.0 and geom2.margin == 0.0 and radius < 0.1
            and geom2.size[0] >= 5.0 and geom2.size[1] >= 5.0
            and wp.abs(center[0])+radius < geom2.size[0]
            and wp.abs(center[1])+radius < geom2.size[1]
            and center[2] > geom2.size[2]-radius):
            normal = geom2.rot @ wp.vec3(0.0,0.0,1.0)
            # Validate the contact location against the cylinder bounding sphere.
            # The positive comparison also detects NaN coordinates.
            valid = wp.length(p1-geom1.pos) <= radius+1.e-4
            if (dist < 0.0 and not valid) or not wp.isfinite(dist):
                foot = support(geom1,geomtype1,-normal).point
                gap = wp.dot(foot-geom2.pos,normal)-geom2.size[2]
                return gap,1,foot,foot-gap*normal,-1
    return dist,count,p1,p2,index

def install():
    collision_convex.ccd = terrain_ccd
