"""Draw a kinematic reference into the current MuJoCo recording scene."""
import mujoco


GHOST_RGBA = (0.38, 0.66, 0.96, 0.12)


class ReferenceOverlay:
    def __init__(self, model, player):
        self.model = model
        self.player = player
        self.data = mujoco.MjData(model)
        self.perturb = mujoco.MjvPerturb()

    def append(self, frame, options, scene):
        """Append visible moving geometry after the actual scene is updated."""
        self.player.set_reference_qpos(self.data.qpos, frame)
        mujoco.mj_forward(self.model, self.data)
        start = scene.ngeom
        mujoco.mjv_addGeoms(self.model, self.data, options, self.perturb,
                            mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
        for geom in scene.geoms[start:scene.ngeom]:
            geom.rgba[:] = GHOST_RGBA
            geom.matid = -1
            geom.emission = .15
            geom.specular = geom.reflectance = geom.shininess = 0
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
