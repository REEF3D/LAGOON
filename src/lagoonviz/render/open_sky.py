# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""How much of the sun and of the sky comes to a place in the Sea and Harbour looks: the
shadows of the land (:mod:`lagoonviz.core.land_light`) and those of the clouds, which are
where the clouds of the sky are.

The materials of the water and of what stands and floats share the settings
(:data:`UNIFORMS`), the pictures (:func:`bindings`) and the function ``solid_open`` of their
shaders (:data:`WGSL`). An :class:`OpenSky` has them for a scene and puts them in.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

UNIFORMS = dict(
    shade_box0="4xf4",  # the nearer land's map: x, y, width, height
    shade_box1="4xf4",  # the farther land's
    clouds="4xf4",  # their tile: where it is (2), how many a metre, how dark their shadow
    shade_soft="2xf4",  # how soft the shadows' edges are on both maps [m] (0: no map)
    shade_level="f4",  # the still water level that the maps count from
)

WGSL = """
fn solid_shade(map: texture_2d<f32>, uv: vec2<f32>, over: f32, soft: f32) -> vec2<f32> {
    let made = textureSampleLevel(map, s_shades, uv, 0.0).rg;
    return vec2<f32>(smoothstep(-0.4 * soft, 1.6 * soft, over - made.r), made.g);
}
fn solid_open(at: vec2<f32>, z: f32) -> vec2<f32> {
    var open = vec2<f32>(1.0);
    let m = u_material;
    let over = z - m.shade_level;
    let near = (at - m.shade_box0.xy) / m.shade_box0.zw;
    let far = (at - m.shade_box1.xy) / m.shade_box1.zw;
    if (m.shade_soft.x > 0.0 && all(near > vec2<f32>(0.0)) && all(near < vec2<f32>(1.0))) {
        open = solid_shade(t_shade0, near, over, m.shade_soft.x);
    } else if (m.shade_soft.y > 0.0 && all(far > vec2<f32>(0.0)) && all(far < vec2<f32>(1.0))) {
        open = solid_shade(t_shade1, far, over, m.shade_soft.y);
    }
    if (m.clouds.w > 0.0) {
        let hidden = textureSampleLevel(t_clouds, s_clouds, at * m.clouds.z + m.clouds.xy, 0.0).r;
        open.x *= 1.0 - m.clouds.w * hidden;
    }
    return open;
}
"""


@lru_cache(maxsize=1)
def _nothing():
    import pygfx as gfx

    return gfx.Texture(np.zeros((1, 1, 2), np.float16), dim=2, colorspace="physical")


def nothing(material) -> None:
    """A material's settings before a scene gives it some: all is open."""
    store = material._store
    store.shade0 = store.shade1 = store.clouds = _nothing()
    for name in ("shade_soft", "clouds", "shade_level"):
        material.uniform_buffer.data[name] = 0.0
    for name in ("shade_box0", "shade_box1"):
        material.uniform_buffer.data[name] = 1.0


def bindings(material, first: int) -> dict:
    """The pictures for a material's shader, numbered from ``first``."""
    from pygfx.renderers.wgpu import Binding, GfxSampler, GfxTextureView

    out = [
        Binding("s_shades", "sampler/filtering", GfxSampler("linear", "clamp"), "FRAGMENT"),
        Binding("s_clouds", "sampler/filtering", GfxSampler("linear", "repeat"), "FRAGMENT"),
    ]
    for name in ("shade0", "shade1", "clouds"):
        view = GfxTextureView(getattr(material._store, name), view_dim="2d")
        out.append(Binding(f"t_{name}", "texture/auto", view, "FRAGMENT"))
    return {first + k: binding for k, binding in enumerate(out)}


class OpenSky:
    """The shadows of a scene's land and clouds."""

    def __init__(self) -> None:
        self.shades = [_nothing(), _nothing()]
        self.clouds = _nothing()
        self.values = dict(
            shade_box0=(1.0, 1.0, 1.0, 1.0),
            shade_box1=(1.0, 1.0, 1.0, 1.0),
            clouds=(0.0, 0.0, 0.0, 0.0),
            shade_soft=(0.0, 0.0),
            shade_level=0.0,
        )
        self._made: tuple | None = None
        self._sky: str | None = None

    def set_land(self, maps, level: float) -> None:
        """The land's shadows (:func:`lagoonviz.core.land_light.light_map`), None for none."""
        self.values["shade_level"] = float(level)
        if maps is self._made:
            return
        import pygfx as gfx

        self._made, soft = maps, [0.0, 0.0]
        self.shades = [_nothing(), _nothing()]
        for k, (box, made) in enumerate(maps or ()):
            self.shades[k] = gfx.Texture(made.astype(np.float16), dim=2, colorspace="physical")
            self.values[f"shade_box{k}"] = box
            soft[k] = max(0.25 * box[2] / made.shape[1], 0.5)
        self.values["shade_soft"] = tuple(soft)

    def set_clouds(self, sky: str, sun, strength: float, drift=(0.0, 0.0)) -> None:
        """The clouds of a ``sky`` with their shadow so dark (0: none), gone by ``drift`` as
        they are in the picture of the sky."""
        import pygfx as gfx

        from lagoonviz.render import sky as skies

        kind = skies.SKIES[sky]
        # (clouds with a body are not those of the tile: its shadows would lie elsewhere)
        if strength <= 0 or kind.heaped or not 0 < kind.cover < 1:
            self.values["clouds"] = (0.0, 0.0, 0.0, 0.0)
            return
        if self._sky != sky:
            self._sky = sky
            self.clouds = gfx.Texture(skies.cloud_shadow(sky), dim=2, colorspace="physical")
        x, y, share = skies.shadow_place(sun, drift)
        self.values["clouds"] = (x, y, share, float(strength))

    def put(self, material) -> None:
        """Into a material, before a draw."""
        store = material._store
        for name, texture in zip(
            ("shade0", "shade1", "clouds"), (*self.shades, self.clouds), strict=True
        ):
            if getattr(store, name) is not texture:
                setattr(store, name, texture)
        material.set(**self.values)
