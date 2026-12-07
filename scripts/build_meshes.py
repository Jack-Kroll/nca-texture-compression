"""Turn downloaded glTF models into the small meshes the website's 3D scene carries.

    python scripts/build_meshes.py            -> demo/meshes.json
    python scripts/build_meshes.py wall       rebuild only the named meshes, keep the others

Sources are CC0 models from polyhaven.com, geometry only (their own textures are
not used: the scene covers every object with a grown material). Put each model's
.gltf and .bin in data/models_src/<id>/ (see MODELS below for the ids).

For each model: read the triangles, shrink the triangle count by merging vertices
that fall in the same cell of a grid, split vertices along sharp edges so those
edges stay sharp, measure how much sky each vertex sees (stored as one byte and
used to darken crevices), and pack positions (16 bits per coordinate), normals
(8 bits) and triangle indices as base64.
"""
import base64
import json
import os

import numpy as np
import torch

# id: label, size factor (models are in metres; small props are enlarged), triangle target, sharp-edge angle
MODELS = {
    "dead_tree_trunk": dict(label="Fallen trunk", scale=1.3, tris=10000, crease=55),
    "boulder_01": dict(label="Boulder", scale=1.3, tris=8000, crease=60),
    "rock_07": dict(label="Rock", scale=5.5, tris=6000, crease=60),
    "concrete_road_barrier_02": dict(label="Road barrier", scale=1.25, tris=9000, crease=35),
    "barrel_03": dict(label="Barrel", scale=1.15, tris=None, crease=35),
}
# shapes made here instead of downloaded: label, size in metres (across, up, deep)
BUILT = {
    "wall": dict(label="Wall", box=(3.9, 1.9, 0.34), crease=35),
}
SRC, OUT = "data/models_src", "demo/meshes.json"
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_gltf(path):
    """All triangles of the first scene, node transforms applied: (vertices, faces)."""
    g = json.load(open(path))
    bufs = [open(os.path.join(os.path.dirname(path), b["uri"]), "rb").read() for b in g["buffers"]]

    def read(i):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        dt, n = np.dtype(TYPES[a["componentType"]]), WIDTH[a["type"]]
        off, stride = bv.get("byteOffset", 0) + a.get("byteOffset", 0), bv.get("byteStride") or dt.itemsize * n
        raw = np.frombuffer(bufs[bv["buffer"]], np.uint8, offset=off, count=(a["count"] - 1) * stride + dt.itemsize * n)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * n), (stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(a["count"], n)

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, :3] *= np.array(node.get("scale", [1, 1, 1]))
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m

    verts, faces, count = [], [], 0

    def walk(i, parent):
        node = g["nodes"][i]
        m = parent @ local(node)
        if "mesh" in node:
            nonlocal count
            for prim in g["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                v = read(prim["attributes"]["POSITION"]).astype(float)
                f = read(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim else np.arange(len(v)).reshape(-1, 3)
                if np.linalg.det(m[:3, :3]) < 0:
                    f = f[:, ::-1]
                verts.append(v @ m[:3, :3].T + m[:3, 3])
                faces.append(f + count)
                count += len(v)
        for c in node.get("children", []):
            walk(c, m)

    for root in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return np.concatenate(verts), np.concatenate(faces)


def merge(v, f, cell):
    """Merge the vertices in each grid cell into their average; drop triangles that collapse."""
    q = np.floor((v - v.min(0)) / cell).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros((inv.max() + 1, 3))
    np.add.at(out, inv, v)
    out /= np.bincount(inv)[:, None]
    f = inv[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, 1), axis=0, return_index=True)   # the same triangle twice: keep one
    return out, f[np.sort(first)]


def shrink(v, f, target):
    size = (v.max(0) - v.min(0)).max()
    if target is None or len(f) <= target:
        return merge(v, f, size * 1e-5)                              # only weld vertices that coincide
    lo, hi = size / 2000, size / 4
    for _ in range(30):                                               # find the cell size that gives the target
        mid = (lo * hi) ** 0.5
        if len(merge(v, f, mid)[1]) > target:
            lo = mid
        else:
            hi = mid
    return merge(v, f, hi)


def sharp_edges(v, f, degrees):
    """Give each vertex one normal per group of faces that point roughly the same way."""
    raw = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(raw, axis=1)
    f, raw, area = f[area > 1e-14], raw[area > 1e-14], area[area > 1e-14]
    unit, limit = raw / area[:, None], np.cos(np.radians(degrees))
    corners = np.argsort(f.ravel(), kind="stable")
    starts = np.searchsorted(f.ravel()[corners], np.arange(len(v) + 1))
    new_v, new_n, new_f = [], [], f.copy()
    for i in range(len(v)):
        mine = corners[starts[i]:starts[i + 1]]
        groups = []                                                   # [sum of face normals, corners]
        for c in mine[np.argsort(-area[mine // 3])]:
            for grp in groups:
                if unit[c // 3] @ grp[0] > limit * np.linalg.norm(grp[0]):
                    grp[0] = grp[0] + raw[c // 3]
                    grp[1].append(c)
                    break
            else:
                groups.append([raw[c // 3].copy(), [c]])
        for total, cs in groups:
            new_f.ravel()[cs] = len(new_v)
            new_v.append(v[i])
            new_n.append(total / np.linalg.norm(total))
    return np.array(new_v), np.array(new_n), new_f


def sky_seen(v, n, f, reach, rays=48, seed=0):
    """Per vertex, the share of sky it sees: rays over the hemisphere around its normal, blocked by the
    mesh itself or by the ground (y = 0) within `reach`, nearer blockers counting more."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    g = torch.Generator().manual_seed(seed)
    V, N = torch.tensor(v, dtype=torch.float32), torch.tensor(n, dtype=torch.float32)
    a, b, c = (torch.tensor(v[f[:, k]], dtype=torch.float32, device=dev) for k in range(3))
    e1, e2 = b - a, c - a
    out = torch.zeros(len(v))
    for k in range(rays):
        d = torch.randn(len(v), 3, generator=g)
        d = torch.nn.functional.normalize(d, dim=1)
        d = torch.nn.functional.normalize(N * 1.001 + d, dim=1)        # cosine-weighted around the normal
        o = V + N * reach * 0.01
        near = torch.full((len(v),), float("inf"))
        for s in range(0, len(v), 1024):                               # Moller-Trumbore, a block of rays at a time
            oo, dd = o[s:s + 1024].to(dev)[:, None], d[s:s + 1024].to(dev)[:, None]
            p = torch.cross(dd.expand(-1, len(f), -1), e2[None].expand(dd.shape[0], -1, -1), dim=2)
            det = (e1[None] * p).sum(2)
            inv = 1 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
            t0 = oo - a[None]
            u = (t0 * p).sum(2) * inv
            qv = torch.cross(t0, e1[None].expand_as(t0), dim=2)
            w = (dd * qv).sum(2) * inv
            t = (e2[None] * qv).sum(2) * inv
            hit = (det.abs() > 1e-12) & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-5)
            near[s:s + 1024] = torch.where(hit, t, torch.full_like(t, float("inf"))).min(1).values.cpu()
        floor = torch.where(d[:, 1] < -1e-4, -o[:, 1].clamp(min=0) / d[:, 1], torch.full_like(near, float("inf")))
        near = torch.minimum(near, floor)
        out += (1 - near / reach).clamp(min=0)
    return (1 - out / rays).numpy()


def box(size, step=0.12):
    """A plain block as a mesh, each face cut into squares of about `step` metres so that
    the baked sky share can vary across it (darker towards the ground)."""
    sx, sy, sz = size
    verts, faces = [], []
    for axis in range(3):
        u, w = [a for a in range(3) if a != axis]
        nu, nw = max(1, round(size[u] / step)), max(1, round(size[w] / step))
        for side in (0, 1):
            start = len(verts)
            for j in range(nw + 1):
                for i in range(nu + 1):
                    q = [0.0, 0.0, 0.0]
                    q[axis], q[u], q[w] = side * size[axis], i / nu * size[u], j / nw * size[w]
                    verts.append(q)
            for j in range(nw):
                for i in range(nu):
                    a, b = start + j * (nu + 1) + i, start + j * (nu + 1) + i + 1
                    c, d = a + nu + 1, b + nu + 1
                    quad = [(a, b, d), (a, d, c)]
                    # outward: the face normal must point along +axis on the far side, -axis on the near side
                    n = np.cross(np.subtract(verts[b], verts[a]), np.subtract(verts[d], verts[a]))[axis]
                    if (n > 0) != (side == 1):
                        quad = [(t[0], t[2], t[1]) for t in quad]
                    faces += quad
    return np.array(verts), np.array(faces, np.int64)


def pack(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode()


if __name__ == "__main__":
    import sys

    only = sys.argv[1:]                                                          # names to rebuild; the rest are kept
    meshes = json.load(open(OUT)) if only and os.path.exists(OUT) else {}
    for name, cfg in {**MODELS, **BUILT}.items():
        if only and name not in only:
            continue
        if "box" in cfg:
            v, f = box(cfg["box"])
            before = len(f)
        else:
            v, f = load_gltf(f"{SRC}/{name}/{name}.gltf")
            before = len(f)
            v = v * cfg["scale"]
            v, f = shrink(v, f, cfg["tris"])
        v[:, [0, 2]] -= (v[:, [0, 2]].max(0) + v[:, [0, 2]].min(0)) / 2      # centred, standing on y = 0
        v[:, 1] -= v[:, 1].min()
        v, n, f = sharp_edges(v, f, cfg["crease"])
        assert len(v) < 65536, name
        size = v.max(0) - v.min(0)
        seen = sky_seen(v, n, f, reach=0.5 * float(np.linalg.norm(size)))
        lo = v.min(0)
        meshes[name] = dict(label=cfg["label"], min=[round(float(x), 4) for x in lo], size=[round(float(x), 4) for x in size],
                            pos=pack(np.round((v - lo) / size * 65535), np.uint16), nrm=pack(np.round(n * 127), np.int8),
                            sky=pack(np.round(seen * 255), np.uint8), idx=pack(f, np.uint16))
        kb = sum(len(meshes[name][k]) for k in ("pos", "nrm", "sky", "idx")) / 1024
        print(f"{name}: {before} -> {len(f)} triangles, {len(v)} vertices, {size.round(2)} m, sky seen {seen.mean():.2f}, {kb:.0f} KB")
    json.dump(meshes, open(OUT, "w"), separators=(",", ":"))
    print(f"wrote {OUT}: {os.path.getsize(OUT) / 1024:.0f} KB")
