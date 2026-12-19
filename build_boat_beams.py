bl_info = {
    "name": "Beam Guide",
    "author": "Claude",
    "version": (2, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Beam Guide",
    "description": "Builds separate rectangular beams inside an EXISTING triangle wireframe "
                   "(3 edges). Thickness grows inward only.",
    "category": "Object",
}

import bpy
import traceback
import bmesh
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from math import hypot, atan2, degrees, asin, pi, sin, cos
from mathutils import Vector, Matrix
from bpy.props import FloatProperty, BoolProperty, PointerProperty, StringProperty, EnumProperty
from bpy_extras import view3d_utils


def _dec():
    """Decimals shown / copied: 2 or 3 (setting in the panel)."""
    try:
        return 3 if bpy.context.scene.bbft_decimals == '3' else 2
    except Exception:
        return 2


def nd(v):
    return "%.*f" % (_dec(), v + 0.0)


# ----------------------------------------------------------------- 2D helpers
def inradius(P):
    a = hypot(P[1][0] - P[0][0], P[1][1] - P[0][1])
    b = hypot(P[2][0] - P[1][0], P[2][1] - P[1][1])
    c = hypot(P[0][0] - P[2][0], P[0][1] - P[2][1])
    area = abs((P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) -
               (P[2][0] - P[0][0]) * (P[1][1] - P[0][1])) * 0.5
    per = a + b + c
    return 2.0 * area / per if per > 0 else 0.0


def clip_to_triangle(poly, P):
    """Sutherland-Hodgman clip against a CCW triangle."""
    eps = 1e-9
    for i in range(3):
        if not poly:
            break
        a, b = P[i], P[(i + 1) % 3]
        ex, ez = b[0] - a[0], b[1] - a[1]
        ln = hypot(ex, ez)
        nx, nz = -ez / ln, ex / ln  # inward normal

        def dist(p):
            return (p[0] - a[0]) * nx + (p[1] - a[1]) * nz

        out = []
        prev = poly[-1]
        dprev = dist(prev)
        for cur in poly:
            dc = dist(cur)
            if dc >= -eps:
                if dprev < -eps:
                    t = dprev / (dprev - dc)
                    out.append((prev[0] + t * (cur[0] - prev[0]),
                                prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif dprev >= -eps:
                t = dprev / (dprev - dc)
                out.append((prev[0] + t * (cur[0] - prev[0]),
                            prev[1] + t * (cur[1] - prev[1])))
            prev, dprev = cur, dc
        poly = out
    return poly


def dedupe(poly):
    res = []
    for p in poly:
        if not res or hypot(p[0] - res[-1][0], p[1] - res[-1][1]) > 1e-7:
            res.append(p)
    while len(res) > 1 and hypot(res[0][0] - res[-1][0], res[0][1] - res[-1][1]) <= 1e-7:
        res.pop()
    return res


def beam_polygon(P, i, t):
    """Outer edge = the full wireframe edge (length never changes).
    Grows inward by t and is clipped so it never leaves the triangle."""
    a, b = P[i], P[(i + 1) % 3]
    ex, ez = b[0] - a[0], b[1] - a[1]
    ln = hypot(ex, ez)
    nx, nz = -ez / ln, ex / ln
    rect = [a, b, (b[0] + nx * t, b[1] + nz * t), (a[0] + nx * t, a[1] + nz * t)]
    return dedupe(clip_to_triangle(rect, P))


# ----------------------------------------------------------------- 3D helpers
def find_triangles(me):
    """All 3-edge loops (a,b,c) in the mesh."""
    adj = {}
    for e in me.edges:
        a, b = e.vertices
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    tris = set()
    for e in me.edges:
        a, b = sorted(e.vertices)
        for c in adj[a] & adj[b]:
            if c > b:
                tris.add((a, b, c))
    return sorted(tris)


def collect_triangles(me, split_faces):
    """Triangles of the wireframe: every 3-edge loop, plus (if wanted) every face cut into triangles.
    Also returns the set of REAL edges: a cut line that is not a real edge gets no beam."""
    real = {tuple(sorted(e.vertices)) for e in me.edges}
    tris = set(find_triangles(me))
    if split_faces and len(me.polygons):
        bm = bmesh.new()
        bm.from_mesh(me)
        big = [f for f in bm.faces if len(f.verts) > 3]
        if big:
            bmesh.ops.triangulate(bm, faces=big, quad_method='BEAUTY', ngon_method='CLIP')
        for f in bm.faces:
            if len(f.verts) == 3:
                tris.add(tuple(sorted(v.index for v in f.verts)))
        bm.free()
    return sorted(tris), real


def beam_slots(tris, real):
    """(triangle, edge) pairs that get a beam: the real edges only, never the cut lines."""
    return [(ti, ei) for ti, t in enumerate(tris) for ei in range(3)
            if tuple(sorted((t[ei], t[(ei + 1) % 3]))) in real]


def tri_basis(v0, v1, v2):
    """Local 2D frame of a triangle: returns (u, w, n, P2) with P2 CCW in (u,w)."""
    e1, e2 = v1 - v0, v2 - v0
    n = e1.cross(e2)
    if n.length < 1e-9:
        return None
    n.normalize()
    u = e1.normalized()
    w = n.cross(u)
    return u, w, n, [(0.0, 0.0), (e1.length, 0.0), (e2.dot(u), e2.dot(w))]


def back_sign(wire, n):
    """Which way along the normal is 'back' (default: +Y, then +Z, then +X)."""
    nw = n  # n is already in world space
    for c in (nw.y, nw.z, nw.x):
        if abs(c) > 1e-4:
            return 1.0 if c > 0 else -1.0
    return 1.0


def build_beam(me, poly, O, u, w, Minv, flip):
    """Flat single-face plate lying exactly on the wireframe plane (no depth)."""
    bm = bmesh.new()
    if len(poly) >= 3:
        verts = [bm.verts.new(Minv @ (O + u * x + w * z)) for x, z in poly]  # world -> wire-local
        if flip:
            verts.reverse()
        bm.faces.new(verts)
    bm.to_mesh(me)
    bm.free()
    me.update()


# ----------------------------------------------------------------- core
def is_beam(o):
    return (o is not None and o.parent is not None
            and "bbft_edge" in o.keys() and "bbft_tri" in o.keys()
            and o.parent.bbft.generated)


def rebuild(wire):
    if wire.mode != 'OBJECT':
        return
    tris = wire.get("bbft_tris")
    if not tris:
        return
    tris = [int(i) for i in tris]
    p = wire.bbft
    me = wire.data
    nv = len(me.vertices)
    M = wire.matrix_world
    try:
        Minv = M.inverted()
    except ValueError:
        return

    beams = {}
    for ch in wire.children:
        if is_beam(ch):
            beams[(int(ch["bbft_tri"]), int(ch["bbft_edge"]))] = ch

    bases = []
    for ti in range(len(tris) // 3):
        idx = tris[3 * ti:3 * ti + 3]
        if max(idx) >= nv:
            bases.append(None)
            continue
        v = [M @ me.vertices[i].co for i in idx]   # world space = real size
        tb = tri_basis(*v)
        bases.append(tb + (v[0],) if tb else None)

    k = max(bpy.context.scene.bbft_studs_per_bu, 1e-6)   # studs per Blender unit
    rmax = max([inradius(b[3]) for b in bases if b] or [0.0])
    if rmax > 0 and p.thickness > rmax * k + 1e-4:   # cannot pass the center
        p.thickness = rmax * k

    for ti, bs in enumerate(bases):
        for ei in range(3):
            ch = beams.get((ti, ei))
            if ch is None or ch.mode != 'OBJECT':
                continue
            if bs is None:
                build_beam(ch.data, [], Vector(), Vector(), Vector(), M, False)
                continue
            u, w, n, P2, O = bs
            t = min(p.thickness / k, inradius(P2))
            # plate faces the front (opposite of the 'back' side); fix for mirrored scale
            flip = (back_sign(wire, n) > 0) != (M.determinant() < 0)
            build_beam(ch.data, beam_polygon(P2, ei, t), O, u, w, Minv, flip)


def clear_beams(wire):
    for ch in list(wire.children):
        if is_beam(ch):
            me = ch.data
            bpy.data.objects.remove(ch)
            if me and me.users == 0:
                bpy.data.meshes.remove(me)


def _update(self, context):
    if self.generated:
        rebuild(self.id_data)


class BBFTProps(bpy.types.PropertyGroup):
    generated: BoolProperty(default=False, options={'HIDDEN'})
    thickness: FloatProperty(
        name="Thickness (studs)", default=1.0, min=0.05, update=_update,
        description="Real (world) size in Roblox studs. Grows inward toward the center only")


def find_wire(context):
    o = context.active_object
    if o is None:
        return None
    if o.type == 'MESH' and o.bbft.generated:
        return o
    if is_beam(o):
        return o.parent
    return None


# ----------------------------------------------------------------- measuring
def wpos(wire, i):
    return wire.matrix_world @ wire.data.vertices[i].co


def wrel(wire, i):
    """Vertex position rotated/scaled by the object but NOT translated (keeps angles stable)."""
    return wire.matrix_world.to_3x3() @ wire.data.vertices[i].co


def beam_ids(b):
    tris = b.parent["bbft_tris"]
    ti, ei = int(b["bbft_tri"]), int(b["bbft_edge"])
    idx = [int(tris[3 * ti + k]) for k in range(3)]
    return idx, ei


def angle_between(a, b):
    return degrees(a.angle(b))


def selected_beam(context):
    sel = [o for o in (getattr(context, "selected_objects", None) or []) if is_beam(o)]
    if not sel:
        return None
    act = context.active_object
    return act if act in sel else sel[0]


def rotation_values(w, idx, ei):
    """Z (Top Angle), Y (Slope 1), X (Slope 2): turn the block about its OWN axes in this order.
    Block X axis = face normal of the plate; X = 0 puts the beam's long side along the block's Y."""
    Q = [wrel(w, i) for i in idx]
    dq = Q[(ei + 1) % 3] - Q[ei]
    n = (Q[1] - Q[0]).cross(Q[2] - Q[0])
    if n.length < 1e-12 or dq.length < 1e-12:
        return None
    n.normalize()
    f = -n * back_sign(w, n)                               # direction the plate faces
    yb = asin(max(-1.0, min(1.0, -f.z)))
    zb = atan2(f.y, f.x) if hypot(f.x, f.y) > 1e-4 else 0.0
    Rzy = Matrix.Rotation(zb, 3, 'Z') @ Matrix.Rotation(yb, 3, 'Y')
    p = dq.normalized()                                    # long parallel edges only
    xb = atan2(p.dot(Rzy.col[2]), p.dot(Rzy.col[1]))
    if xb > pi / 2 + 1e-5:                                 # a line has no direction: (-90, 90]
        xb -= pi
    elif xb <= -pi / 2 + 1e-5:
        xb += pi

    def num(rad, wrap=False):
        v = round(degrees(rad), _dec())
        if wrap:
            v %= 360.0                                     # after rounding: 360.00 -> 0.00
        return v + 0.0
    return num(zb, True), num(yb), num(xb)


def plate_frame(w, idx, sv, tv):
    """For the triangle idx and its edge (sv, tv): (direction into the triangle, face normal)."""
    rest = [v for v in idx if v not in (sv, tv)]
    if not rest:
        return None
    S, T, R = wrel(w, sv), wrel(w, tv), wrel(w, rest[0])
    e = T - S
    v = R - S
    if e.length < 1e-12:
        return None
    e.normalize()
    u = v - e * v.dot(e)
    Q = [wrel(w, i) for i in idx]
    n = (Q[1] - Q[0]).cross(Q[2] - Q[0])
    if u.length < 1e-9 or n.length < 1e-12:
        return None
    n.normalize()
    return u.normalized(), -n * back_sign(w, n)


def pair_measure(context, b1, b2):
    """Beam 2 measured on beam 1 (the base). Seen end-on along beam 1's edge, each beam is a short
    line across its edge; both are extended into rays, and the angle is taken where they meet.
    The offset of beam 2 is given along beam 1's own axes. Nothing is refused: a beam that is not
    parallel to beam 1 only produces a warning. Returns (fold dict, note)."""
    w1, w2 = b1.parent, b2.parent
    idx1, e1 = beam_ids(b1)
    idx2, e2 = beam_ids(b2)
    if w1 == w2 and int(b1["bbft_tri"]) == int(b2["bbft_tri"]):
        return None, "Both beams are in the same triangle (see Angle 1 / Angle 2)"
    s1, t1 = idx1[e1], idx1[(e1 + 1) % 3]
    s2, t2 = idx2[e2], idx2[(e2 + 1) % 3]
    A1, B1, A2, B2 = wpos(w1, s1), wpos(w1, t1), wpos(w2, s2), wpos(w2, t2)
    L1, L2 = (B1 - A1).length, (B2 - A2).length
    if min(L1, L2) < 1e-9:
        return None, "A beam has zero length"
    d1, d2 = (B1 - A1) / L1, (B2 - A2) / L2
    if d1.dot(d2) < 0:
        d2 = -d2                                            # a line has no direction
    p1 = plate_frame(w1, idx1, s1, t1)
    p2 = plate_frame(w2, idx2, s2, t2)
    if p1 is None or p2 is None:
        return None, "These two beams could not be measured"
    u1, f1 = p1                                             # beam 1: into its triangle, face side
    u2 = p2[0] - d1 * p2[0].dot(d1)                         # beam 2 seen end-on along beam 1
    if u2.length < 1e-9:
        return None, "These two beams could not be measured"
    u2.normalize()
    k = context.scene.bbft_studs_per_bu

    # angle of the two rays, from beam 1 toward its face side (up): 180 = lying flat
    theta = round(degrees(atan2(u2.dot(f1), u2.dot(u1))) % 360.0, _dec()) % 360.0
    phi = round(180.0 - theta, _dec()) + 0.0                # slope from flat: + up, - down
    if phi == 0:
        txt = nd(0) + "\u00b0 (flat)"
    else:
        txt = "%s\u00b0 %s" % (nd(abs(phi)), "up" if phi > 0 else "down")

    # matching points in the middle of the shared stretch, and how far beam 2 sits from beam 1
    ta, tb = (A2 - A1).dot(d1), (B2 - A1).dot(d1)
    lo, hi = max(0.0, min(ta, tb)), min(L1, max(ta, tb))
    mid_t = (lo + hi) * 0.5 if hi > lo else (min(max(ta, 0.0), L1) + min(max(tb, 0.0), L1)) * 0.5
    P1m = A1 + d1 * mid_t
    P2m = A2 + d2 * (P1m - A2).dot(d2)
    delta = P2m - P1m
    X = (P1m + P2m) * 0.5                                   # where the two rays meet (fallback: middle)
    c = u1.dot(u2)
    denom = 1.0 - c * c
    shorter = min(L1, L2)
    if denom > 1e-3:                                        # not (almost) lying flat
        w0 = P1m - P2m
        dd, ee = u1.dot(w0), u2.dot(w0)
        Xc = ((P1m + u1 * ((c * ee - dd) / denom)) + (P2m + u2 * ((ee - c * dd) / denom))) * 0.5
        if (Xc - X).length <= 0.5 * shorter:
            X = Xc

    # warnings only - the most important first: the beams are not parallel along their length
    warnings = []
    par = degrees(d1.angle(d2))
    if par > 1.0:
        cd = d2.dot(d1)
        d2p = d2 - d1 * cd
        warnings.append("Not parallel: %s\u00b0 (up/down %s\u00b0, sideways %s\u00b0)" % (
            nd(par), nd(abs(degrees(atan2(d2p.dot(f1), cd)))), nd(abs(degrees(atan2(d2p.dot(u1), cd))))))
    if hi - lo < 0.5 * shorter:
        apart = max(0.0, lo - hi) * k
        warnings.append("Beams barely overlap along their length" +
                        (" (%s studs apart along it)" % nd(apart) if apart > 1e-3 else ""))
    fold = {"m": X, "base": -u1, "dir": u2, "txt": txt, "phi": phi, "theta": theta,
            "tag": "Beam_%d_%d" % (int(b2["bbft_tri"]), e2),
            "u1": u1, "f1": f1, "p1": P1m, "p2": P2m, "A2": A2, "B2": B2, "par": par,
            "fwd": delta.dot(u1) * k, "up": delta.dot(f1) * k,
            "fwd_bu": delta.dot(u1), "up_bu": delta.dot(f1), "warnings": warnings}
    return fold, None


def analyze(context):
    """One beam selected: its own numbers. Two beams selected: beam 1 = the base, beam 2 = the one
    clicked last (active); beam 2 is measured on beam 1. None if no beam is selected."""
    sel = [o for o in (getattr(context, "selected_objects", None) or []) if is_beam(o)]
    b, b2 = selected_beam(context), None
    if len(sel) == 2:
        act = context.active_object
        b2 = act if act in sel else sel[1]
        b = [o for o in sel if o != b2][0]
    if b is None:
        return None
    try:
        w = b.parent
        flat = [int(i) for i in w["bbft_tris"]]
        tri_list = [tuple(flat[3 * i:3 * i + 3]) for i in range(len(flat) // 3)]
        idx, ei = beam_ids(b)
        ti = int(b["bbft_tri"])
        va, vb = idx[ei], idx[(ei + 1) % 3]
        A, B = wpos(w, va), wpos(w, vb)
        k = context.scene.bbft_studs_per_bu

        # ---- (1) interior angles of this triangle at both ends of the selected beam
        r3 = [v for v in idx if v not in (va, vb)][0]
        length_bu = (B - A).length
        level = abs(B.z - A.z) < 1e-3 * length_bu + 1e-5
        corners = []
        for end, other in ((va, vb), (vb, va)):
            d_sel = wrel(w, other) - wrel(w, end)
            d_x = wrel(w, r3) - wrel(w, end)
            if d_sel.length < 1e-9 or d_x.length < 1e-9:
                continue
            V = wpos(w, end)
            corners.append({"v": V, "a": d_sel, "b": d_x, "ring": 0,
                            "ang": angle_between(d_sel, d_x)})
        # Angle 1 = lower end, Angle 2 = higher end (level beam: smaller X first)
        corners.sort(key=lambda c: (c["v"].x, c["v"].y) if level else (c["v"].z,))

        folds, note = [], None
        sv, tv = sorted((va, vb))
        base = plate_frame(w, idx, sv, tv)
        if b2 is not None:                                  # picked by hand: measured whatever the gap
            fold, note = pair_measure(context, b, b2)
            if fold:
                folds.append(fold)
        for oi, t in enumerate(tri_list):                   # one beam: neighbours on the very same edge
            if b2 is not None or oi == ti or va not in t or vb not in t or base is None:
                continue
            nb = plate_frame(w, list(t), sv, tv)
            if nb is None:
                continue
            u1, f1 = base
            u2 = nb[0]
            # 0 = the neighbour continues the selected beam flat; + = bends toward its face side (up)
            phi = degrees(atan2(u2.dot(f1), u2.dot(-u1)))
            phi = round(phi, _dec()) + 0.0
            if phi == 0:
                txt = nd(0) + "\u00b0 (flat)"
            else:
                txt = "%s\u00b0 %s" % (nd(abs(phi)), "up" if phi > 0 else "down")
            e2 = [j for j in range(3) if {t[j], t[(j + 1) % 3]} == {va, vb}][0]
            folds.append({"m": (A + B) * 0.5, "base": -u1, "dir": u2, "txt": txt, "u1": u1, "f1": f1,
                          "phi": phi, "tag": "Beam_%d_%d" % (oi, e2)})   # name of that beam object
        return {"beam": b, "A": A, "B": B, "mid": (A + B) * 0.5,
                "b1name": b.name, "b2name": b2.name if b2 else None, "note": note,
                "length": (B - A).length * k, "corners": corners, "folds": folds,
                "rot": rotation_values(w, idx, ei)}
    except Exception:
        return None


# ----------------------------------------------------------------- viewport preview
YELLOW = (1.0, 0.85, 0.1, 1.0)
CYAN = (0.2, 0.85, 1.0, 1.0)
GREEN = (0.3, 1.0, 0.3, 1.0)
HEAD_PX = 10          # every arrow head is this many pixels long when you zoom in / are near
HEAD_MAX = 0.04       # ...but never longer than this fraction of the beam: zoom out further and it shrinks
WHITE = (1.0, 1.0, 1.0, 1.0)
ORANGE = (1.0, 0.5, 0.1, 1.0)
PINK = (1.0, 0.3, 0.8, 1.0)
RED = (1.0, 0.25, 0.25, 1.0)


def arc_points(V, a, b, r, steps=20):
    a = a.normalized()
    b = b.normalized()
    th = a.angle(b)
    if th < 1e-4:
        return []
    if th > pi - 1e-4:                                     # straight line: draw a half circle
        perp = a.cross(Vector((0.0, 0.0, 1.0)))
        if perp.length < 1e-6:
            perp = a.cross(Vector((1.0, 0.0, 0.0)))
        perp.normalize()
        return [V + (a * cos(pi * t / steps) + perp * sin(pi * t / steps)) * r
                for t in range(steps + 1)]
    s = sin(th)
    return [V + (a * sin((1 - t / steps) * th) + b * sin(t / steps * th)) * (r / s)
            for t in range(steps + 1)]


def bisector(a, b):
    m = a.normalized() + b.normalized()
    if m.length < 1e-6:
        m = a.cross(Vector((0.0, 0.0, 1.0)))
        if m.length < 1e-6:
            m = a.cross(Vector((1.0, 0.0, 0.0)))
    return m.normalized()


def build_glyphs(info, head_len=None):
    """Angle symbols like a protractor sketch: two rays from the corner + an arc + the degrees."""
    segs, labels = [], []
    segs.append((GREEN, 4.0, [info["A"], info["B"]]))
    labels.append((info["mid"], nd(info["length"]), GREEN, 16))

    for c in info["corners"]:
        V, a, b = c["v"], c["a"], c["b"]
        ray = 0.6 * min(a.length, b.length)
        r = min(ray * (0.35 + 0.12 * c["ring"]), ray * 0.9)
        segs.append((YELLOW, 2.0, [V, V + a.normalized() * ray]))
        segs.append((YELLOW, 2.0, [V, V + b.normalized() * ray]))
        pts = arc_points(V, a, b, r)
        if pts:
            segs.append((YELLOW, 2.0, pts))
        labels.append((V + bisector(a, b) * r * 1.45, nd(c["ang"]) + "\u00b0", YELLOW, 0))

    for f in info["folds"]:
        M = f["m"]
        L1 = (info["B"] - info["A"]).length
        ray = 0.35 * L1
        r = ray * 0.6
        fallback = 0.025 * L1

        def head(P):                                        # ONE size for every arrow head
            size = head_len(P) if head_len else None
            return min(size, HEAD_MAX * L1) if size else fallback
        segs.append((WHITE, 2.0, [M, M + f["base"].normalized() * ray]))
        segs.append((CYAN, 2.0, [M, M + f["dir"].normalized() * ray]))
        pts = arc_points(M, f["base"], f["dir"], r)
        if pts:
            segs.append((CYAN, 2.0, pts))
            # the arc ends in a small arrow head: the way beam 2 bends away from the flat line
            tang = pts[-1] - pts[-2]
            if tang.length > 1e-9 and "u1" in f and "f1" in f:
                tang.normalize()
                wing = f["u1"].cross(f["f1"]).cross(tang)    # in the picture plane, across the arc
                h = head(pts[-1])
                segs.append((CYAN, 2.0, [pts[-1] - tang * h + wing * (h * 0.5), pts[-1],
                                         pts[-1] - tang * h - wing * (h * 0.5)]))
        labels.append((M + bisector(f["base"], f["dir"]) * r * 1.5,
                       ("! " if f.get("warnings") else "") + nd(abs(f["phi"])) + "\u00b0", CYAN, 0))
        if f.get("par", 0.0) > 1.0:                         # not parallel: show how beam 2 leans
            segs.append((RED, 2.0, [f["A2"], f["B2"]]))
        if f.get("fwd_bu") is not None:
            # offset of beam 2 drawn on beam 1 along ITS axes: forward/back (orange), up/down (pink);
            # the arrow shows the direction, so the label is only the number
            P = f["p1"]
            for amount, axis, wing, color, shown, dy in (
                    (f["fwd_bu"], f["u1"], f["f1"], ORANGE, f["fwd"], -16),
                    (f["up_bu"], f["f1"], f["u1"], PINK, f["up"], 16)):
                if abs(amount) < 1e-4:
                    continue
                Q = P + axis * amount
                h = head(Q)
                tip = axis * (1.0 if amount > 0 else -1.0)
                segs.append((color, 3.0, [P, Q]))
                segs.append((color, 3.0, [Q - tip * h + wing * (h * 0.5), Q, Q - tip * h - wing * (h * 0.5)]))
                labels.append(((P + Q) * 0.5, nd(abs(shown)), color, dy))
                P = Q
    return segs, labels


def _shader():
    for name in ('UNIFORM_COLOR', '3D_UNIFORM_COLOR'):     # name differs between Blender versions
        try:
            return gpu.shader.from_builtin(name)
        except Exception:
            pass
    return None


_labels = []
_handles = []


def head_length_fn(ctx):
    """World length that looks HEAD_PX pixels long at a given point, for the current view and zoom."""
    region, rv3d = ctx.region, ctx.region_data
    if region is None or rv3d is None:
        return None
    right = rv3d.view_matrix.inverted().to_3x3().col[0]      # the screen's right direction in space

    def world_len(P):
        p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, P)
        p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, P + right)
        if p0 is None or p1 is None:
            return None
        per_unit = (p1 - p0).length                          # pixels per world unit right here
        return HEAD_PX / per_unit if per_unit > 1e-9 else None
    return world_len


def draw_view():
    global _labels
    _labels = []
    ctx = bpy.context
    if not getattr(ctx.scene, "bbft_overlay", False):
        return
    info = analyze(ctx)
    if not info:
        return
    try:
        segs, _labels = build_glyphs(info, head_length_fn(ctx))
    except Exception:                                       # one bad part must not hide everything
        traceback.print_exc()
        segs, _labels = build_glyphs(dict(info, folds=[]), head_length_fn(ctx))
    shader = _shader()
    if shader is None:
        return
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    shader.bind()
    for color, width, pts in segs:
        gpu.state.line_width_set(width)
        shader.uniform_float("color", color)
        batch_for_shader(shader, 'LINE_STRIP', {"pos": [tuple(p) for p in pts]}).draw(shader)
    gpu.state.line_width_set(1.0)
    gpu.state.blend_set('NONE')


def draw_pixel():
    ctx = bpy.context
    rv3d = ctx.region_data
    if rv3d is None or not _labels:
        return
    try:
        blf.size(0, 16)
    except TypeError:
        blf.size(0, 16, 72)
    try:
        blf.enable(0, blf.SHADOW)
        blf.shadow(0, 3, 0.0, 0.0, 0.0, 1.0)
        blf.shadow_offset(0, 1, -1)
    except Exception:
        pass
    for pos3d, text, color, dy in _labels:
        p = view3d_utils.location_3d_to_region_2d(ctx.region, rv3d, pos3d)
        if p is None:
            continue
        wd, _h = blf.dimensions(0, text)
        blf.color(0, *color)
        blf.position(0, p.x - wd * 0.5, p.y + dy, 0)
        blf.draw(0, text)


# ----------------------------------------------------------------- operators / UI
class BBFT_OT_generate(bpy.types.Operator):
    bl_idname = "bbft.generate"
    bl_label = "Generate Beams on Wireframe"
    bl_description = ("Build beams inside every triangle of the active mesh "
                      "(3 connected edges; polygon faces are cut into triangles if the option is on)")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and o.mode == 'OBJECT'

    def execute(self, context):
        wire = context.active_object
        tris, real = collect_triangles(wire.data, context.scene.bbft_split_faces)
        if not tris:
            self.report({'ERROR'}, "No triangle found (3 connected edges, or faces to split)")
            return {'CANCELLED'}
        clear_beams(wire)
        wire["bbft_tris"] = [i for t in tris for i in t]
        cols = wire.users_collection or [context.collection]
        first = None
        for ti, ei in beam_slots(tris, real):               # cut lines get no beam
            name = "Beam_%d_%d" % (ti, ei)
            beam = bpy.data.objects.new(name, bpy.data.meshes.new(name))
            beam["bbft_tri"] = ti
            beam["bbft_edge"] = ei
            for c in cols:
                c.objects.link(beam)
            beam.parent = wire
            if first is None:
                first = beam
        wire.bbft.generated = True
        rebuild(wire)
        # hide the original model so only the beams are visible
        wire.select_set(False)
        wire.hide_set(True)
        # keep a beam active so the panel (thickness) stays available
        context.view_layer.objects.active = first
        return {'FINISHED'}


class BBFT_OT_update(bpy.types.Operator):
    bl_idname = "bbft.update"
    bl_label = "Update Beams"
    bl_description = "Rebuild beams after you moved the wireframe vertices"

    def execute(self, context):
        wire = find_wire(context)
        if wire:
            rebuild(wire)
        return {'FINISHED'}


class BBFT_OT_remove(bpy.types.Operator):
    bl_idname = "bbft.remove"
    bl_label = "Remove Beams"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        wire = find_wire(context)
        if wire:
            clear_beams(wire)
            wire.bbft.generated = False
            if "bbft_tris" in wire.keys():
                del wire["bbft_tris"]
            wire.hide_set(False)   # bring the original wireframe back
            context.view_layer.objects.active = wire
            wire.select_set(True)
        return {'FINISHED'}


class BBFT_OT_copy(bpy.types.Operator):
    bl_idname = "bbft.copy"
    bl_label = "Copy"
    bl_description = "Copy this number to the clipboard"

    text: StringProperty()

    def execute(self, context):
        context.window_manager.clipboard = self.text
        self.report({'INFO'}, "Copied " + self.text)
        return {'FINISHED'}


def value_row(layout, label, shown, copy_text=None):
    row = layout.row(align=True)
    row.label(text="%s: %s" % (label, shown))
    if copy_text is not None:
        row.operator("bbft.copy", text="", icon='COPYDOWN').text = copy_text


class BBFT_PT_panel(bpy.types.Panel):
    bl_label = "Beam Guide"
    bl_idname = "BBFT_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Beam Guide"

    def draw(self, context):
        lay = self.layout
        lay.operator("bbft.generate", icon='MOD_WIREFRAME')
        lay.prop(context.scene, "bbft_split_faces")

        wire = find_wire(context)
        if wire:
            lay.prop(wire.bbft, "thickness")
            row = lay.row(align=True)
            row.operator("bbft.update", icon='FILE_REFRESH')
            row.operator("bbft.remove", icon='X', text="")

        lay.prop(context.scene, "bbft_studs_per_bu")
        lay.prop(context.scene, "bbft_decimals", expand=True)
        lay.prop(context.scene, "bbft_overlay", text="Show angles in viewport")

        info = analyze(context)

        # ---- 1) selected beam
        box = lay.box()
        box.label(text="1 | Selected beam", icon='INFO')
        if not info:
            box.label(text="Click a beam")
        else:
            if info["b2name"]:
                box.label(text="Beam 1 (base): %s" % info["b1name"])
                box.label(text="Beam 2: %s" % info["b2name"])
            if info["note"]:
                box.label(text=info["note"], icon='ERROR')
            if info["folds"]:
                for f in info["folds"]:
                    for wmsg in f.get("warnings", []):        # not parallel comes first
                        box.label(text=wmsg, icon='ERROR')
                    c = nd(f["phi"])                          # + = up, - = down
                    if f.get("theta") is not None:            # two beams picked by hand
                        value_row(box, "Angle of the rays (1 to 2)", nd(f["theta"]) + "\u00b0",
                                  nd(f["theta"]))
                    name = "Slope (base on beam)"
                    if len(info["folds"]) > 1:                # several neighbours: say which one
                        name += " " + f["tag"]
                    value_row(box, name, ("! " if f.get("warnings") else "") + f["txt"], c)
                    if f.get("fwd") is not None:              # where beam 2 sits, along beam 1's axes
                        value_row(box, "  Beam 2 forward/back",
                                  "%s %s" % ("forward" if f["fwd"] >= 0 else "back", nd(abs(f["fwd"]))),
                                  nd(f["fwd"]))
                        value_row(box, "  Beam 2 up/down",
                                  "%s %s" % ("up" if f["up"] >= 0 else "down", nd(abs(f["up"]))),
                                  nd(f["up"]))
            else:
                box.label(text="Slope (base on beam): -" if info["b2name"] else
                          "Slope (base on beam): -   (Shift+click a 2nd beam)")
            for n, c in enumerate(info["corners"][:2], 1):
                value_row(box, "Angle %d" % n, nd(c["ang"]) + "\u00b0", nd(c["ang"]))
            value_row(box, "Length", nd(info["length"]), nd(info["length"]))

        # ---- 2) rotation
        box = lay.box()
        box.label(text="2 | Rotation (Z, then Y, then X)", icon='ORIENTATION_GIMBAL')
        if info and info["rot"]:
            top, s1, s2 = info["rot"]
            value_row(box, "Top Angle (Z)", nd(top) + "\u00b0", nd(top))
            value_row(box, "Slope 1 (Y)", nd(s1) + "\u00b0", nd(s1))
            value_row(box, "Slope 2 (X)", nd(s2) + "\u00b0", nd(s2))
        else:
            box.label(text="-")


def _studs_update(self, context):
    for o in self.objects:
        if o.type == 'MESH' and o.bbft.generated:
            rebuild(o)


classes = (BBFTProps, BBFT_OT_generate, BBFT_OT_update, BBFT_OT_remove, BBFT_OT_copy,
           BBFT_PT_panel)


def _redraw_views(self, context):
    """The numbers drawn in the 3D view must follow the new setting at once."""
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.bbft = PointerProperty(type=BBFTProps)
    bpy.types.Scene.bbft_overlay = BoolProperty(name="Overlay", default=True)
    bpy.types.Scene.bbft_split_faces = BoolProperty(
        name="Split polygons into triangles", default=True,
        description="Faces with 4 or more sides are cut into triangles before the beams are built. "
                    "The cut lines get no beam, only the real edges do")
    bpy.types.Scene.bbft_decimals = EnumProperty(
        name="Decimals", default='2', update=_redraw_views,
        items=[('2', "2 decimals", "0.01"), ('3', "3 decimals", "0.001")],
        description="How many decimals every number shows and copies")
    bpy.types.Scene.bbft_studs_per_bu = FloatProperty(
        name="Studs per Blender Unit", default=1.0, min=0.0001, update=_studs_update,
        description="1.0 = 1 Blender unit is 1 Roblox stud")
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(draw_view, (), 'WINDOW', 'POST_VIEW'))
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(draw_pixel, (), 'WINDOW', 'POST_PIXEL'))


def unregister():
    for h in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
    _handles.clear()
    del bpy.types.Scene.bbft_overlay
    del bpy.types.Scene.bbft_studs_per_bu
    del bpy.types.Scene.bbft_decimals
    del bpy.types.Scene.bbft_split_faces
    del bpy.types.Object.bbft
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
