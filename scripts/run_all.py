"""Reproduce every number and figure in the report.

    python scripts/run_all.py            # full run, about 1-2 minutes
    python scripts/run_all.py --quick    # coarser grids, about 20 s

Figures go to figures/, numbers to results/results.json and the console.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from emlab import constants as C
from emlab import magnetostatics as M
from emlab import steering as S
from emlab import thermal as T
from emlab import conduction as K
from emlab.geometry import CoilPair, TipMagnet, Catheter, AblationSettings, seating_depth
from emlab.plotting import style, save, SERIES, MUTED

QUICK = "--quick" in sys.argv
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
R = {}                      # everything that ends up in the report
CELLS = 8 if QUICK else 12  # grid used for the M4 sweeps and M5


def head(t):
    print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)


def b_field_chunked(points, coil, n_seg=400, chunk=2000):
    out = np.zeros((len(points), 3))
    for i in range(0, len(points), chunk):
        out[i:i + chunk] = M.coil_pair_field(points[i:i + chunk], coil, n_seg)
    return out


# =========================================================================== M1
def milestone1():
    head("M1  navigation field")
    coil = CoilPair()
    b0 = M.coil_pair_field(np.zeros((1, 3)))[0]
    theory0 = (4 / 5) ** 1.5 * C.MU0 * coil.ampere_turns / coil.radius
    print(f"B at centre         {b0[2]*1e3:.3f} mT   theory {theory0*1e3:.3f} mT")

    # single loop centre check, mu0 I / 2a
    mid, vec = M.loop_segments(coil.radius, 0.0, 400)
    bl = M.biot_savart(np.zeros((1, 3)), mid, vec, 1.0)[0, 2]
    loop_err = abs(bl / (C.MU0 / (2 * coil.radius)) - 1)
    print(f"loop centre error   {loop_err:.2e}")

    z = np.linspace(-0.35, 0.35, 141)
    pts = np.stack([0 * z, 0 * z, z], 1)
    bn = M.coil_pair_field(pts)
    ba = M.on_axis_pair_bz(z)
    ax_err = np.max(np.abs(bn[:, 2] - ba) / np.abs(ba))
    trans = np.abs(bn[:, :2]).max()
    print(f"axis worst error    {ax_err:.2e}   transverse max {trans:.1e} T")

    seg = {}
    for n in [25, 50, 100, 200, 400, 800, 1600]:
        bnum = M.coil_pair_field(np.zeros((1, 3)), coil, n)[0, 2]
        seg[n] = abs(bnum / M.on_axis_pair_bz(0.0) - 1)
        print(f"  n_seg={n:5d}  centre error {seg[n]:.2e}")

    zz = np.linspace(-0.05, 0.05, 101)
    u_axis = M.uniformity(M.on_axis_pair_bz(zz))
    wv = M.working_volume_points(0.05, 7 if QUICK else 11)
    u_vol = M.uniformity(np.linalg.norm(M.coil_pair_field(wv), axis=1))
    print(f"uniformity on axis  {u_axis*100:.3f} %   over 3-D cube {u_vol*100:.3f} %")

    R["m1"] = dict(B0_mT=b0[2] * 1e3, B0_theory_mT=theory0 * 1e3, loop_centre_err=loop_err,
                   axis_err=ax_err, transverse_T=trans, seg_err={str(k): v for k, v in seg.items()},
                   uniformity_axis=u_axis, uniformity_cube=u_vol)

    # ---- figure: field map + axis profile
    n = 61 if QUICK else 101
    x = np.linspace(-0.5, 0.5, n)
    X, Z = np.meshgrid(x, x, indexing="ij")
    P = np.stack([X.ravel(), 0 * X.ravel(), Z.ravel()], 1)
    B = np.linalg.norm(b_field_chunked(P, coil, 200), axis=1).reshape(X.shape)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    cs = ax[0].pcolormesh(X * 1e3, Z * 1e3, np.clip(B, 0, 0.16) * 1e3, shading="auto", cmap="viridis")
    fig.colorbar(cs, ax=ax[0], label="|B| (mT, clipped at 160)")
    for zc in coil.centres:
        ax[0].plot([-coil.radius * 1e3, coil.radius * 1e3], [zc * 1e3] * 2, "wo", ms=5)
    ax[0].add_patch(plt.Rectangle((-50, -50), 100, 100, fill=False, ec="w", ls="--"))
    ax[0].set_aspect("equal")
    style(ax[0], "x (mm)", "z (mm)", "|B| in the x-z plane (white box: ±50 mm working volume)")
    ax[0].grid(False)
    single = M.on_axis_loop_bz(z, coil.radius, coil.ampere_turns * 2)
    ax[1].plot(z * 1e3, ba * 1e3, color=SERIES[0], label="Helmholtz pair, Eq. (5.34)")
    ax[1].plot(z[::5] * 1e3, bn[::5, 2] * 1e3, "o", ms=4, color=SERIES[1], label="Biot–Savart, 400 segments")
    ax[1].plot(z * 1e3, single * 1e3, color=MUTED, ls="--", label="single coil, same total NI")
    ax[1].axvspan(-50, 50, color=SERIES[2], alpha=0.12, label="working volume")
    ax[1].legend(fontsize=8)
    style(ax[1], "z (mm)", "Bz on axis (mT)", "On-axis profile")
    save(fig, os.path.join(FIG, "m1_field.png"))

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ks = np.array(list(seg.keys())); vs = np.array(list(seg.values()))
    ax.loglog(ks, vs, "o-", color=SERIES[0], label="computed")
    ax.loglog(ks, vs[0] * (ks[0] / ks) ** 2, "--", color=MUTED, label="slope −2")
    ax.legend(fontsize=8)
    style(ax, "segments per coil", "relative error at centre", "Segment convergence")
    save(fig, os.path.join(FIG, "m1_segments.png"))


# =========================================================================== M2
def milestone2():
    head("M2  steering")
    mag = TipMagnet(); cath = Catheter()
    m = mag.moment_magnitude
    print(f"moment              {m*1e3:.2f} mA m^2")
    b0 = M.coil_pair_field(np.zeros((1, 3)))[0, 2]
    mid, vec, I = S.equivalent_loop(mag, tilt=np.radians(35))
    Bu = np.array([0, 0, b0])
    f = S.force_on_loop(mid, vec, I, Bu)
    t_loop = S.torque_on_loop(mid, vec, I, Bu)
    t_dip = np.cross(S.moment_vector(mag, (np.sin(np.radians(35)), 0, np.cos(np.radians(35)))), Bu)
    t_err = np.linalg.norm(t_loop - t_dip) / np.linalg.norm(t_dip)
    print(f"|F| uniform field   {np.linalg.norm(f):.1e} N")
    print(f"torque loop vs mxB  {t_err:.2e}")

    # force in the real (slightly non-uniform) coil field, at an off-centre point
    off = np.array([0.02, 0.0, 0.03])
    f_real = S.force_on_loop(mid + off, vec, I, lambda p: M.coil_pair_field(p))
    print(f"|F| real field at (20,0,30) mm  {np.linalg.norm(f_real)*1e6:.2f} uN")

    fields = [0.040, 0.080, 0.160]
    cmd = np.radians(np.linspace(0, 90, 46))
    table = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, B in enumerate(fields):
        th = np.array([S.equilibrium_tilt(c, B, cath) for c in cmd])
        ax[0].plot(np.degrees(cmd), np.degrees(th), color=SERIES[i], label=f"{B*1e3:.0f} mT")
        table[B] = {d: float(np.degrees(S.equilibrium_tilt(np.radians(d), B, cath))) for d in (30, 45, 60, 75, 90)}
        print(f"  B={B*1e3:4.0f} mT  reached at 30/45/60/75/90 deg: " +
              ", ".join(f"{v:.1f}" for v in table[B].values()))
    ax[0].plot([0, 90], [0, 90], ":", color=MUTED, label="perfect tracking")
    ax[0].legend(fontsize=8)
    style(ax[0], "commanded angle (deg)", "achieved angle (deg)", "Commanded vs achieved tilt")

    th = np.radians(np.linspace(0, 70, 300))
    c60 = np.radians(60)
    ax[1].plot(np.degrees(th), cath.shaft_stiffness * th * 1e3, color="k", label="shaft  kθ")
    for i, B in enumerate(fields):
        ax[1].plot(np.degrees(th), m * B * np.sin(c60 - th) * 1e3, color=SERIES[i], label=f"m|B| sin(60°−θ), {B*1e3:.0f} mT")
        te = S.equilibrium_tilt(c60, B, cath)
        ax[1].plot(np.degrees(te), cath.shaft_stiffness * te * 1e3, "o", color=SERIES[i])
    ax[1].set_ylim(0, 1.6)
    ax[1].legend(fontsize=8)
    style(ax[1], "tip angle θ (deg)", "torque (mN·m)", "Torque balance for a 60° command")
    save(fig, os.path.join(FIG, "m2_steering.png"))

    # design fix: what m|B| keeps the error at a 60 deg command below 10 deg?
    target_err = np.radians(10.0)
    th_t = c60 - target_err
    mB_req = cath.shaft_stiffness * th_t / np.sin(target_err)
    B_req = mB_req / m
    vol_factor = mB_req / (m * b0)
    k_req = m * b0 * np.sin(target_err) / th_t
    print(f"for <=10 deg error at 60 deg: m|B| >= {mB_req*1e3:.2f} mN m")
    print(f"  -> field alone   {B_req*1e3:.0f} mT  (x{B_req/b0:.1f})")
    print(f"  -> magnet volume x{vol_factor:.1f} at 79.6 mT")
    print(f"  -> shaft stiffness <= {k_req*1e3:.3f} mN m/rad (x1/{cath.shaft_stiffness/k_req:.1f})")
    R["m2"] = dict(moment_mAm2=m * 1e3, force_uniform_N=float(np.linalg.norm(f)), torque_err=t_err,
                   force_real_uN=float(np.linalg.norm(f_real) * 1e6),
                   reached={f"{k*1e3:.0f}mT": v for k, v in table.items()},
                   reached_60_at_b0=float(np.degrees(S.equilibrium_tilt(c60, b0, cath))),
                   mB_baseline_mNm=m * b0 * 1e3, mB_req_mNm=mB_req * 1e3, B_req_mT=B_req * 1e3,
                   vol_factor=vol_factor, k_req=k_req)


# =========================================================================== M3
def milestone3():
    head("M3  coil budget")
    coil = CoilPair()
    Rc = T.coil_resistance(coil); P = T.coil_dissipation(coil)
    J = T.current_density(coil); F = T.force_between_coils(coil)
    A = T.convective_area(coil); dT = T.temperature_rise(coil)
    wrong = coil.ampere_turns ** 2 * Rc
    print(f"R per coil          {Rc*1e3:.2f} mOhm  wire {coil.wire_length:.0f} m")
    print(f"P per coil          {P:.0f} W   (N*I mistake would give {wrong/1e6:.1f} MW)")
    print(f"J                   {J/1e6:.2f} A/mm^2")
    print(f"force between coils {F:.0f} N")
    print(f"convective area     {A:.3f} m^2   dT = {dT:.0f} K at h = {C.H_FREE_CONVECTION}")
    ex = T.wire_resistance(50, np.pi * 0.02 ** 2)
    print(f"Exercise 4-14       {ex:.2e} Ohm")

    # cooling requirement for a 40 K rise
    h_req = P / (A * 40.0)
    print(f"h needed for dT<=40 K   {h_req:.0f} W/m^2K")

    # force check against parallel wires (coil separation << radius? no -> compare)
    Fpar = T.force_per_length_parallel_wires(coil.ampere_turns, coil.ampere_turns, coil.separation) * 2 * np.pi * coil.radius
    print(f"parallel-wire estimate x 2 pi a  {Fpar:.0f} N  (upper bound, d = a is not << a)")

    # gauge trade study at fixed ampere-turns (same field): P = (NI)^2 * rho * 2 pi a / (N * A_wire) ...
    # fixed winding envelope: N * A_wire = const = N0*A0, so changing gauge trades N for I.
    env = coil.turns * coil.wire_area
    areas = np.logspace(np.log10(2e-6), np.log10(1e-3), 60)
    Ps, Js, Is, Ns = [], [], [], []
    for a_w in areas:
        N = env / a_w
        I = coil.ampere_turns / N
        cp = CoilPair(turns=N, current=I, wire_area=a_w)
        Ps.append(T.coil_dissipation(cp)); Js.append(T.current_density(cp)); Is.append(I); Ns.append(N)
    Ps, Js = np.array(Ps), np.array(Js)
    # also fixed N (thicker wire = bigger bundle)
    Pn = np.array([T.coil_dissipation(CoilPair(wire_area=a_w)) for a_w in areas])
    Jn = np.array([T.current_density(CoilPair(wire_area=a_w)) for a_w in areas])
    a_4 = coil.current / 4e6
    print(f"fixed N=155: J<=4 A/mm^2 needs A >= {a_4*1e6:.0f} mm^2; P at 4 A/mm^2 = {T.coil_dissipation(CoilPair(wire_area=a_4)):.0f} W")

    gauge = {}
    for a_mm2 in [25, 50, 100, 162, 250, 400]:
        cp = CoilPair(wire_area=a_mm2 * 1e-6)
        gauge[a_mm2] = dict(P=T.coil_dissipation(cp), J=T.current_density(cp) / 1e6, dT=T.temperature_rise(cp))
        print(f"  A={a_mm2:4d} mm^2  P={gauge[a_mm2]['P']:7.0f} W  J={gauge[a_mm2]['J']:.2f} A/mm^2  dT={gauge[a_mm2]['dT']:.0f} K")

    Is_ = np.linspace(0, 400, 41)
    Fs = np.array([T.force_between_coils(CoilPair(current=i), 360) for i in Is_])
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].loglog(areas * 1e6, Pn, color=SERIES[0], label="N = 155 fixed, I = 200 A")
    ax[0].loglog(areas * 1e6, Ps, color=SERIES[1], ls="--", label="fixed copper envelope (N·A const)")
    ax[0].axvline(coil.wire_area * 1e6, color=MUTED, ls=":", label="baseline 162 mm²")
    ax[0].legend(fontsize=8)
    style(ax[0], "conductor cross-section (mm²)", "P per coil (W)", "Dissipation vs wire size, same field")
    ax[1].loglog(areas * 1e6, Jn / 1e6, color=SERIES[0])
    ax[1].axhline(4, color=SERIES[1], ls="--", label="4 A/mm² forced-cooling limit")
    ax[1].axvline(coil.wire_area * 1e6, color=MUTED, ls=":")
    ax[1].legend(fontsize=8)
    style(ax[1], "conductor cross-section (mm²)", "J (A/mm²)", "Current density, N = 155, I = 200 A")
    ax[2].plot(Is_, Fs, "o", ms=4, color=SERIES[0], label="loop integral")
    ax[2].plot(Is_, F * (Is_ / coil.current) ** 2, color=SERIES[1], label="690 N × (I/200 A)²")
    ax[2].legend(fontsize=8)
    style(ax[2], "per-turn current I (A)", "attractive force (N)", "Force between coils")
    save(fig, os.path.join(FIG, "m3_budget.png"))
    R["m3"] = dict(R_mohm=Rc * 1e3, wire_length=coil.wire_length, P=P, P_wrong_MW=wrong / 1e6, J=J / 1e6,
                   F=F, A_conv=A, dT=dT, ex414=ex, h_req=h_req, Fpar=Fpar,
                   env_P_const=float(Ps.std() / Ps.mean()), gauge={str(k): v for k, v in gauge.items()},
                   a_min_4A=a_4 * 1e6)


# =========================================================================== M4
def solve_depth(depth, cells=CELLS, **kw):
    s = AblationSettings(depth=depth, cells_per_tip_radius=cells, **kw)
    r = K.solve(s)
    return s, r


def milestone4():
    head("M4  conduction in tissue")
    a = C.ELECTRODE_RADIUS
    s, r = solve_depth(a)
    Ra = K.analytic_resistance(s)
    split_th = s.sigma_myocardium / (s.sigma_myocardium + s.sigma_blood)
    print(f"Z hemisphere        {r['impedance']:.2f} Ohm  analytic {Ra:.2f}  err {r['impedance']/Ra-1:+.2%}")
    print(f"power split myo     {r['fraction_myocardium']:.4f}  theory {split_th:.4f}")
    print(f"I = {r['current']*1e3:.0f} mA   P = {r['power']:.2f} W at {s.voltage} V")
    print(f"lesion              {r['lesion_volume']*1e9:.0f} mm^3")
    print(f"network vs cell power check {abs(r['power']/K.total_power(r['v'], r['sigma'], r['grid'])-1):.1e}")

    # sphere in blood only, non-straddling analytic, as an extra check
    s_b = AblationSettings(depth=a, cells_per_tip_radius=CELLS, sigma_myocardium=C.SIGMA_BLOOD)
    r_b = K.solve(s_b)
    Rb = K.analytic_resistance(s_b, straddling=False)
    print(f"uniform blood sphere Z {r_b['impedance']:.2f}  analytic {Rb:.2f}  err {r_b['impedance']/Rb-1:+.2%}")

    # --- refinement
    ns = [6, 8, 12, 16, 24] if QUICK else [6, 8, 12, 16, 24, 32]
    ref = []
    for n in ns:
        t = time.time()
        _, rr = solve_depth(a, n)
        ref.append((n, rr["impedance"], rr["fraction_myocardium"], rr["lesion_volume"] * 1e9))
        print(f"  cells={n:3d}  Z={rr['impedance']:.3f}  err={rr['impedance']/Ra-1:+.4f}  "
              f"lesion={rr['lesion_volume']*1e9:.1f} mm^3  ({time.time()-t:.1f}s)")
    ref = np.array(ref)
    h = 1.0 / ref[:, 0]
    pz = np.polyfit(h, ref[:, 1], 1); pl = np.polyfit(h, ref[:, 3], 1)
    slope = np.polyfit(np.log(h), np.log(np.abs(ref[:, 1] / Ra - 1)), 1)[0]
    i12 = list(ref[:, 0]).index(12)
    lesion_err = abs(ref[i12, 3] / pl[1] - 1)
    print(f"extrapolated Z(h->0) {pz[1]:.2f} Ohm (analytic {Ra:.2f}),  observed order {slope:.2f}")
    print(f"extrapolated lesion {pl[1]:.0f} mm^3;  12-cell lesion is {lesion_err:.1%} low")

    # --- depth sweep
    depths = np.linspace(0, 2 * a, 9)
    sweep = []
    for d in depths:
        _, rr = solve_depth(d)
        sweep.append((d * 1e3, rr["impedance"], rr["fraction_myocardium"], rr["lesion_volume"] * 1e9))
        print(f"  depth={d*1e3:.2f} mm  Z={rr['impedance']:.2f}  myo={rr['fraction_myocardium']:.3f}  "
              f"lesion={rr['lesion_volume']*1e9:.0f}")
    sweep = np.array(sweep)
    # limits: all blood / all myocardium full sphere
    Z_blood = (1 / a - 1 / s.domain_radius) / (4 * np.pi * s.sigma_blood)
    Z_myo = (1 / a - 1 / s.domain_radius) / (4 * np.pi * s.sigma_myocardium)
    print(f"bounding limits: full sphere in blood {Z_blood:.1f}, in myocardium {Z_myo:.1f} Ohm")

    # --- harmonic vs arithmetic
    hm = K.harmonic_mean
    comp = {}
    for d in (0.5e-3, a, 3e-3):
        out = []
        for f in (hm, lambda x, y: 0.5 * (x + y)):
            K.harmonic_mean = f
            _, rr = solve_depth(d)
            out.append((rr["impedance"], rr["fraction_myocardium"], rr["lesion_volume"] * 1e9))
        K.harmonic_mean = hm
        comp[d * 1e3] = out
        print(f"  depth {d*1e3:.1f} mm  harmonic Z={out[0][0]:.3f}  arithmetic Z={out[1][0]:.3f}  "
              f"dZ={abs(out[1][0]/out[0][0]-1):.1e}")
    hi = {}
    for name, f in (("harmonic", hm), ("arithmetic", lambda x, y: 0.5 * (x + y))):
        K.harmonic_mean = f
        _, rr = solve_depth(1e-3, sigma_myocardium=0.054)
        hi[name] = (rr["impedance"], rr["fraction_myocardium"])
    K.harmonic_mean = hm
    print(f"  10x contrast: {hi}")

    # --- quasi-static check
    w = 2 * np.pi * 500e3
    ratios = {er: w * er * C.EPS0 / C.SIGMA_MYOCARDIUM for er in (2000, 4000)}
    print(f"omega eps / sigma at 500 kHz: {ratios}")

    R["m4"] = dict(Z=r["impedance"], Ra=Ra, Zerr=r["impedance"] / Ra - 1, split=r["fraction_myocardium"],
                   split_th=split_th, I_mA=r["current"] * 1e3, P=r["power"], lesion=r["lesion_volume"] * 1e9,
                   Zb=r_b["impedance"], Rb=Rb, refine=ref.tolist(), Z_extrap=pz[1], order=slope,
                   lesion_extrap=pl[1], lesion_err=lesion_err, sweep=sweep.tolist(),
                   Z_blood=Z_blood, Z_myo=Z_myo, mean_comp={str(k): v for k, v in comp.items()},
                   contrast10=hi, ratios={str(k): v for k, v in ratios.items()})

    # --- figures
    g = r["grid"]
    p = K.power_density(r["v"], r["sigma"], g, s)
    elec = K.electrode_mask(g, s)
    p = np.where(elec, np.nan, p)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    lim = 8e-3
    sel_r = g["r"] < lim; sel_z = np.abs(g["z"]) < lim
    Rr = g["R"][np.ix_(sel_r, sel_z)]; Zz = g["Z"][np.ix_(sel_r, sel_z)]
    pp = p[np.ix_(sel_r, sel_z)]
    for sign in (1, -1):
        cs = ax[0].pcolormesh(sign * Rr * 1e3, Zz * 1e3, np.log10(pp), shading="auto", cmap="inferno",
                              vmin=4, vmax=8.5)
        ax[0].contour(sign * Rr * 1e3, Zz * 1e3, pp, levels=[s.lesion_threshold], colors="c", linewidths=1.2)
    fig.colorbar(cs, ax=ax[0], label="log10 p (W/m³)")
    ax[0].axhline(0, color="w", lw=0.8, ls="--")
    ax[0].text(-7.5, 0.4, "blood", color="w", fontsize=9); ax[0].text(-7.5, -1.0, "myocardium", color="w", fontsize=9)
    ax[0].set_aspect("equal")
    style(ax[0], "r (mm)", "z (mm)", "Power density, hemisphere contact\n(cyan: 1.2 MW/m³ lesion contour)")
    ax[0].grid(False)
    ax[1].plot(sweep[:, 0], sweep[:, 1], "o-", color=SERIES[0])
    ax[1].axhline(Z_blood, color=MUTED, ls=":", lw=1); ax[1].axhline(Z_myo, color=MUTED, ls=":", lw=1)
    style(ax[1], "insertion depth (mm)", "impedance (Ω)", "Impedance rises as the tip seats")
    ax2 = ax[2]
    ax2.plot(sweep[:, 0], 100 * sweep[:, 2], "o-", color=SERIES[1], label="power to myocardium (%)")
    ax2b = ax2.twinx()
    ax2b.plot(sweep[:, 0], sweep[:, 3], "s-", color=SERIES[2], label="lesion volume (mm³)")
    ax2b.set_ylabel("lesion volume (mm³)", color=SERIES[2])
    style(ax2, "insertion depth (mm)", "power to myocardium (%)", "Power split and lesion proxy")
    ax2.legend(loc="upper left", fontsize=8); ax2b.legend(loc="lower right", fontsize=8)
    fig.subplots_adjust(wspace=0.5)
    save(fig, os.path.join(FIG, "m4_conduction.png"))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(h, np.abs(ref[:, 1] / Ra - 1) * 100, "o-", color=SERIES[0], label="computed")
    ax[0].loglog(h, np.abs(ref[0, 1] / Ra - 1) * 100 * h / h[0], "--", color=MUTED, label="first order (∝ h)")
    ax[0].legend(fontsize=8)
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    for axis in (ax[0].xaxis, ax[0].yaxis):
        axis.set_major_formatter(ScalarFormatter()); axis.set_minor_formatter(NullFormatter())
    ax[0].set_yticks([1, 2, 4, 8]); ax[0].set_xticks([0.03, 0.05, 0.1, 0.17])
    style(ax[0], "h / a  (cell size / tip radius)", "|Z − Z_analytic| / Z_analytic (%)", "Impedance error vs grid")
    hh = np.linspace(0, h.max(), 50)
    ax[1].plot(h, ref[:, 3], "o", color=SERIES[2], label="computed")
    ax[1].plot(hh, np.polyval(pl, hh), "--", color=MUTED, label=f"linear fit, h→0: {pl[1]:.0f} mm³")
    ax[1].legend(fontsize=8)
    style(ax[1], "h / a", "lesion volume (mm³)", "Lesion volume vs grid")
    save(fig, os.path.join(FIG, "m4_refinement.png"))


# =========================================================================== M5
_cache = {}


def lesion_at_depth(d):
    key = round(d * 1e7)
    if key not in _cache:
        _, rr = solve_depth(d)
        _cache[key] = (rr["impedance"], rr["lesion_volume"] * 1e9)
    return _cache[key]


def chain(cmd_deg, B):
    err = S.angle_error(np.radians(cmd_deg), B, Catheter())
    d = float(seating_depth(err))
    Z, L = lesion_at_depth(d)
    return np.degrees(err), d * 1e3, Z, L


def coil_for_field(B):
    return CoilPair(current=C.COIL_CURRENT * B / M.on_axis_pair_bz(0.0))


def milestone5():
    head("M5  system")
    err_bar = max(R["m4"]["lesion_err"], 0.05)
    angles = np.arange(0, 91, 10)
    fields = [0.040, 0.080, 0.160]
    L0 = chain(0, 0.08)[3]
    V_min = 0.9 * L0
    steep = 60.0
    print(f"normal-incidence lesion {L0:.0f} mm^3; criterion V_min = 90% = {V_min:.0f} mm^3, "
          f"error bar {err_bar:.1%}, steepest command {steep:.0f} deg")
    curves = {}
    for B in fields:
        rows = [chain(a, B) for a in angles]
        curves[B] = rows
        print(f"  B={B*1e3:4.0f} mT  lesion 0/30/60/90 deg: "
              f"{rows[0][3]:.0f} / {rows[3][3]:.0f} / {rows[6][3]:.0f} / {rows[9][3]:.0f}")

    # minimum field such that the lower edge of the error bar stays above V_min at 60 deg
    def margin(B):
        return chain(steep, B)[3] * (1 - err_bar) - V_min
    Bs = np.array([0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.30, 0.40])
    marg = np.array([margin(b) for b in Bs])
    print("  margin vs field: " + ", ".join(f"{b*1e3:.0f}:{m:+.0f}" for b, m in zip(Bs, marg)))
    ok = np.where(marg >= 0)[0]
    if len(ok):
        j = ok[0]
        lo, hi = Bs[j - 1], Bs[j]
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if margin(mid) >= 0: hi = mid
            else: lo = mid
        B_rec = hi
    else:
        B_rec = float("nan")
    B_design = np.ceil(B_rec * 100) / 100   # round up to 10 mT
    rec = {}
    for B in sorted(set([0.040, 0.080, B_rec, B_design, 0.160])):
        cp = coil_for_field(B)
        e, d, Z, L = chain(steep, B)
        rec[B] = dict(I=cp.current, P=T.coil_dissipation(cp), Ptot=2 * T.coil_dissipation(cp),
                      F=T.force_between_coils(cp, 360), dT=T.temperature_rise(cp),
                      h40=T.coil_dissipation(cp) / (T.convective_area(cp) * 40), J=T.current_density(cp) / 1e6,
                      err=e, depth=d, Z=Z, L=L, L_lo=L * (1 - err_bar), L_hi=L * (1 + err_bar))
        r_ = rec[B]
        print(f"  B={B*1e3:6.1f} mT  I={r_['I']:.0f} A  P={r_['P']/1e3:.2f} kW/coil  F={r_['F']:.0f} N  "
              f"dT={r_['dT']:.0f} K  h40={r_['h40']:.0f}  J={r_['J']:.2f}  err60={r_['err']:.1f}  "
              f"depth={r_['depth']:.2f}  L={r_['L']:.0f} [{r_['L_lo']:.0f},{r_['L_hi']:.0f}]")
    print(f"minimum field {B_rec*1e3:.0f} mT -> design at {B_design*1e3:.0f} mT")

    # alternative: keep baseline coils, soften the shaft
    alt = {}
    for k in (1.0e-3, 0.5e-3, 0.3e-3):
        cath = Catheter(shaft_stiffness=k)
        e = S.angle_error(np.radians(steep), M.on_axis_pair_bz(0.0), cath)
        d = float(seating_depth(e)); _, L = lesion_at_depth(d)
        alt[k] = (np.degrees(e), d * 1e3, L)
        print(f"  baseline 79.6 mT, shaft k={k*1e3:.1f} mN m/rad: err={np.degrees(e):.1f} deg  L={L:.0f}")

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for i, B in enumerate(fields):
        rows = np.array(curves[B])
        ax[0].plot(angles, rows[:, 1], "o-", color=SERIES[i], label=f"{B*1e3:.0f} mT")
        ax[1].plot(angles, rows[:, 3], "o-", color=SERIES[i], label=f"{B*1e3:.0f} mT")
        ax[1].fill_between(angles, rows[:, 3] * (1 - err_bar), rows[:, 3] * (1 + err_bar), color=SERIES[i], alpha=0.12)
    ax[1].axhline(V_min, color="k", ls="--", lw=1, label=f"V_min = {V_min:.0f} mm³")
    ax[1].axvline(steep, color=MUTED, ls=":", lw=1)
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    style(ax[0], "commanded angle (deg)", "seating depth (mm)", "Seating depth")
    style(ax[1], "commanded angle (deg)", "lesion proxy volume (mm³)", f"Lesion volume (band: ±{err_bar:.1%} grid error)")
    save(fig, os.path.join(FIG, "m5_system.png"))

    R["m5"] = dict(err_bar=err_bar, L0=L0, V_min=V_min, steep=steep,
                   curves={f"{k*1e3:.0f}": v for k, v in curves.items()},
                   B_rec_mT=B_rec * 1e3, B_design_mT=B_design * 1e3,
                   rec={f"{k*1e3:.1f}": v for k, v in rec.items()},
                   alt={f"{k*1e3:.1f}": v for k, v in alt.items()})


if __name__ == "__main__":
    t0 = time.time()
    milestone1(); milestone2(); milestone3(); milestone4(); milestone5()
    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print(f"\nall done in {time.time()-t0:.0f} s; numbers in results/results.json")
