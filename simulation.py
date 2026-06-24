# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 19:51:45 2026

@author: 86139
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
利用 pyIGRF 真实地磁场和 Boris 算法模拟带电粒子在 SAA 与正常区的运动。
版本 v3：场线追踪理论、轻量二分搜索、无硬步数上限、优化时间估算与记录频率。
"""
import numpy as np
import matplotlib.pyplot as plt
import time as walltime
import csv
from pyIGRF import igrf_value

# ======================== 物理常量 ========================
C = 2.99792458e8
Q_PROTON   =  1.602176634e-19
Q_ELECTRON = -1.602176634e-19
M_PROTON   =  1.67262192369e-27
M_ELECTRON =  9.1093837015e-31
EV2J = 1.602176634e-19

# ======================== WGS84 椭球参数 ========================
WGS84_A  = 6378137.0
WGS84_F  = 1.0 / 298.257223563
WGS84_E2 = 2*WGS84_F - WGS84_F**2

# ======================== 模拟控制参数 ========================
STOP_ALT  = 100.0               # 大气边界高度 (km)
STUDY_ALT = 400.0               # 起始轨道高度 (km)
DATE      = 2020.0
N_CYCLES  = 50                  # 至少模拟的回旋周期数
STEPS_PER_CYCLE = 20            # 高能粒子每周期步数
MAX_SIM_TIME    = 4.0           # 绝对最大模拟时间 (s)，已足够
BISECT_ITER     = 12            # 二分搜索迭代次数

# 场线追踪步长与最大步数
FIELD_LINE_TRACE_STEP = 500.0   # m
MAX_FIELD_LINE_STEPS  = 5000

# ======================== 坐标转换 ========================
def lla2ecef(lat, lon, alt):
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    sin_phi = np.sin(phi)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_phi**2)
    x = (N + alt) * np.cos(phi) * np.cos(lam)
    y = (N + alt) * np.cos(phi) * np.sin(lam)
    z = (N * (1.0 - WGS84_E2) + alt) * np.sin(phi)
    return np.array([x, y, z])

def ecef2lla(x, y, z):
    lon = np.rad2deg(np.arctan2(y, x))
    p = np.sqrt(x*x + y*y)
    phi = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(10):
        sin_phi = np.sin(phi)
        N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_phi**2)
        h = p / np.cos(phi) - N
        phi = np.arctan2(z + N * WGS84_E2 * sin_phi, p)
    sin_phi = np.sin(phi)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_phi**2)
    h = p / np.cos(phi) - N
    return np.rad2deg(phi), lon, h

def enu_to_ecef_vector(v_north, v_east, v_down, lat, lon):
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    n = np.array([-np.sin(phi)*np.cos(lam), -np.sin(phi)*np.sin(lam), np.cos(phi)])
    e = np.array([-np.sin(lam), np.cos(lam), 0.0])
    d = np.array([-np.cos(phi)*np.cos(lam), -np.cos(phi)*np.sin(lam), -np.sin(phi)])
    return v_north * n + v_east * e + v_down * d

# ======================== Boris 推进器 ========================
def boris_velocity_update(v, B, q, m_rest, gamma, dt):
    m_eff = gamma * m_rest
    t_vec = (q * dt / (2.0 * m_eff)) * B
    v_prime = v + np.cross(v, t_vec)
    t2 = np.dot(t_vec, t_vec)
    s_vec = 2.0 * t_vec / (1.0 + t2)
    v_new = v + np.cross(v_prime, s_vec)
    return v_new

# ======================== 粒子参数与速度初始化 ========================
def particle_params(particle_type):
    if particle_type == 'proton':
        return Q_PROTON, M_PROTON
    elif particle_type == 'electron':
        return Q_ELECTRON, M_ELECTRON
    else:
        raise ValueError("particle_type must be 'proton' or 'electron'")

def kinetic_to_speed(kinetic_energy_eV, m_rest):
    Ek = kinetic_energy_eV * EV2J
    E0 = m_rest * C * C
    if kinetic_energy_eV >= 1e6:
        gamma = 1.0 + Ek / E0
        v = C * np.sqrt(1.0 - 1.0 / (gamma*gamma))
    else:
        gamma = 1.0
        v = np.sqrt(2.0 * Ek / m_rest)
    return v, gamma

def initial_velocity(v, pitch_angle_deg, B_ecef, pos_ecef):
    B_norm = np.linalg.norm(B_ecef)
    if B_norm < 1e-15:
        raise ValueError("磁场强度为零")
    b_hat = B_ecef / B_norm
    dir_earth = -pos_ecef / np.linalg.norm(pos_ecef)
    if np.dot(b_hat, dir_earth) < 0:
        b_hat = -b_hat
    if abs(b_hat[2]) < 0.999:
        e1 = np.cross(b_hat, np.array([0.0, 0.0, 1.0]))
    else:
        e1 = np.cross(b_hat, np.array([1.0, 0.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    pa_rad = np.deg2rad(pitch_angle_deg)
    v_vec = v * (np.cos(pa_rad) * b_hat + np.sin(pa_rad) * e1)
    return v_vec

# ======================== 场线追踪（真实镜比） ========================
def trace_field_line(lat0, lon0, alt0, stop_alt, date=DATE,
                     step=FIELD_LINE_TRACE_STEP, max_steps=MAX_FIELD_LINE_STEPS):
    D, I, H, X, Y, Z, F = igrf_value(lat0, lon0, alt0, date)
    B_ecef = enu_to_ecef_vector(X, Y, Z, lat0, lon0) * 1e-9
    pos = lla2ecef(lat0, lon0, alt0 * 1e3)
    r_hat = -pos / np.linalg.norm(pos)
    b_hat = B_ecef / np.linalg.norm(B_ecef)
    if np.dot(b_hat, r_hat) < 0:
        b_hat = -b_hat

    total_path = 0.0
    lat_c, lon_c, alt_c = lat0, lon0, alt0
    for istep in range(max_steps):
        pos = pos + b_hat * step
        total_path += step
        lat_new, lon_new, alt_m = ecef2lla(pos[0], pos[1], pos[2])
        alt_km = alt_m / 1e3
        if alt_km <= stop_alt:
            D2, I2, H2, X2, Y2, Z2, F2 = igrf_value(lat_new, lon_new, alt_km, date)
            B_mirror = np.linalg.norm(enu_to_ecef_vector(X2, Y2, Z2, lat_new, lon_new)) * 1e-9
            return B_mirror, lat_new, lon_new, alt_km, total_path, True
        D, I, H, X, Y, Z, F = igrf_value(lat_new, lon_new, alt_km, date)
        B_ecef = enu_to_ecef_vector(X, Y, Z, lat_new, lon_new) * 1e-9
        r_hat = -pos / np.linalg.norm(pos)
        b_hat = B_ecef / np.linalg.norm(B_ecef)
        if np.dot(b_hat, r_hat) < 0:
            b_hat = -b_hat
        lat_c, lon_c, alt_c = lat_new, lon_new, alt_km

    print("    ⚠ 场线追踪未到达 {} km，返回当前位置磁场".format(stop_alt))
    D2, I2, H2, X2, Y2, Z2, F2 = igrf_value(lat_c, lon_c, alt_c, date)
    B_mirror = np.linalg.norm(enu_to_ecef_vector(X2, Y2, Z2, lat_c, lon_c)) * 1e-9
    return B_mirror, lat_c, lon_c, alt_c, total_path, False

def theoretical_loss_cone_from_trace(lat, lon, alt_start, stop_alt, date=DATE):
    D, I, H, X, Y, Z, F = igrf_value(lat, lon, alt_start, date)
    B_start = np.linalg.norm(enu_to_ecef_vector(X, Y, Z, lat, lon)) * 1e-9
    B_mirror, lat_m, lon_m, alt_m, path_len, success = trace_field_line(
        lat, lon, alt_start, stop_alt, date)
    if B_start < B_mirror:
        loss_cone = np.rad2deg(np.arcsin(np.sqrt(B_start / B_mirror)))
    else:
        loss_cone = 90.0
    return {
        'loss_cone_theory': loss_cone,
        'B_start': B_start,
        'B_mirror': B_mirror,
        'mirror_lat': lat_m,
        'mirror_lon': lon_m,
        'mirror_alt': alt_m,
        'path_length': path_len,
        'trace_success': success
    }

# ======================== 非绝热参数 ε 估算 ========================
def estimate_epsilon(lat, lon, alt, kinetic_energy_eV, particle_type):
    """
    计算非绝热参数 ε = r_g / L_B

    改进：
    1. 使用磁场强度（标量）的差商代替矢量差的模
    2. 额外加入经度方向的梯度估计
    3. 用 sqrt(grad_lat^2 + grad_lon^2 + grad_alt^2) 作为总梯度模，
       避免 max 带来的低估
    """
    # 1. 粒子基本量与速度
    q, m_rest = particle_params(particle_type)
    v0, gamma = kinetic_to_speed(kinetic_energy_eV, m_rest)
    m_eff = gamma * m_rest

    # 2. 当前点磁场（标量强度）
    D, I, H, X, Y, Z, F = igrf_value(lat, lon, alt, DATE)
    B0_vec = enu_to_ecef_vector(X, Y, Z, lat, lon) * 1e-9
    B0 = np.linalg.norm(B0_vec)

    if B0 < 1e-30:
        raise ValueError("B0 too small")

    # 3. 有限差分步长与对应的空间距离（单位：m）
    # 纬度方向
    dlat_deg = 0.01
    dlat = np.deg2rad(dlat_deg) * (WGS84_A + alt * 1e3)

    # 经度方向（注意 cos(lat) 因子）
    dlon_deg = 0.01
    dlon = np.deg2rad(dlon_deg) * (WGS84_A + alt * 1e3) * np.cos(np.deg2rad(lat))

    # 高度方向
    dalt_km = 1.0
    dalt = dalt_km * 1e3

    # 4. 纬度方向梯度
    lat2 = lat + dlat_deg
    D2, I2, H2, X2, Y2, Z2, F2 = igrf_value(lat2, lon, alt, DATE)
    B2_vec = enu_to_ecef_vector(X2, Y2, Z2, lat2, lon) * 1e-9
    B2 = np.linalg.norm(B2_vec)
    grad_lat = abs(B2 - B0) / dlat

    # 5. 经度方向梯度
    lon2 = lon + dlon_deg
    D3, I3, H3, X3, Y3, Z3, F3 = igrf_value(lat, lon2, alt, DATE)
    B3_vec = enu_to_ecef_vector(X3, Y3, Z3, lat, lon2) * 1e-9
    B3 = np.linalg.norm(B3_vec)
    grad_lon = abs(B3 - B0) / dlon

    # 6. 高度方向梯度
    alt2 = alt + dalt_km  # alt 单位为 km
    D4, I4, H4, X4, Y4, Z4, F4 = igrf_value(lat, lon, alt2, DATE)
    B4_vec = enu_to_ecef_vector(X4, Y4, Z4, lat, lon) * 1e-9
    B4 = np.linalg.norm(B4_vec)
    grad_alt = abs(B4 - B0) / dalt

    # 7. 总梯度模（三个方向平方和开根）
    gradB = np.sqrt(grad_lat**2 + grad_lon**2 + grad_alt**2)
    gradB = max(gradB, 1e-30)   # 防止除零

    # 8. 特征长度与回旋半径
    LB = B0 / gradB
    r_g = m_eff * v0 / (abs(q) * B0)

    # 9. 非绝热参数
    epsilon = r_g / LB

    return epsilon, r_g, LB

# ======================== 安全因子 ========================
def get_safety_factor(kinetic_energy_eV, particle_type):
    if kinetic_energy_eV >= 1e6:
        return 2.0
    elif kinetic_energy_eV >= 1e4:
        # 电子路径更复杂，额外放大
        if particle_type == 'electron':
            return 6.0
        return 5.0
    else:
        return 8.0

# ======================== 轻量级模拟（仅判断生死，不记录轨迹） ========================
def simulate_fate(initial_lat, initial_lon, initial_alt,
                  pitch_angle_deg, kinetic_energy_eV,
                  particle_type, stop_alt, max_time):
    q, m_rest = particle_params(particle_type)
    pos = lla2ecef(initial_lat, initial_lon, initial_alt * 1e3)
    D, I, H, X, Y, Z, F = igrf_value(initial_lat, initial_lon, initial_alt, DATE)
    B_ecef = enu_to_ecef_vector(X, Y, Z, initial_lat, initial_lon) * 1e-9
    B_mag_initial = np.linalg.norm(B_ecef)
    v0, gamma = kinetic_to_speed(kinetic_energy_eV, m_rest)
    v_vec = initial_velocity(v0, pitch_angle_deg, B_ecef, pos)
    m_eff = gamma * m_rest
    omega = abs(q) * B_mag_initial / m_eff
    if omega < 1e-12:
        return 'error', None
    T_c = 2.0 * np.pi / omega

    # 自适应步长
    if T_c < 1e-7:
        steps_per_cycle = 6
    elif T_c < 1e-4:
        steps_per_cycle = 12
    else:
        steps_per_cycle = STEPS_PER_CYCLE

    # 磁场更新间隔（针对小回旋半径电子放宽）
    r_g_initial2 = m_eff * v0 / (abs(q) * B_mag_initial)
    if r_g_initial2 > 1000:
        B_UPDATE_EVERY = 1
    elif r_g_initial2 > 100:
        B_UPDATE_EVERY = 1
    else:
        B_UPDATE_EVERY = 10

    #低能电子优化
    if kinetic_energy_eV < 1e5 and particle_type == 'electron':
        steps_per_cycle = 4
        B_UPDATE_EVERY = 1
       
    dt = T_c / steps_per_cycle
    max_steps = int(max_time / dt) + 1   # 无硬上限，仅由时间决定
    t = 0.0
    step = 0
    def calc_mu():
        Bn = np.linalg.norm(B_ecef)
        bhat = B_ecef / Bn if Bn > 1e-15 else np.zeros(3)
        vpar = np.dot(v_vec, bhat) * bhat
        vperp_sq = np.linalg.norm(v_vec - vpar)**2
        return gamma * m_rest * vperp_sq / (2.0 * Bn)

    while t <= max_time:
        lat, lon, alt_m = ecef2lla(pos[0], pos[1], pos[2])
        alt_km = alt_m / 1e3
        if alt_km <= stop_alt:
            return 'lost', calc_mu()
        if step % B_UPDATE_EVERY == 0:
            D, I, H, X, Y, Z, F = igrf_value(lat, lon, alt_km, DATE)
            B_ecef = enu_to_ecef_vector(X, Y, Z, lat, lon) * 1e-9
        v_vec = boris_velocity_update(v_vec, B_ecef, q, m_rest, gamma, dt)
        pos = pos + v_vec * dt
        t += dt
        step += 1
        if step >= max_steps:
            break

    mu_final = calc_mu()
    return 'trapped', mu_final

# ======================== 完整模拟（记录轨迹，用于绘图） ========================
def simulate_motion(initial_lat, initial_lon, initial_alt,
                    pitch_angle_deg, kinetic_energy_eV,
                    particle_type, stop_alt, max_time):
    q, m_rest = particle_params(particle_type)
    pos = lla2ecef(initial_lat, initial_lon, initial_alt * 1e3)
    D, I, H, X, Y, Z, F = igrf_value(initial_lat, initial_lon, initial_alt, DATE)
    B_ecef = enu_to_ecef_vector(X, Y, Z, initial_lat, initial_lon) * 1e-9
    B_mag_initial = np.linalg.norm(B_ecef)

    v0, gamma = kinetic_to_speed(kinetic_energy_eV, m_rest)
    v_vec = initial_velocity(v0, pitch_angle_deg, B_ecef, pos)
    m_eff = gamma * m_rest
    omega = abs(q) * B_mag_initial / m_eff
    if omega < 1e-12:
        return {'fate': 'error', 'gyroradius_initial': 0,
                'trajectory': None, 'pitch_angle_final': None,
                'mu_initial': None, 'mu_final': None}

    T_c = 2.0 * np.pi / omega
    r_g_initial = m_eff * v0 / (abs(q) * B_mag_initial)

    # 自适应步长
    if T_c < 1e-7:
        steps_per_cycle = 6
    elif T_c < 1e-4:
        steps_per_cycle = 12
    else:
        steps_per_cycle = STEPS_PER_CYCLE

    # 磁场更新间隔（针对小回旋半径电子放宽）
    if r_g_initial > 1000:
        B_UPDATE_EVERY = 1
    elif r_g_initial > 100:
        B_UPDATE_EVERY = 1
    else:
        B_UPDATE_EVERY = 10

    #低能电子优化
    if kinetic_energy_eV < 1e5 and particle_type == 'electron':
        steps_per_cycle = 4
        B_UPDATE_EVERY = 1
       
    dt = T_c / steps_per_cycle
    max_steps = int(max_time / dt) + 1   # 无硬上限，仅由时间决定
    
    record_every = max(1, steps_per_cycle//10)  # 每周期记录一次
    traj = []
    t = 0.0
    step = 0
    fate = 'trapped'
    mu_initial = None
    final_pa = None

    def calc_mu(vv, BB, g):
        Bn = np.linalg.norm(BB)
        bhat = BB / Bn if Bn > 1e-15 else np.zeros(3)
        vpar = np.dot(vv, bhat) * bhat
        vperp_sq = np.linalg.norm(vv - vpar)**2
        return g * m_rest * vperp_sq / (2.0 * Bn)

    mu0 = calc_mu(v_vec, B_ecef, gamma)
    mu_initial = mu0
    traj.append([0.0, pos[0], pos[1], pos[2], B_mag_initial, mu0])

    while t <= max_time:
        lat, lon, alt_m = ecef2lla(pos[0], pos[1], pos[2])
        alt_km = alt_m / 1e3
        if alt_km <= stop_alt:
            fate = 'lost'
            mu_final = calc_mu(v_vec, B_ecef, gamma)
            traj.append([t, pos[0], pos[1], pos[2], np.linalg.norm(B_ecef), mu_final])
            break
        if step % B_UPDATE_EVERY == 0:
            try:
                D, I, H, X, Y, Z, F = igrf_value(lat, lon, alt_km, DATE)
                B_ecef = enu_to_ecef_vector(X, Y, Z, lat, lon) * 1e-9
            except:
                pass
        v_vec = boris_velocity_update(v_vec, B_ecef, q, m_rest, gamma, dt)
        pos = pos + v_vec * dt
        t += dt
        step += 1
        if step % record_every == 0:
            mu_tmp = calc_mu(v_vec, B_ecef, gamma)
            traj.append([t, pos[0], pos[1], pos[2], np.linalg.norm(B_ecef), mu_tmp])
        if step >= max_steps:
            break

    traj_arr = np.array(traj)
    if fate == 'trapped' and v_vec is not None:
        lat, lon, alt_m = ecef2lla(pos[0], pos[1], pos[2])
        alt_km = alt_m / 1e3
        D, I, H, X, Y, Z, F = igrf_value(lat, lon, alt_km, DATE)
        B_ecef_final = enu_to_ecef_vector(X, Y, Z, lat, lon) * 1e-9
        b_hat_f = B_ecef_final / np.linalg.norm(B_ecef_final)
        v_hat_f = v_vec / np.linalg.norm(v_vec)
        cos_pa = np.clip(np.dot(v_hat_f, b_hat_f), -1.0, 1.0)
        final_pa = np.rad2deg(np.arccos(cos_pa))
        mu_final = calc_mu(v_vec, B_ecef_final, gamma)
    else:
        mu_final = mu0

    return {
        'fate': fate,
        'gyroradius_initial': r_g_initial,
        'trajectory': traj_arr,
        'pitch_angle_final': final_pa,
        'mu_initial': mu_initial,
        'mu_final': mu_final
    }

# ======================== 研究点主函数（二分搜索用轻量模拟） ========================
def study_point(kinetic_energy_eV, lat, lon, alt, particle_type, stop_alt):
    q, m_rest = particle_params(particle_type)
    v0, gamma = kinetic_to_speed(kinetic_energy_eV, m_rest)
    m_eff = gamma * m_rest

    D, I, H, X, Y, Z, F = igrf_value(lat, lon, alt, DATE)
    B_ecef = enu_to_ecef_vector(X, Y, Z, lat, lon) * 1e-9
    B_mag = np.linalg.norm(B_ecef)
    omega = abs(q) * B_mag / m_eff
    T_c = 2.0 * np.pi / omega
    r_g_90 = m_eff * v0 / (abs(q) * B_mag)

    # 场线追踪理论值
    trace_info = theoretical_loss_cone_from_trace(lat, lon, alt, stop_alt, DATE)
    lc_theory = trace_info['loss_cone_theory']
    path_len = trace_info['path_length']

    # 非绝热参数
    eps, _, _ = estimate_epsilon(lat, lon, alt, kinetic_energy_eV, particle_type)

    # ---------- 时间估算 ----------
    margin_angle = max(10.0, lc_theory - 10.0)
    v_par_marginal = v0 * np.cos(np.deg2rad(margin_angle))
    safe_factor = get_safety_factor(kinetic_energy_eV, particle_type)
    t_marginal = (path_len / v_par_marginal) * safe_factor if v_par_marginal > 1e-10 else 1.0
    max_time = max(N_CYCLES * T_c, t_marginal)
    max_time = max(max_time, 0.02)   # 至少 20 ms
    max_time = min(max_time, MAX_SIM_TIME)

    steps_per_cycle_est = 6 if T_c < 1e-7 else (12 if T_c < 1e-4 else STEPS_PER_CYCLE)
    if kinetic_energy_eV < 1e5 and particle_type == 'electron':
        steps_per_cycle_est = 4
    dt_est = T_c / steps_per_cycle_est
    est_steps = int(max_time / dt_est)
    print(f"    (T_c={T_c:.2e}s, dt≈{dt_est:.1e}s, max_time={max_time:.4f}s, "
          f"est_steps≈{est_steps}, theory_LC={lc_theory:.1f}°, path={path_len/1e3:.1f} km)")

    # ---------- 轻量二分搜索 ----------
    def fate_of(pa):
        fate, _ = simulate_fate(lat, lon, alt, pa, kinetic_energy_eV,
                                particle_type, stop_alt, max_time)
        return fate

    low, high = 0.0, 90.0
    if fate_of(0.0) == 'trapped':
        print("    ⚠ PA=0° 仍 trapped，使用理论损失锥。")
        loss_cone_num = lc_theory
    elif fate_of(90.0) == 'lost':
        loss_cone_num = 90.0
    else:
        for _ in range(BISECT_ITER):
            mid = (low + high) / 2
            if fate_of(mid) == 'lost':
                low = mid
            else:
                high = mid
        loss_cone_num = (low + high) / 2.0

    # ---------- 完整轨迹（仅三个代表性角度）----------
    core_angles = [max(5.0, loss_cone_num - 10.0),
                   loss_cone_num,
                   min(85.0, loss_cone_num + 20.0)]
    # 额外增加一个“边界捕获角”：损失锥 + 2°（如果它不重复且小于90°）
    extra_angle = loss_cone_num + 2.0
    if extra_angle < 90.0 and extra_angle not in core_angles:
        core_angles.append(extra_angle)
    angles = sorted(list(set(core_angles)))
    typical_trajectories = {}
    for pa in angles:
        res = simulate_motion(lat, lon, alt, pa, kinetic_energy_eV,
                              particle_type, stop_alt, max_time * 1.2)  # 稍延长
        typical_trajectories[pa] = res
        n_pts = len(res['trajectory']) if res['trajectory'] is not None else 0
        print(f"    PA={pa:.1f}°: fate={res['fate']}, points={n_pts}")

    return {
        'loss_cone_num': loss_cone_num,
        'loss_cone_theory': lc_theory,
        'epsilon': eps,
        'gyroradius_90': r_g_90,
        'trajectories': typical_trajectories,
        'B_start': trace_info['B_start'],
        'B_mirror': trace_info['B_mirror'],
        'mirror_alt': trace_info['mirror_alt'],
        'mirror_lat': trace_info['mirror_lat'],
        'mirror_lon': trace_info['mirror_lon'],
        'path_length': path_len,
        'max_time_used': max_time
    }

# ======================== 绘图函数 ========================
def plot_mu_conservation(results, ptype, energy, regions=('SAA', 'Normal')):
    # 创建双栏子图：左图 μ/μ₀，右图偏差 (μ/μ₀)−1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for region, color in zip(regions, ['red', 'blue']):
        res = results[(ptype, energy, region)]
        available = sorted(res['trajectories'].keys())

        # 优先选择 trapped 粒子，且投掷角尽量小（典型被捕获的边界附近）
        best_pa = None
        for pa in available:
            if res['trajectories'][pa]['fate'] == 'trapped':
                best_pa = pa
                break
        if best_pa is None:
            best_pa = max(available)   # 若无 trapped，取最大角

        traj_data = res['trajectories'][best_pa]
        traj = traj_data['trajectory']
        mu0 = traj_data['mu_initial']

        if traj is None or mu0 is None or len(traj) < 2:
            continue
        if abs(mu0) < 1e-30:
            continue

        time = traj[:, 0]
        mu_rel = traj[:, 5] / mu0

        # 降采样（防止点过多），每最多保留5000个点
        step = max(1, len(time) // 5000)
        t_plot = time[::step]
        m_plot = mu_rel[::step]

        # ----- 左图：μ/μ₀ 总体 -----
        ax1.plot(t_plot, m_plot, color=color, lw=1.2,
                 label=f'{region} (PA={best_pa:.1f}°)')
        ax1.axhline(y=1.0, color='grey', linestyle='--', alpha=0.5)

        # ----- 右图：相对偏差 -----
        dev_plot = m_plot - 1.0
        ax2.plot(t_plot, dev_plot, color=color, lw=1.2,
                 label=f'{region} (PA={best_pa:.1f}°)')
        ax2.axhline(y=0.0, color='grey', linestyle='--', alpha=0.5)

    # 左图设置
    ax1.set_ylim(0, 2)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('μ / μ₀')
    ax1.set_title(f'μ/μ₀ ratio – {ptype} {energy:.0e} eV')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # 右图设置
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('(μ/μ₀) − 1')
    ax2.set_title(f'Deviation – {ptype} {energy:.0e} eV')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    # 可选：若偏差极小，可自动缩放，或手动设定范围
    # ax2.set_ylim(-0.001, 0.001)   # 根据需要打开

    fig.tight_layout()
    fig.savefig(f'mu_conservation_{ptype}_{energy:.0e}.png', dpi=150)
    plt.close(fig)

def plot_lost_vs_trapped_bfield(results, energy=1e6):
    """
    对比 1 MeV 电子和质子在 SAA 与正常区沿轨迹的磁场强度变化
    lost（丢失）粒子用实线，trapped（捕获）粒子用虚线
    """
    particle_types = ['proton', 'electron']
    regions = ['SAA', 'Normal']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)

    for i, ptype in enumerate(particle_types):
        for j, region in enumerate(regions):
            ax = axes[i][j]
            res = results.get((ptype, energy, region))
            if res is None:
                continue

            # ---------- 从已有轨迹中寻找 lost 和 trapped 示例 ----------
            lost_traj = None
            trapped_traj = None
            lost_pa = None
            trapped_pa = None

            for pa, traj_data in sorted(res['trajectories'].items()):
                if traj_data['fate'] == 'lost' and lost_traj is None:
                    lost_traj = traj_data['trajectory']
                    lost_pa = pa
                elif traj_data['fate'] == 'trapped' and trapped_traj is None:
                    trapped_traj = traj_data['trajectory']
                    trapped_pa = pa
                if lost_traj is not None and trapped_traj is not None:
                    break

            # ---------- 绘制磁场-时间曲线 ----------
            if lost_traj is not None and len(lost_traj) > 1:
                ax.plot(lost_traj[:, 0], lost_traj[:, 4] * 1e9,
                        'r-', linewidth=1.2,
                        label=f'Lost  (PA={lost_pa:.1f}°)')
            if trapped_traj is not None and len(trapped_traj) > 1:
                ax.plot(trapped_traj[:, 0], trapped_traj[:, 4] * 1e9,
                        'b--', linewidth=1.2,
                        label=f'Trapped (PA={trapped_pa:.1f}°)')

            # ---------- 标注理论损失锥信息 ----------
            lc = res['loss_cone_num']
            ax.text(0.95, 0.95, f'Loss cone ≈ {lc:.1f}°',
                    transform=ax.transAxes, ha='right', va='top',
                    fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            ax.set_title(f'{ptype} – {region}')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            if i == 1:
                ax.set_xlabel('Time (s)')
            if j == 0:
                ax.set_ylabel('|B| (nT)')

    fig.suptitle(f'Lost vs. Trapped Particle Magnetic Field along Trajectory ({energy:.0e} eV)',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(f'lost_vs_trapped_B_{energy:.0e}.png', dpi=150)
    plt.close(fig)
    print(f"Saved lost_vs_trapped_B_{energy:.0e}.png")
    
def plot_trajectories(results, ptype, energy):
    res_saa = results[(ptype, energy, 'SAA')]
    res_nor = results[(ptype, energy, 'Normal')]
    def best_pa(res):
        lc = res['loss_cone_num']
        available = sorted(res['trajectories'].keys())
        return min(available, key=lambda x: abs(x - lc if lc>0 else 90))
    pa_saa = best_pa(res_saa)
    pa_nor = best_pa(res_nor)
    traj_saa = res_saa['trajectories'][pa_saa]['trajectory']
    traj_nor = res_nor['trajectories'][pa_nor]['trajectory']
    if traj_saa is None or traj_nor is None:
        return
    for traj, region, pa, color in [(traj_saa, 'SAA', pa_saa, 'red'),
                                    (traj_nor, 'Normal', pa_nor, 'blue')]:
        span = np.max(traj[:, 1:4], axis=0) - np.min(traj[:, 1:4], axis=0)
        max_span = max(span) * 1.2 + 1e-3
        center = (np.max(traj[:, 1:4], axis=0) + np.min(traj[:, 1:4], axis=0)) / 2
        fig = plt.figure(figsize=(10,8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(traj[:,1], traj[:,2], traj[:,3], color=color, lw=1.0)
        ax.scatter(*traj[0,1:4], c='black', s=40, marker='o', label='Start')
        ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
        ax.set_title(f'{ptype} {energy:.0e} eV – {region} (PA={pa:.1f}°)')
        ax.set_xlim([center[0]-max_span/2, center[0]+max_span/2])
        ax.set_ylim([center[1]-max_span/2, center[1]+max_span/2])
        ax.set_zlim([center[2]-max_span/2, center[2]+max_span/2])
        ax.legend()
        plt.tight_layout()
        fig.savefig(f'traj_local_{ptype}_{energy:.0e}_{region}.png', dpi=150)
        plt.close(fig)

# ======================== 主程序 ========================
def main():
    saa_point = {'lat': -30.0, 'lon': -45.0, 'alt': STUDY_ALT}
    normal_point = {'lat': 30.0, 'lon': 120.0, 'alt': STUDY_ALT}
    energies = [1e4, 1e6, 1e8]
    particle_types = ['proton', 'electron']
    results = {}

    print("=" * 70)
    print("开始数值实验 (v3 优化版)：SAA vs Normal (场线追踪+轻量搜索)")
    print("=" * 70)

    for ptype in particle_types:
        for en in energies:
            for region_name, point in [('SAA', saa_point), ('Normal', normal_point)]:
                print(f"\n--- {ptype}, {en:.0e} eV, {region_name} ---")
                t0 = walltime.time()
                res_point = study_point(en, point['lat'], point['lon'],
                                        point['alt'], ptype, STOP_ALT)
                elapsed = walltime.time() - t0
                results[(ptype, en, region_name)] = res_point
                print(f"  → 数值LC={res_point['loss_cone_num']:.2f}°, "
                      f"理论LC={res_point['loss_cone_theory']:.2f}°, "
                      f"ε={res_point['epsilon']:.2e}, "
                      f"耗时 {elapsed:.1f}s")

    # ---------- 汇总表格 ----------
    print("\n" + "="*100)
    print("数值结果汇总 (v3)")
    print("="*100)
    header = (f"{'Particle':<10s}{'Energy':<12s}{'Region':<10s}"
              f"{'LCnum':<8s}{'LCtheo':<8s}{'ΔLC':<8s}"
              f"{'Rg(m)':<18s}{'ε':<12s}"
              f"{'B400(nT)':<12s}{'B_mirr(nT)':<14s}{'MirrAlt':<10s}{'MirrLat,Lon':<18s}{'Path(km)':<10s}{'MaxTime':<8s}")
    print(header)
    print("-" * len(header))
    csv_rows = []
    for ptype in particle_types:
        for en in energies:
            for region in ['SAA', 'Normal']:
                res = results[(ptype, en, region)]
                first_pa = list(res['trajectories'].keys())[0]
                r_g = res['trajectories'][first_pa]['gyroradius_initial']
                delta_lc = res['loss_cone_num'] - res['loss_cone_theory']
                row_str = (f"{ptype:<10s}{en:<12.1e}{region:<10s}"
                           f"{res['loss_cone_num']:<8.2f}{res['loss_cone_theory']:<8.2f}{delta_lc:<+8.2f}"
                           f"{r_g:<18.3e}{res['epsilon']:<12.2e}"
                           f"{res['B_start']*1e9:<12.1f}{res['B_mirror']*1e9:<14.1f}"
                           f"{res['mirror_alt']:<10.1f}"
                           f"{res['mirror_lat']:.1f},{res['mirror_lon']:.1f}{'':<2s}"
                           f"{res['path_length']/1e3:<10.1f}"
                           f"{res['max_time_used']:<8.3f}")
                print(row_str)
                csv_rows.append([ptype, en, region, res['loss_cone_num'], res['loss_cone_theory'],
                                 r_g, res['epsilon'], res['B_start']*1e9, res['B_mirror']*1e9,
                                 res['mirror_alt'], res['mirror_lat'], res['mirror_lon'],
                                 res['path_length']/1e3, res['max_time_used']])
    print("-" * len(header))

    with open('results_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Particle','Energy_eV','Region','LossCone_num','LossCone_theory',
                         'Gyroradius_m','Epsilon','B_start_nT','B_mirror_nT',
                         'Mirror_alt_km','Mirror_lat','Mirror_lon','Path_km','Max_time_s'])
        writer.writerows(csv_rows)
    print("结果已保存至 results_summary.csv")

    # ---------- 绘图 ----------
    gyro_data = {ptype: {'SAA': [], 'Normal': [], 'energies': energies} for ptype in particle_types}
    for ptype in particle_types:
        for en in energies:
            for region in ['SAA', 'Normal']:
                res = results[(ptype, en, region)]
                first_pa = list(res['trajectories'].keys())[0]
                r_g = res['trajectories'][first_pa]['gyroradius_initial']
                gyro_data[ptype][region].append(r_g)

    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(12,5))
    for ax, ptype in zip([ax1a, ax1b], particle_types):
        ax.loglog(energies, gyro_data[ptype]['SAA'], 'o-', label='SAA')
        ax.loglog(energies, gyro_data[ptype]['Normal'], 's--', label='Normal')
        ax.set_xlabel('Kinetic energy (eV)')
        ax.set_ylabel('Gyroradius at 90° PA (m)')
        ax.set_title(f'Gyroradius – {ptype}')
        ax.grid(True, which='both', ls='--')
        ax.legend()
    fig1.tight_layout()
    fig1.savefig('gyroradius_comparison.png', dpi=150)
    plt.close(fig1)

    for ptype in particle_types:
        plot_trajectories(results, ptype, 1e6)

    target_en = 1e6
    for ptype in particle_types:
        fig3 = plt.figure(figsize=(10,8))
        ax3 = fig3.add_subplot(111, projection='3d')
        R = 6371e3
        u = np.linspace(0, 2*np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x_sphere = R * np.outer(np.cos(u), np.sin(v))
        y_sphere = R * np.outer(np.sin(u), np.sin(v))
        z_sphere = R * np.outer(np.ones(np.size(u)), np.cos(v))
        ax3.plot_surface(x_sphere, y_sphere, z_sphere, color='lightgray', alpha=0.3)
        for region, color in [('SAA', 'red'), ('Normal', 'blue')]:
            res = results[(ptype, target_en, region)]
            lc = res['loss_cone_num']
            available = sorted(res['trajectories'].keys())
            best_pa = min(available, key=lambda x: abs(x - lc if lc>0 else 0))
            traj = res['trajectories'][best_pa]['trajectory']
            if traj is not None and len(traj) > 1:
                ax3.plot(traj[:,1], traj[:,2], traj[:,3],
                         color=color, linewidth=1.0,
                         label=f'{region} (PA={best_pa:.1f}°)')
        ax3.set_xlabel('X (m)'); ax3.set_ylabel('Y (m)'); ax3.set_zlabel('Z (m)')
        ax3.set_title(f'Trajectories near Loss Cone – {ptype}, {target_en:.0e} eV')
        ax3.legend()
        ax3.view_init(elev=20, azim=-60)
        fig3.tight_layout()
        fig3.savefig(f'trajectory_3d_{ptype}.png', dpi=150)
        plt.close(fig3)

    # ======== Lost vs Trapped 磁场对比图（1 MeV） ========
    plot_lost_vs_trapped_bfield(results, energy=1e6)

    for ptype in particle_types:
        for en in [1e6, 1e8]:
            plot_mu_conservation(results, ptype, en)

    print("\n所有图表已保存至当前目录。")

if __name__ == '__main__':
    main()