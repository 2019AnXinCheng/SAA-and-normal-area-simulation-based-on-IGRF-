import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pyIGRF import igrf_value   # <--- 改用 igrf_value

def calculate_geomagnetic_field(date, altitude_km=0, resolution=10):
    """
    使用 igrf_value 计算全球主磁场 F 分量
    date: 十进制年份，如 2024.0
    """
    n_lon = int(360 / resolution) + 1
    n_lat = int(180 / resolution) + 1
    lons = np.linspace(-180, 180, n_lon)
    lats = np.linspace(-90, 90, n_lat)
    LONS, LATS = np.meshgrid(lons, lats)
    F = np.zeros_like(LONS)
    total = n_lat * n_lon

    for i in range(n_lat):
        for j in range(n_lon):
            try:
                # igrf_value 返回 7 个值：D, I, H, X, Y, Z, F
                res = igrf_value(LATS[i, j], LONS[i, j], altitude_km, date)
                F[i, j] = res[6]   # 索引6是总强度 F
            except Exception as e:
                print(f"Error at ({LATS[i,j]:.1f},{LONS[i,j]:.1f}): {e}")
                F[i, j] = np.nan
            if (i*n_lon+j+1) % 200 == 0:
                print(f"Progress: {i*n_lon+j+1}/{total}")
    return LONS, LATS, F

def plot_geomagnetic_field(LONS, LATS, F, date, altitude_km):
    fig, ax = plt.subplots(figsize=(14, 8), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.8)
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')

    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False,
                      linewidth=0.5, color='gray', alpha=0.3)
    gl.top_labels = False
    gl.right_labels = False

    # 动态设置等值线级别
    vmin, vmax = np.nanmin(F), np.nanmax(F)
    step = 2000
    levels = np.arange(np.floor(vmin/step)*step, np.ceil(vmax/step)*step+step, step)

    cf = ax.contourf(LONS, LATS, F, levels=levels, transform=ccrs.PlateCarree(),
                     cmap='Spectral_r', extend='both')
    cl = ax.contour(LONS, LATS, F, levels=levels, transform=ccrs.PlateCarree(),
                    colors='black', linewidths=0.5)
    # 修复：使用 levels 参数选择要标注的等值线
    ax.clabel(cl, levels=levels[::2], inline=True, fontsize=8, fmt='%d')

    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.75)
    cbar.set_label('Total Intensity F (nT)', fontsize=12)

    title = f'Global Geomagnetic Field Total Intensity F\nDate: {date}  Altitude: {altitude_km} km'
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig, ax

# ========== 主程序 ==========
date = 2000.0
altitude = 0        # 地表
resolution = 1     # 10度网格，快速预览

print(f"Computing IGRF main field for {date}, altitude={altitude} km ...")
LONS, LATS, F = calculate_geomagnetic_field(date, altitude, resolution)

print(f"F range: {np.nanmin(F):.0f} ~ {np.nanmax(F):.0f} nT")
fig, ax = plot_geomagnetic_field(LONS, LATS, F, date, altitude)
plt.show()