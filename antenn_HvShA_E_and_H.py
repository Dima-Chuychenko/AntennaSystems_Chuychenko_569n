import numpy
import matplotlib.pyplot as plt
import math

# Початкові дані з Таблиці 4 (параметри трьох видів ХвЩА)
# Тип антени: (назва, N, довжина щілини [см], відстань d [см], nu)
antenna_types = {
    1: (
        "Поздовжні щілини на широкій стінці хвилеводу в «шаховому» порядку",
        14,
        1.6,
        2.0,
        1,
    ),
    2: ("Поздовжні щілини у вузькій стінці хвилеводу", 5, 2.0, 4.0, 0),
    3: ("Поперечні щілини у широкій стінці хвилеводу", 6, 1.6, 3.2, 0),
}

# Початкові дані з Таблиці 5 (25 варіантів)
# Довжина хвилі λ [см]
lambd_cm = [
    3.0,
    3.2,
    3.4,
    3.5,
    3.65,
    2.5,
    2.6,
    2.7,
    2.8,
    2.9,
    3.0,
    3.1,
    3.15,
    3.0,
    3.0,
    2.8,
    2.8,
    3.1,
    3.1,
    3.6,
    3.4,
    2.5,
    3.2,
    3.3,
    3.4,
]

# Вид антени з Таблиці 4
ant_type_list = [
    1,
    2,
    3,
    1,
    2,
    3,
    1,
    2,
    3,
    1,
    2,
    3,
    1,
    2,
    3,
    1,
    2,
    3,
    1,
    2,
    3,
    1,
    2,
    3,
    1,
]

variant = 9

# Параметри для вибраного варіанта
lam_cm = lambd_cm[variant - 1]
ant_id = ant_type_list[variant - 1]
ant_name, N, l_slot_cm, d_cm, nu = antenna_types[ant_id]

# Параметри прямокутного хвилеводу МЕК-100 (хвиля H10)
a_cm = 2.3  # широка стінка хвилеводу a = 23 мм [см]
lam_kr_cm = 2.0 * a_cm  # критична довжина хвилі λ_кр = 2a [см]
lam_v_cm = lam_cm / math.sqrt(
    1.0 - (lam_cm / lam_kr_cm) ** 2
)  # довжина хвилі у хвилеводі (5.19)

lambd = lam_cm / 100.0  # [м]
lam_v = lam_v_cm / 100.0  # [м]
d = d_cm / 100.0  # [м]
c = 299792458.0
f = c / lambd  # робоча частота [Гц]
k = (2.0 * numpy.pi) / lambd  # хвильове число [рад/м]

print(f"Варіант №{variant}")
print(f"Вид антени №{ant_id}: {ant_name}")
print(
    f"Параметри антени: N = {N}, l_щ = {l_slot_cm:.1f} см, d = {d_cm:.1f} см, ν = {nu}"
)
print(
    f"Довжина хвилі у вільному просторі λ = {lam_cm:.2f} см ({lambd:.4f} м), частота f = {f / 1e9:.3f} ГГц"
)
print(f"Хвильове число k = {k:.3f} рад/м")
print(
    f"Хвилевід МЕК-100: a = {a_cm:.1f} см, λ_кр = {lam_kr_cm:.1f} см, λ_хв = {lam_v_cm:.4f} см"
)
print(
    f"Відношення: λ/λ_хв = {lam_cm / lam_v_cm:.4f}, d/λ = {d_cm / lam_cm:.4f}, d/λ_хв = {d_cm / lam_v_cm:.4f}, λ/(d·N) = {lam_cm / (d_cm * N):.4f}"
)

# ---------------------------------------------------------------------------
# 1. Розрахунок нормованих ДС у передній напівплощині θ ∈ [-90°, +90°]
#    Площина H: F_H(θ) = |F_1H(θ) * F_HC(θ)| — формули (5.15), (5.20), (5.21)
#    Площина E: F_E(θ) = |F_EC(θ)|           — формула (5.26) (F_1E = 1)
# ---------------------------------------------------------------------------
thetas = numpy.arange(-numpy.pi / 2.0, numpy.pi / 2.0 + 1e-9, 0.00005)
steps = numpy.degrees(thetas)

F1H = numpy.zeros_like(thetas)
FHC = numpy.zeros_like(thetas)
FEC = numpy.zeros_like(thetas)

for idx, teta in enumerate(thetas):
    cos_t = math.cos(teta)
    sin_t = math.sin(teta)

    # Формула (5.15): ДС одиночної напівхвильової щілини у площині H
    if abs(cos_t) < 1e-8:
        F1H[idx] = 0.0
    else:
        F1H[idx] = abs(math.cos((math.pi / 2.0) * sin_t) / cos_t)

    # Формула (5.21): множник системи у площині H (з урахуванням ν)
    psi_h = k * d * sin_t - (2.0 * math.pi / lam_v) * d + nu * math.pi
    denom_h = math.sin(psi_h / 2.0)
    if abs(denom_h) < 1e-8:
        FHC[idx] = 1.0  # розкриття невизначеності 0/0 за правилом Лопіталя
    else:
        FHC[idx] = abs(math.sin(N * psi_h / 2.0) / (N * denom_h))

    # Формула (5.26): ДС у площині E (множник системи без F_1H, бо F_1E = 1)
    psi_e = k * d * sin_t - (2.0 * math.pi / lam_v) * d + nu * math.pi
    denom_e = math.sin(psi_e / 2.0)
    if abs(denom_e) < 1e-8:
        FEC[idx] = 1.0
    else:
        FEC[idx] = abs(math.sin(N * psi_e / 2.0) / (N * denom_e))

FH = F1H * FHC  # Формула (5.20)
FE = FEC  # Формула (5.26)


# ---------------------------------------------------------------------------
# 2. Аналіз ДС: ширина головної пелюстки на рівні 0.707, нулі та максимуми
# ---------------------------------------------------------------------------
def find_hpbw_segments(F_arr, deg_arr, level=0.70710678):
    above = F_arr >= level
    changes = numpy.diff(above.astype(int))
    starts = numpy.where(changes == 1)[0] + 1
    ends = numpy.where(changes == -1)[0]
    if above[0]:
        starts = numpy.r_[0, starts]
    if above[-1]:
        ends = numpy.r_[ends, len(above) - 1]
    segments = []
    for s_i, e_i in zip(starts, ends):
        peak_i = s_i + int(numpy.argmax(F_arr[s_i : e_i + 1]))
        segments.append(
            {
                "peak_deg": deg_arr[peak_i],
                "peak_val": F_arr[peak_i],
                "left_deg": deg_arr[s_i],
                "right_deg": deg_arr[e_i],
                "width_deg": deg_arr[e_i] - deg_arr[s_i],
            }
        )
    return segments


def find_extrema(F_arr, deg_arr):
    min_x, min_y, max_x, max_y = [], [], [], []
    for i in range(1, len(F_arr) - 1):
        if F_arr[i] < F_arr[i - 1] and F_arr[i] < F_arr[i + 1]:
            min_x.append(deg_arr[i])
            min_y.append(F_arr[i])
        if F_arr[i] > F_arr[i - 1] and F_arr[i] > F_arr[i + 1]:
            max_x.append(deg_arr[i])
            max_y.append(F_arr[i])
    return min_x, min_y, max_x, max_y


seg_H = find_hpbw_segments(FH, steps)
seg_E = find_hpbw_segments(FE, steps)

min_x_H, min_y_H, max_x_H, max_y_H = find_extrema(FH, steps)
min_x_E, min_y_E, max_x_E, max_y_E = find_extrema(FE, steps)

main_h = min(seg_H, key=lambda s: abs(s["peak_deg"]))
main_e = min(seg_E, key=lambda s: abs(s["peak_deg"]))
bw_null_525 = 2.0 * math.degrees(math.asin(lambd / (d * N)))

print(
    f"\nШирина головної пелюстки по нулях за формулою (5.25): 2θ_0 = {bw_null_525:.2f}°"
)
print("\n=== Площина H: F_H(θ) = F_1H(θ) · F_HC(θ) (формули 5.20, 5.21) ===")
print(
    f"  Головна пелюстка: максимум θ = {main_h['peak_deg']:.2f}° (F_H = {main_h['peak_val']:.4f})"
)
print(
    f"  Рівень 0,707: [{main_h['left_deg']:.2f}°, {main_h['right_deg']:.2f}°] -> ширина 2θ_0.707H = {main_h['width_deg']:.2f}°"
)

print("\n=== Площина E: F_E(θ) = F_EC(θ) (формула 5.26) ===")
for seg in seg_E:
    tag = "Головна пелюстка" if seg is main_e else "Дифракційна пелюстка"
    print(
        f"  {tag}: максимум θ = {seg['peak_deg']:6.2f}° (F_E = {seg['peak_val']:.4f}), рівень 0,707: [{seg['left_deg']:6.2f}°, {seg['right_deg']:6.2f}°], ширина = {seg['width_deg']:.2f}°"
    )

print("\nТабл. 1 - Зведений аналіз максимумів ДС у площинах H та E (θ ∈ [-90°, +90°])")
print("-" * 72)
print("| № | θmin, ° | θmaxH, ° |  FH(θ) |  дБ (H) | θmaxE, ° |  FE(θ) |  дБ (E) |")
print("-" * 72)
n_rows = max(len(min_x_H), len(max_x_H), len(max_x_E))
for i in range(n_rows):
    v1 = f"{i + 1:^3d}"
    vz = f"{min_x_H[i]:^9.2f}" if i < len(min_x_H) else "    -    "
    if i < len(max_x_H):
        vh_x = f"{max_x_H[i]:^10.2f}"
        vh_y = f"{max_y_H[i]:^8.4f}"
        vh_db = f"{20.0 * math.log10(max_y_H[i]):^9.2f}"
    else:
        vh_x, vh_y, vh_db = "    -     ", "   -    ", "    -    "
    if i < len(max_x_E):
        ve_x = f"{max_x_E[i]:^10.2f}"
        ve_y = f"{max_y_E[i]:^8.4f}"
        ve_db = f"{20.0 * math.log10(max_y_E[i]):^9.2f}"
    else:
        ve_x, ve_y, ve_db = "    -     ", "   -    ", "    -    "
    print(f"|{v1}|{vz}|{vh_x}|{vh_y}|{vh_db}|{ve_x}|{ve_y}|{ve_db}|")
print("-" * 72)

# ---------------------------------------------------------------------------
# 3. Графік 1: Нормовані ДС у прямокутній системі координат θ ∈ [-90°, +90°]
# ---------------------------------------------------------------------------
bbox_lbl = dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", lw=0.5, alpha=0.92)

fig1, ax1 = plt.subplots(figsize=(21 / 2.54, 13.4 / 2.54))
ax1.plot(
    steps,
    FH,
    linewidth=1.25,
    color="blue",
    label="$F_H(\\theta) = |F_{1H}(\\theta)\\cdot F_{HC}(\\theta)|$",
)
ax1.plot(
    steps, FE, linewidth=1.15, color="red", label="$F_E(\\theta) = |F_{EC}(\\theta)|$"
)

# Маркери максимумів та мінімумів (нулів)
ax1.plot(max_x_H, max_y_H, "o", markersize=3.8, color="#8b1a1a", label="Максимуми H")
ax1.plot(min_x_H, min_y_H, "s", markersize=3.6, color="black", label="Мінімуми H")
ax1.plot(max_x_E, max_y_E, "^", markersize=3.8, color="red", label="Максимуми E")
ax1.plot(min_x_E, min_y_E, "x", markersize=4.5, color="#b45309", label="Мінімуми E")

# Відрізок та маркери рівня 0.707 на головній пелюстці
ax1.plot(
    [main_h["left_deg"], main_h["right_deg"]],
    [0.7071, 0.7071],
    color="#1f77b4",
    linestyle="--",
    linewidth=0.75,
)
ax1.plot(
    [main_h["left_deg"], main_h["right_deg"]],
    [0.7071, 0.7071],
    "o",
    markersize=5.5,
    markerfacecolor="none",
    markeredgecolor="#1f77b4",
    markeredgewidth=1.2,
    label=f"Рівень 0,707 H ({main_h['left_deg']:.2f}°, {main_h['right_deg']:.2f}°)",
)
ax1.plot(
    [main_e["left_deg"], main_e["right_deg"]],
    [0.7071, 0.7071],
    "o",
    markersize=3.6,
    color="red",
    label=f"Рівень 0,707 E ({main_e['left_deg']:.2f}°, {main_e['right_deg']:.2f}°)",
)

# Підписи ширини головної пелюстки та дифракційних максимумів
ax1.annotate(
    f"Гол. пелюстка:\nH: $2\\theta_{{0.707}} = {main_h['width_deg']:.2f}^\\circ$\nE: $2\\theta_{{0.707}} = {main_e['width_deg']:.2f}^\\circ$",
    xy=(main_h["left_deg"], 0.7071),
    xytext=(-44.5, 0.68),
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.85),
    fontsize=7.3,
    color="#111111",
    bbox=bbox_lbl,
)

ax1.annotate(
    "Дифр. макс. E: 1,000 (+52,51°)\nМакс. H: 0,534 (+51,07°)",
    xy=(51.07, 0.5342),
    xytext=(12.0, 0.54),
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8),
    fontsize=7.0,
    color="#111111",
    bbox=bbox_lbl,
)

ax1.annotate(
    "Дифр. макс. E: 1,000 (−73,06°)\nМакс. H: 0,289 (−66,53°)",
    xy=(-66.53, 0.2888),
    xytext=(-56.5, 0.42),
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8),
    fontsize=7.0,
    color="#111111",
    bbox=bbox_lbl,
)

ax1.set_title(
    f"Діаграма спрямованості хвилеводно-щілинної антени (Варіант {variant}: вид №{ant_id}, N={N}, d={d_cm} см, λ={lam_cm} см)",
    fontsize=9.8,
    pad=10,
)
ax1.set_xlabel("Кут θ, °", fontsize=10)
ax1.set_ylabel("Нормована амплітуда |F(θ)|", fontsize=10)
ax1.set_xticks(numpy.arange(-90, 95, 5))
ax1.set_yticks(numpy.arange(0, 1.1, 0.1))
ax1.tick_params(labelsize=7.2)
ax1.set_ylim(-0.02, 1.05)
ax1.set_xlim(-90.5, 90.5)
ax1.grid(which="both", linestyle="--", linewidth=0.3, color="gray", alpha=0.7)
ax1.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.11),
    ncol=4,
    fontsize=6.9,
    framealpha=0.95,
)
fig1.tight_layout()
fig1.savefig(
    "ДС ХвЩА у площині H та E (лінійна), лабораторна 5.jpg",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig1)

# ---------------------------------------------------------------------------
# 4. Графік 2: Радіальна (полярна) ДС у передній напівплощині θ ∈ [-90°, +90°]
# ---------------------------------------------------------------------------
fig2 = plt.figure(figsize=(20 / 2.54, 11.8 / 2.54))
ax2 = fig2.add_subplot(111, projection="polar")
ax2.plot(
    thetas,
    FH,
    linewidth=1.2,
    color="blue",
    label="$F_H(\\theta) = |F_{1H}(\\theta)\\cdot F_{HC}(\\theta)|$",
)
ax2.plot(
    thetas, FE, linewidth=1.1, color="red", label="$F_E(\\theta) = |F_{EC}(\\theta)|$"
)

ax2.scatter(
    numpy.radians(max_x_H),
    max_y_H,
    color="#8b1a1a",
    s=16,
    zorder=5,
    label="Максимуми H",
)
ax2.scatter(
    numpy.radians(max_x_E),
    max_y_E,
    color="red",
    marker="^",
    s=18,
    zorder=4,
    label="Максимуми E",
)

ax2.set_theta_zero_location("N")
ax2.set_theta_direction(-1)
ax2.set_thetamin(-90)
ax2.set_thetamax(90)
ax2.set_thetagrids(range(-90, 91, 10))
ax2.set_title(
    f"Радіальна ДС ХвЩА у площинах H та E (Варіант {variant}: вид №{ant_id}, λ={lam_cm} см)",
    fontsize=10.2,
    pad=16,
)
ax2.set_rlabel_position(90)
ax2.tick_params(axis="y", labelsize=7.5)
ax2.grid(True, linestyle="--", linewidth=0.3)
for lbl in ax2.get_xticklabels():
    lbl.set_fontsize(7.5)
ax2.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.06),
    ncol=2,
    fontsize=8.0,
    framealpha=0.95,
)
fig2.savefig(
    "ДС ХвЩА у площині H та E (полярна), лабораторна 5.jpg",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig2)
