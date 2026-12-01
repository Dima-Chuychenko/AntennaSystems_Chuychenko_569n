import numpy
import matplotlib.pyplot as plt
import math

# Початкові дані з Таблиці 4 (параметри трьох видів ХвЩА)
# Тип антени: (назва, N, довжина щілини [см], відстань d [см], nu, тип розрахунку)
antenna_types = {
    1: ("Поздовжні щілини на широкій стінці хвилеводу в «шаховому» порядку", 14, 1.6, 2.0, 1, "H_array"),
    2: ("Поздовжні щілини у вузькій стінці хвилеводу", 5, 2.0, 4.0, 0, "H_array"),
    3: ("Поперечні щілини у широкій стінці хвилеводу", 6, 1.6, 3.2, 0, "E_array"),
}

# Початкові дані з Таблиці 5 (25 варіантів)
# Довжина хвилі λ [см]
lambd_cm = [3.0, 3.2, 3.4, 3.5, 3.65, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.15,
            3.0, 3.0, 2.8, 2.8, 3.1, 3.1, 3.6, 3.4, 2.5, 3.2, 3.3, 3.4]

# Вид антени з Таблиці 4
ant_type_list = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1,
                 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1]

variant = 9

# Вибір параметрів для заданого варіанта
lam_cm = lambd_cm[variant - 1]
ant_id = ant_type_list[variant - 1]
ant_name, N, l_slot_cm, d_cm, nu, mode = antenna_types[ant_id]

# Параметри прямокутного хвилеводу МЕК-100 (хвиля H10)
a_cm = 2.3                                  # широка стінка хвилеводу a = 23 мм [см]
lam_kr_cm = 2.0 * a_cm                      # критична довжина хвилі λ_кр = 2a [см]
lam_v_cm = lam_cm / math.sqrt(1.0 - (lam_cm / lam_kr_cm) ** 2)  # довжина хвилі у хвилеводі (5.19)

lambd = lam_cm / 100.0                      # [м]
lam_v = lam_v_cm / 100.0                    # [м]
d = d_cm / 100.0                            # [м]
c = 299792458.0
f = c / lambd                               # робоча частота [Гц]
k = (2.0 * numpy.pi) / lambd                # хвильове число [рад/м]

print(f"Варіант №{variant}")
print(f"Вид антени №{ant_id}: {ant_name}")
print(f"Параметри антени: N = {N}, l_щ = {l_slot_cm:.1f} см, d = {d_cm:.1f} см, ν = {nu}")
print(f"Довжина хвилі у вільному просторі λ = {lam_cm:.2f} см ({lambd:.4f} м), частота f = {f / 1e9:.3f} ГГц")
print(f"Хвильове число k = {k:.3f} рад/м")
print(f"Хвилевід МЕК-100: a = {a_cm:.1f} см, λ_кр = {lam_kr_cm:.1f} см, λ_хв = {lam_v_cm:.4f} см")
print(f"Відношення: λ/λ_хв = {lam_cm / lam_v_cm:.4f}, d/λ = {d_cm / lam_cm:.4f}, d/λ_хв = {d_cm / lam_v_cm:.4f}, λ/(d·N) = {lam_cm / (d_cm * N):.4f}")

# ---------------------------------------------------------------------------
# 1. Розрахунок нормованих ДС у передній напівплощині θ ∈ [-90°, +90°]
#    (ДС несиметрична відносно θ = 0°, тому будується на [-90°, +90°])
# ---------------------------------------------------------------------------
thetas = numpy.arange(-numpy.pi / 2.0, numpy.pi / 2.0 + 1e-9, 0.00005)
steps = numpy.degrees(thetas)

F1H = numpy.zeros_like(thetas)
F1E = numpy.ones_like(thetas)
Fc = numpy.zeros_like(thetas)

for idx, teta in enumerate(thetas):
    cos_t = math.cos(teta)
    sin_t = math.sin(teta)

    # Формула (5.15)
    if abs(cos_t) < 1e-8:
        F1H[idx] = 0.0
    else:
        F1H[idx] = abs(math.cos((math.pi / 2.0) * sin_t) / cos_t)

    # Формули (5.21) або (5.26) — множник системи
    psi = k * d * sin_t - (2.0 * math.pi / lam_v) * d + nu * math.pi
    denom = math.sin(psi / 2.0)
    if abs(denom) < 1e-8:
        Fc[idx] = 1.0  # розкриття невизначеності 0/0 за правилом Лопіталя
    else:
        Fc[idx] = abs(math.sin(N * psi / 2.0) / (N * denom))

if mode == "E_array":
    FH = F1H.copy()
    FE = Fc.copy()
else:
    FH = F1H * Fc
    FE = F1E.copy()

# ---------------------------------------------------------------------------
# 2. Аналіз ДС: ширина пелюсток на рівні 0.707, нулі та максимуми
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
        peak_i = s_i + int(numpy.argmax(F_arr[s_i:e_i + 1]))
        segments.append({
            "peak_deg": deg_arr[peak_i],
            "peak_val": F_arr[peak_i],
            "left_deg": deg_arr[s_i],
            "right_deg": deg_arr[e_i],
            "width_deg": deg_arr[e_i] - deg_arr[s_i],
        })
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

min_x_E, min_y_E, max_x_E, max_y_E = find_extrema(FE, steps)
princ_x_E = [x for x, y in zip(max_x_E, max_y_E) if y > 0.99]
princ_y_E = [y for y in max_y_E if y > 0.99]
side_x_E = [x for x, y in zip(max_x_E, max_y_E) if y <= 0.99]
side_y_E = [y for y in max_y_E if y <= 0.99]

bw_null_525 = 2.0 * math.degrees(math.asin(lambd / (d * N)))

print(f"\nШирина головної пелюстки по нулях за формулою (5.25): 2θ_0 = {bw_null_525:.2f}°")
for seg in seg_H:
    print(f"Площина H: максимум {seg['peak_deg']:.2f}°, межі [{seg['left_deg']:.2f}°, {seg['right_deg']:.2f}°], 2θ_0.707H = {seg['width_deg']:.2f}°")
for seg in seg_E:
    print(f"Площина E: максимум {seg['peak_deg']:6.2f}°, межі [{seg['left_deg']:6.2f}°, {seg['right_deg']:6.2f}°], ширина = {seg['width_deg']:.2f}°")

bbox_lbl = dict(boxstyle='round,pad=0.22', fc='white', ec='#cccccc', lw=0.5, alpha=0.92)

# ---------------------------------------------------------------------------
# 3. Графік 1: Нормовані ДС у прямокутній системі координат θ ∈ [-90°, +90°]
# ---------------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(21 / 2.54, 13.6 / 2.54))
ax1.plot(steps, FH, linewidth=1.35, color="blue", label="$|F_H(\\theta)| = |F_{1H}(\\theta)|$ (площина H)")
ax1.plot(steps, FE, linewidth=1.2, color="red", label="$|F_E(\\theta)| = |F_{EC}(\\theta)|$ (площина E)")
ax1.axhline(0.7071, color="black", linestyle="--", linewidth=0.65, alpha=0.75, label="Рівень половинної потужності (0,707)")

if seg_H:
    sh = seg_H[0]
    ax1.plot([sh["left_deg"], sh["right_deg"]], [0.7071, 0.7071], 'bo', markersize=4.5)
    ax1.plot([sh["left_deg"], sh["left_deg"]], [0, 0.7071], 'b--', linewidth=0.55, alpha=0.7)
    ax1.plot([sh["right_deg"], sh["right_deg"]], [0, 0.7071], 'b--', linewidth=0.55, alpha=0.7)
    ax1.annotate(f'H: $2\\theta_{{0.707}} = {sh["width_deg"]:.2f}^\\circ$\n($\\pm {sh["right_deg"]:.2f}^\\circ$)',
                 xy=(sh["right_deg"], 0.7071), xytext=(15.5, 0.85),
                 arrowprops=dict(arrowstyle='->', color='blue', lw=0.85),
                 fontsize=7.3, color='blue', bbox=bbox_lbl)

main_e = min(seg_E, key=lambda s: abs(s["peak_deg"]))
ax1.plot([main_e["left_deg"], main_e["right_deg"]], [0.7071, 0.7071], 'ro', markersize=4.5)
ax1.plot([main_e["left_deg"], main_e["left_deg"]], [0, 0.7071], 'r--', linewidth=0.55, alpha=0.8)
ax1.plot([main_e["right_deg"], main_e["right_deg"]], [0, 0.7071], 'r--', linewidth=0.55, alpha=0.8)
ax1.annotate(f'Гол. пелюстка E ($\\theta={main_e["peak_deg"]:.2f}^\\circ$):\n$2\\theta_{{0.707}} = {main_e["width_deg"]:.2f}^\\circ$',
             xy=(main_e["left_deg"], 0.7071), xytext=(-46.0, 0.40),
             arrowprops=dict(arrowstyle='->', color='red', lw=0.85),
             fontsize=7.2, color='red', bbox=bbox_lbl)

for seg in seg_E:
    if seg is main_e:
        continue
    if seg["peak_deg"] > 0:
        ax1.plot([seg["left_deg"], seg["right_deg"]], [0.7071, 0.7071], 'ro', markersize=4)
        ax1.annotate(f'Дифр. ($\\theta=+{seg["peak_deg"]:.2f}^\\circ$):\n$\\Delta\\theta_{{0.707}} = {seg["width_deg"]:.2f}^\\circ$',
                     xy=(seg["peak_deg"], 1.0), xytext=(63.5, 0.86),
                     arrowprops=dict(arrowstyle='->', color='darkred', lw=0.8),
                     fontsize=6.9, color='darkred', bbox=bbox_lbl)
    else:
        ax1.plot([seg["right_deg"]], [0.7071], 'ro', markersize=4)
        ax1.annotate(f'Дифр. ($\\theta={seg["peak_deg"]:.2f}^\\circ$):\n$\\Delta\\theta_{{0.707}} = {seg["width_deg"]:.2f}^\\circ$',
                     xy=(seg["peak_deg"], 1.0), xytext=(-58.5, 0.86),
                     arrowprops=dict(arrowstyle='->', color='darkred', lw=0.8),
                     fontsize=6.9, color='darkred', bbox=bbox_lbl)

ax1.plot(side_x_E, side_y_E, "o", markersize=4.0, color="darkred", label="$\\theta_{max}$ (бокові пелюстки $F_E$)")
ax1.plot(min_x_E, min_y_E, "x", markersize=5.2, color="black", label="$\\theta_{min}$ (нулі $F_E$)")
ax1.axvline(0.0, color="gray", linestyle="-", linewidth=0.5, alpha=0.6)

ax1.set_title(f"Нормовані ДС ХвЩА (Варіант {variant}: поперечні щілини, N={N}, d={d_cm} см, λ={lam_cm} см)", fontsize=10.0, pad=44)
ax1.set_xlabel('θ°', fontsize=10)
ax1.set_ylabel('$|F_H(\\theta)|, |F_E(\\theta)|$', fontsize=10)
ax1.set_xticks(numpy.arange(-90, 95, 5))
ax1.set_yticks(numpy.arange(0, 1.1, 0.1))
ax1.tick_params(labelsize=7)
ax1.set_ylim(-0.03, 1.06)
ax1.set_xlim(-91, 91)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, fontsize=7.2, framealpha=0.95)
ax1.grid(which='both', linestyle='--', linewidth=0.3, color='gray')
fig1.tight_layout()
fig1.savefig("ДС ХвЩА у площині H та E (лінійна), лабораторна 5.jpg", dpi=600)
plt.close(fig1)

# ---------------------------------------------------------------------------
# 4. Графік 2: Радіальна (полярна) ДС у передній напівплощині θ ∈ [-90°, +90°]
# ---------------------------------------------------------------------------
fig2 = plt.figure(figsize=(20 / 2.54, 11.8 / 2.54))
ax2 = fig2.add_subplot(111, projection='polar')
ax2.plot(thetas, FH, linewidth=1.15, color="blue", label="$|F_H(\\theta)|$ (площина H)")
ax2.plot(thetas, FE, linewidth=1.15, color="red", label="$|F_E(\\theta)|$ (площина E)")

ax2.scatter(numpy.radians(side_x_E), side_y_E, color="darkred", s=18, zorder=5, label="Бокові пелюстки $F_E$")
ax2.scatter(numpy.radians(princ_x_E), princ_y_E, color="red", marker="^", s=30, zorder=6, label="Гол. та дифр. пелюстки $F_E$")

ax2.set_theta_zero_location("N")
ax2.set_theta_direction(-1)
ax2.set_thetamin(-90)
ax2.set_thetamax(90)
ax2.set_thetagrids(range(-90, 91, 10))
ax2.set_title(f"Радіальна ДС ХвЩА у площинах H та E (Варіант {variant}: вид №{ant_id}, λ={lam_cm} см)", fontsize=10.2, pad=16)
ax2.set_rlabel_position(90)
ax2.tick_params(axis='y', labelsize=7.5)
ax2.grid(True, linestyle='--', linewidth=0.3)
for lbl in ax2.get_xticklabels():
    lbl.set_fontsize(7.5)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8.0, framealpha=0.95)
fig2.savefig("ДС ХвЩА у площині H та E (полярна), лабораторна 5.jpg", dpi=600, bbox_inches='tight')
plt.close(fig2)
