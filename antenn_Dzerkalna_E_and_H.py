import numpy
import matplotlib.pyplot as plt
import math
from scipy.special import jv

# Початкові дані з Таблиці 7 (дзеркальна антена — параболоїд обертання)
# Довжина хвилі λ [см]
lambd_cm = [3.0, 3.2, 3.4, 3.5, 3.65, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 4.45,
            3.0, 3.0, 2.8, 2.8, 3.1, 3.1, 3.6, 3.4, 2.5, 3.2, 3.3, 3.4]

# Діаметр дзеркала D [м]
D_m = [0.8, 0.9, 1.0, 1.1, 1.2, 0.5, 0.5, 0.6, 0.6, 0.7, 0.6, 0.7, 1.2,
       0.6, 0.8, 1.1, 0.7, 1.0, 1.3, 1.35, 1.4, 0.9, 1.2, 1.3, 1.4]

# Фокусна відстань f [м]
f_m = [0.4, 0.4, 0.45, 0.45, 0.45, 0.25, 0.2, 0.25, 0.3, 0.3, 0.2, 0.4, 0.4,
       0.25, 0.3, 0.25, 0.3, 0.3, 0.4, 0.3, 0.4, 0.25, 0.3, 0.35, 0.4]

variant = 9

# ---------------------------------------------------------------------------
# 1. Вхідні дані та базові геометричні/електродинамічні розрахунки (кроки 1-4)
# ---------------------------------------------------------------------------
lam_cm = lambd_cm[variant - 1]
lambd = lam_cm / 100.0                      # довжина хвилі [м]
D = D_m[variant - 1]                        # діаметр дзеркала [м]
f = f_m[variant - 1]                        # фокусна відстань [м]

c = 299792458.0
freq = c / lambd                            # робоча частота [Гц]
k = (2.0 * numpy.pi) / lambd                # крок 1: хвильове число [рад/м]
R0 = D / 2.0                                # крок 2: радіус дзеркала [м]
p = 2.0 * f                                 # крок 3: подвоєна фокусна відстань (параметр ПО) [м]
v = 3.5 * (R0 / p)                          # крок 4: параметр v
a_v = 1.5 * v                               # 1.5 * v

# Додаткові геометричні та енергетичні параметри дзеркала (методичний посібник)
h_depth = (D ** 2) / (16.0 * f)             # глибина дзеркала h (7.5) [м]
psi0 = 2.0 * math.atan(R0 / (2.0 * f))      # половина кута розкриву ψ0 (7.4) [рад]
Sp = math.pi * (R0 ** 2)                    # геометрична площа розкриву [м^2]

# П'єдестали амплітудного розподілу (7.25)-(7.26)
T_E = (math.cos(psi0 / 2.0) ** 2) * math.cos(psi0) * math.sin((math.pi / 2.0) * math.cos(psi0))
T_H = (math.cos(psi0 / 2.0) ** 2) * math.sin((math.pi / 2.0) * math.cos(psi0))
T_avg = 0.5 * (T_E + T_H)

# Апертурний КВП (7.31, 7.32), ККД "переливання" (7.35), КСД (7.30) і КП (7.33)
nu_A_curr = 7.5 * ((R0 / p) ** 2) / ((1.0 + (R0 / p) ** 2) ** 4)
nu_A_aper = 0.75 * ((1.0 + T_avg) ** 2) / (1.0 + T_avg + T_avg ** 2)
eta_p = 1.0 - (5.0 / 8.0) * (math.cos(psi0) ** 3) - (3.0 / 8.0) * (math.cos(psi0) ** 5)
nu_rez = nu_A_curr * eta_p
Dm = (4.0 * math.pi / (lambd ** 2)) * Sp * nu_A_curr
Gm = Dm * eta_p

# Допуски на виготовлення та встановлення опромінювача (7.36)-(7.39)
delta_rho = lambd / 32.0
z_s = lambd / (8.0 * (1.0 - math.cos(psi0)))
x_s = (65.0 * lambd / D) * R0 / (60.0 * math.sin(psi0))

print(f"Варіант №{variant}")
print(f"Довжина хвилі λ = {lam_cm:.2f} см ({lambd:.4f} м), частота f_роб = {freq / 1e9:.3f} ГГц")
print(f"Діаметр дзеркала D = {D:.2f} м (D/λ = {D / lambd:.2f}), фокусна відстань f = {f:.2f} м")
print(f"1. Хвильове число k = {k:.3f} рад/м (k·R0 = {k * R0:.3f})")
print(f"2. Радіус розкриву R0 = {R0:.3f} м")
print(f"3. Параметр параболоїда p = 2f = {p:.3f} м (R0/p = {R0 / p:.3f})")
print(f"4. Параметр v = 3.5·(R0/p) = {v:.4f}, 1.5·v = {a_v:.4f}")
print(f"Глибина дзеркала h = {h_depth * 100:.2f} см, половина кута розкриву ψ0 = {math.degrees(psi0):.2f}°")
print(f"П'єдестали: T_E = {T_E:.4f}, T_H = {T_H:.4f}")
print(f"КВП ν_A (7.31) = {nu_A_curr:.4f}, ν_A (7.32) = {nu_A_aper:.4f}, ККД переливання η_п = {eta_p:.4f}")
print(f"КСД D_m = {Dm:.1f} ({10 * math.log10(Dm):.2f} дБ), КП G_m = {Gm:.1f} ({10 * math.log10(Gm):.2f} дБ)")
print(f"Допуски: Δρ ≤ {delta_rho * 1000:.3f} мм, z_s ≤ {z_s * 1000:.2f} мм, x_s ≤ {x_s * 1000:.2f} мм")

# ---------------------------------------------------------------------------
# 2. Розрахунок нормованих ДС за формулами (7.16) та (7.17) для θ ∈ [0°, 90°]
#    (ДС симетрична відносно θ = 0°, тому будується в першому квадранті)
# ---------------------------------------------------------------------------
thetas = numpy.arange(0.0, numpy.pi / 2.0 + 1e-9, 0.00001)
steps = numpy.degrees(thetas)
u = k * R0 * numpy.sin(thetas)
cos2 = numpy.cos(thetas / 2.0) ** 2

norm_denom = 0.74 * (jv(1, v) / v) + 0.13

# Перший доданок: (v*J1(v)*J0(u) - u*J1(u)*J0(v)) / (v^2 - u^2)
term1 = numpy.empty_like(u)
m1 = numpy.abs(v ** 2 - u ** 2) < 1e-8
term1[m1] = 0.5 * (jv(0, v) ** 2 + jv(1, v) ** 2)
term1[~m1] = (v * jv(1, v) * jv(0, u[~m1]) - u[~m1] * jv(1, u[~m1]) * jv(0, v)) / (v ** 2 - u[~m1] ** 2)

# Другий доданок: J1(u) / u
term2 = numpy.empty_like(u)
m2 = numpy.abs(u) < 1e-10
term2[m2] = 0.5
term2[~m2] = jv(1, u[~m2]) / u[~m2]

# Третій доданок: (u*J1(u)*J2(1.5v) - 1.5v*J1(1.5v)*J2(u)) / ((1.5v)^2 - u^2)
term3 = numpy.empty_like(u)
m3 = numpy.abs(a_v ** 2 - u ** 2) < 1e-8
term3[m3] = 0.5 * (jv(1, a_v) ** 2 - jv(0, a_v) * jv(2, a_v) - (2.0 / a_v) * jv(1, a_v) * jv(2, a_v))
term3[~m3] = (u[~m3] * jv(1, u[~m3]) * jv(2, a_v) - a_v * jv(1, a_v) * jv(2, u[~m3])) / (a_v ** 2 - u[~m3] ** 2)

# Нормовані ДС у площинах H (7.17, знак «-») та E (7.16, знак «+»)
FH = numpy.abs(cos2 * (0.74 * term1 + 0.26 * term2 - 0.25 * term3) / norm_denom)
FE = numpy.abs(cos2 * (0.74 * term1 + 0.26 * term2 + 0.25 * term3) / norm_denom)

# ---------------------------------------------------------------------------
# 3. Аналіз ДС: ширина головної пелюстки на рівні 0.707, нулі та бокові пелюстки
# ---------------------------------------------------------------------------
def analyze_pattern(F_arr, deg_arr):
    idx_h = int(numpy.where(F_arr <= 0.70710678)[0][0])
    sgp = 2.0 * deg_arr[idx_h]
    f_s = F_arr[idx_h]
    min_idx = numpy.where((F_arr[1:-1] < F_arr[:-2]) & (F_arr[1:-1] < F_arr[2:]))[0] + 1
    max_idx = numpy.where((F_arr[1:-1] > F_arr[:-2]) & (F_arr[1:-1] > F_arr[2:]))[0] + 1
    return sgp, f_s, deg_arr[max_idx], F_arr[max_idx], deg_arr[min_idx], F_arr[min_idx]

SGP_H, fS_H, max_x_H, max_y_H, min_x_H, min_y_H = analyze_pattern(FH, steps)
SGP_E, fS_E, max_x_E, max_y_E, min_x_E, min_y_E = analyze_pattern(FE, steps)

print(f"\nШирина головної пелюстки на рівні половинної потужності (0,707):")
print(f"  Площина H: 2θ_0.707H = {SGP_H:.2f}° (θ_0.707H = {SGP_H / 2:.2f}°)")
print(f"  Площина E: 2θ_0.707E = {SGP_E:.2f}° (θ_0.707E = {SGP_E / 2:.2f}°)")
print(f"Ширина головної пелюстки по перших нулях:")
print(f"  Площина H: 2θ_0H = {2 * min_x_H[0]:.2f}° (θ_01H = {min_x_H[0]:.2f}°)")
print(f"  Площина E: 2θ_0E = {2 * min_x_E[0]:.2f}° (θ_01E = {min_x_E[0]:.2f}°)")
print(f"Рівень першої бокової пелюстки:")
print(f"  Площина H: {max_y_H[0]:.4f} ({20 * math.log10(max_y_H[0]):.2f} дБ) при θ = {max_x_H[0]:.2f}°")
print(f"  Площина E: {max_y_E[0]:.4f} ({20 * math.log10(max_y_E[0]):.2f} дБ) при θ = {max_x_E[0]:.2f}°")

print(f"\nВсього нулів у (0°, 90°): H — {len(min_x_H)}, E — {len(min_x_E)}")
print("\nТабл. 1 - Аналіз ДС дзеркальної антени у площинах H та E (перші 10 нулів і бокових пелюсток)")
print("-" * 71)
print("| № | θminH, ° | θminE, ° | θmaxH, ° |  FH(θ) (дБ)   | θmaxE, ° |  FE(θ) (дБ)   |")
print("-" * 71)
for i in range(min(10, len(min_x_H), len(max_x_H))):
    db_h = 20.0 * math.log10(max_y_H[i])
    db_e = 20.0 * math.log10(max_y_E[i])
    print(f"|{i+1:^3d}|{min_x_H[i]:^10.2f}|{min_x_E[i]:^10.2f}|{max_x_H[i]:^10.2f}|{max_y_H[i]:.4f} ({db_h:6.2f})|{max_x_E[i]:^10.2f}|{max_y_E[i]:.4f} ({db_e:6.2f})|")
print("-" * 71)

bbox_lbl = dict(boxstyle='round,pad=0.22', fc='white', ec='#cccccc', lw=0.5, alpha=0.92)

# ---------------------------------------------------------------------------
# 4. Графік 1: Лінійна ДС у першому квадранті θ ∈ [0°, 90°]
# ---------------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(20 / 2.54, 12 / 2.54))
ax1.plot(steps, FH, linewidth=1.1, color="blue", label="$|F_H(\\theta)|$ (площина H)")
ax1.plot(steps, FE, linewidth=1.1, color="red", label="$|F_E(\\theta)|$ (площина E)")

ax1.plot(SGP_H / 2, fS_H, 'bo', markersize=4.5, label=f"Рівень 0,707 у площині H ($\\theta={SGP_H/2:.2f}^\\circ$)")
ax1.plot(SGP_E / 2, fS_E, 'ro', markersize=4.5, label=f"Рівень 0,707 у площині E ($\\theta={SGP_E/2:.2f}^\\circ$)")

ax1.plot([0, SGP_E / 2], [fS_E, fS_E], 'k--', linewidth=0.55)
ax1.plot([SGP_H / 2, SGP_H / 2], [0, fS_H], 'b--', linewidth=0.55)
ax1.plot([SGP_E / 2, SGP_E / 2], [0, fS_E], 'r--', linewidth=0.55)

ax1.annotate(f'H: (0,707; {SGP_H / 2:.2f}°)\n$2\\theta_{{0.707H}} = {SGP_H:.2f}^\\circ$',
             xy=(SGP_H / 2, fS_H), xytext=(11.0, 0.80),
             arrowprops=dict(arrowstyle='->', color='blue', lw=0.85),
             fontsize=7.5, color='blue', bbox=bbox_lbl)
ax1.annotate(f'E: (0,707; {SGP_E / 2:.2f}°)\n$2\\theta_{{0.707E}} = {SGP_E:.2f}^\\circ$',
             xy=(SGP_E / 2, fS_E), xytext=(11.0, 0.56),
             arrowprops=dict(arrowstyle='->', color='red', lw=0.85),
             fontsize=7.5, color='red', bbox=bbox_lbl)

ax1.plot(max_x_H, max_y_H, "o", markersize=3.2, color="navy", label="$\\theta_{max}$ (бокові пелюстки H)")
ax1.plot(max_x_E, max_y_E, "o", markersize=3.2, color="darkred", label="$\\theta_{max}$ (бокові пелюстки E)")
ax1.plot(min_x_H, min_y_H, "x", markersize=4.2, color="blue", label="$\\theta_{min}$ (нулі H)")
ax1.plot(min_x_E, min_y_E, "x", markersize=4.2, color="red", label="$\\theta_{min}$ (нулі E)")

ax1.set_title(f"Нормовані ДС дзеркальної антени у площинах H та E (Варіант {variant}: λ={lam_cm} см, D={D} м, f={f} м)", fontsize=9.5)
ax1.set_xlabel('θ°', fontsize=10)
ax1.set_ylabel('$|F_H(\\theta)|, |F_E(\\theta)|$', fontsize=10)
ax1.set_xticks(numpy.arange(0, 95, 5))
ax1.set_yticks(numpy.arange(0, 1.1, 0.1))
ax1.tick_params(labelsize=7.5)
ax1.set_ylim(-0.02, 1.04)
ax1.set_xlim(0, 90.5)
ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
ax1.grid(which='both', linestyle='--', linewidth=0.3, color='gray')
fig1.tight_layout()
fig1.savefig("ДС ДзА у площині H та E (лінійна), лабораторна 7.jpg", dpi=600)
plt.close(fig1)

# ---------------------------------------------------------------------------
# 5. Графік 2: Деталізована лінійна ДС в області головної та перших бокових пелюсток [0°, 20°]
# ---------------------------------------------------------------------------
mask_z = steps <= 20.5
fig2, ax2 = plt.subplots(figsize=(20 / 2.54, 12 / 2.54))
ax2.plot(steps[mask_z], FH[mask_z], linewidth=1.3, color="blue", label="$|F_H(\\theta)|$ (площина H)")
ax2.plot(steps[mask_z], FE[mask_z], linewidth=1.3, color="red", label="$|F_E(\\theta)|$ (площина E)")

ax2.plot(SGP_H / 2, fS_H, 'bo', markersize=5.0, label="Рівень 0,707 у площині H")
ax2.plot(SGP_E / 2, fS_E, 'ro', markersize=5.0, label="Рівень 0,707 у площині E")

ax2.plot([0, SGP_E / 2], [fS_E, fS_E], 'k--', linewidth=0.6)
ax2.plot([SGP_H / 2, SGP_H / 2], [0, fS_H], 'b--', linewidth=0.6)
ax2.plot([SGP_E / 2, SGP_E / 2], [0, fS_E], 'r--', linewidth=0.6)

ax2.annotate(f'H: (0,707; {SGP_H / 2:.2f}°)\n$2\\theta_{{0.707H}} = {SGP_H:.2f}^\\circ$',
             xy=(SGP_H / 2, fS_H), xytext=(3.6, 0.81),
             arrowprops=dict(arrowstyle='->', color='blue', lw=0.85),
             fontsize=7.8, color='blue', bbox=bbox_lbl)
ax2.annotate(f'E: (0,707; {SGP_E / 2:.2f}°)\n$2\\theta_{{0.707E}} = {SGP_E:.2f}^\\circ$',
             xy=(SGP_E / 2, fS_E), xytext=(3.6, 0.60),
             arrowprops=dict(arrowstyle='->', color='red', lw=0.85),
             fontsize=7.8, color='red', bbox=bbox_lbl)

mxH_z = max_x_H[max_x_H <= 20.0]
myH_z = max_y_H[max_x_H <= 20.0]
mxE_z = max_x_E[max_x_E <= 20.0]
myE_z = max_y_E[max_x_E <= 20.0]
mnH_z = min_x_H[min_x_H <= 20.0]
mnyH_z = min_y_H[min_x_H <= 20.0]
mnE_z = min_x_E[min_x_E <= 20.0]
mnyE_z = min_y_E[min_x_E <= 20.0]

ax2.plot(mxH_z, myH_z, "o", markersize=4.2, color="navy", label="$\\theta_{max}$ (бокові пелюстки H)")
ax2.plot(mxE_z, myE_z, "o", markersize=4.2, color="darkred", label="$\\theta_{max}$ (бокові пелюстки E)")
ax2.plot(mnH_z, mnyH_z, "x", markersize=5.5, color="blue", label="$\\theta_{min}$ (нулі H)")
ax2.plot(mnE_z, mnyE_z, "x", markersize=5.5, color="red", label="$\\theta_{min}$ (нулі E)")

ax2.annotate(f'1-ша БП H:\n{myH_z[0]:.4f} ({mxH_z[0]:.2f}°)',
             xy=(mxH_z[0], myH_z[0]), xytext=(5.6, 0.25),
             arrowprops=dict(arrowstyle='->', color='navy', lw=0.8),
             fontsize=7.3, color='navy', bbox=bbox_lbl)
ax2.annotate(f'1-ша БП E:\n{myE_z[0]:.4f} ({mxE_z[0]:.2f}°)',
             xy=(mxE_z[0], myE_z[0]), xytext=(8.8, 0.17),
             arrowprops=dict(arrowstyle='->', color='darkred', lw=0.8),
             fontsize=7.3, color='darkred', bbox=bbox_lbl)

ax2.set_title(f"Деталізована ДС дзеркальної антени в області головної пелюстки θ ∈ [0°, 20°] (Варіант {variant})", fontsize=9.8)
ax2.set_xlabel('θ°', fontsize=10)
ax2.set_ylabel('$|F_H(\\theta)|, |F_E(\\theta)|$', fontsize=10)
ax2.set_xticks(numpy.arange(0, 21, 1))
ax2.set_yticks(numpy.arange(0, 1.1, 0.1))
ax2.tick_params(labelsize=7.5)
ax2.set_ylim(-0.02, 1.04)
ax2.set_xlim(0, 20.2)
ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
ax2.grid(which='both', linestyle='--', linewidth=0.3, color='gray')
fig2.tight_layout()
fig2.savefig("ДС ДзА у площині H та E (деталізована), лабораторна 7.jpg", dpi=600)
plt.close(fig2)

# ---------------------------------------------------------------------------
# 6. Графік 3: Радіальна (полярна) ДС у передній напівплощині θ ∈ [-90°, +90°]
# ---------------------------------------------------------------------------
fig3 = plt.figure(figsize=(20 / 2.54, 11.4 / 2.54))
ax3 = fig3.add_subplot(111, projection='polar')
ax3.plot(thetas, FH, linewidth=1.1, color="blue", label="$|F_H(\\theta)|$")
ax3.plot(thetas, FE, linewidth=1.1, color="red", label="$|F_E(\\theta)|$")
ax3.plot(-thetas, FH, linewidth=1.1, color="blue", alpha=0.85)
ax3.plot(-thetas, FE, linewidth=1.1, color="red", alpha=0.85)

ax3.scatter(numpy.radians(max_x_H[:6]), max_y_H[:6], color="navy", s=16, zorder=5, label="Макс. $F_H$")
ax3.scatter(numpy.radians(max_x_E[:6]), max_y_E[:6], color="darkred", s=16, zorder=5, label="Макс. $F_E$")

ax3.set_theta_zero_location("N")
ax3.set_theta_direction(-1)
ax3.set_thetamin(-90)
ax3.set_thetamax(90)
ax3.set_thetagrids(range(-90, 91, 10))
ax3.set_title(f"Радіальна ДС дзеркальної антени у площинах H та E (Варіант {variant}: D={D} м, f={f} м, λ={lam_cm} см)", fontsize=10.0, pad=14)
ax3.set_rlabel_position(90)
ax3.tick_params(axis='y', labelsize=7.5)
ax3.grid(True, linestyle='--', linewidth=0.3)
for lbl in ax3.get_xticklabels():
    lbl.set_fontsize(7.5)
ax3.legend(loc="upper right", bbox_to_anchor=(1.22, 0.95), fontsize=8)
fig3.savefig("ДС ДзА у площині H та E (полярна), лабораторна 7.jpg", dpi=600, bbox_inches='tight')
plt.close(fig3)
