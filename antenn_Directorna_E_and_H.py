import numpy
import matplotlib.pyplot as plt
import math

# Початкові дані з Таблиці 2 (пірамідальна рупорна антена)
# Довжина хвилі λ [см]
lambd_cm = [
    2.5,
    2.6,
    2.7,
    2.8,
    2.9,
    3.0,
    3.1,
    3.2,
    3.3,
    3.4,
    3.5,
    3.6,
    3.7,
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
    3.0,
    3.0,
]

# Розміри розкриву рупора ap x bp [см]
ap_cm = [
    10,
    11,
    12,
    13,
    14,
    12,
    11,
    13,
    12,
    13,
    14,
    15,
    16,
    10,
    12,
    14,
    10,
    10,
    10,
    12,
    14,
    10,
    12,
    14,
    10,
]
bp_cm = [
    10,
    11,
    12,
    13,
    14,
    12,
    11,
    13,
    12,
    13,
    14,
    15,
    16,
    12,
    14,
    16,
    14,
    16,
    16,
    16,
    16,
    14,
    16,
    16,
    16,
]

variant = 9

lambd = lambd_cm[variant - 1] / 100.0  # довжина хвилі [м]
ap = ap_cm[variant - 1] / 100.0  # розмір розкриву в площині H [м]
bp = bp_cm[variant - 1] / 100.0  # розмір розкриву в площині E [м]

c = 299792458
f = c / lambd  # робоча частота [Гц]
k = (2 * numpy.pi) / lambd  # хвильове число [рад/м]

print(f"Варіант №{variant}")
print(f"Довжина хвилі λ = {lambd_cm[variant - 1]:.1f} см ({lambd:.4f} м)")
print(f"Робоча частота f = {f / 1e9:.3f} ГГц")
print(
    f"Розмір розкриву рупора ap x bp = {ap_cm[variant - 1]} x {bp_cm[variant - 1]} см ({ap:.2f} x {bp:.2f} м)"
)
print(f"Хвильове число k = {k:.3f} рад/м")
print(f"Відносні розміри розкриву: ap/λ = {ap / lambd:.4f}, bp/λ = {bp / lambd:.4f}")

# ---------------------------------------------------------------------------
# 1. Чисельний розрахунок нормованих ДС за формулами (3.41) та (3.42)
# ---------------------------------------------------------------------------
F1 = [1.0]  # F1E(θ) = F1H(θ) = (1 + cos(θ)) / 2 (елемент Гюйгенса)
FCE = [1.0]  # Основний множник у площині E
FCH = [1.0]  # Основний множник у площині H
FE = [1.0]  # Результуюча нормована ДС у площині E (3.42)
FH = [1.0]  # Результуюча нормована ДС у площині H (3.41)
steps = [0.0]

SGP_H = 0.0
SGP_E = 0.0
fS_H = 0.0
fS_E = 0.0
found_H = False
found_E = False

max_x_FH, max_y_FH = [], []
max_x_FE, max_y_FE = [], []
min_x_FH, min_y_FH = [], []
min_x_FE, min_y_FE = [], []

for teta in numpy.arange(0.00005, numpy.pi / 2, 0.00005):
    sin_t = numpy.sin(teta)
    cos_t = numpy.cos(teta)

    f1_val = (1.0 + cos_t) / 2.0

    # Площина E: формула (3.42)
    u_e = (numpy.pi * bp / lambd) * sin_t
    fce_val = abs(numpy.sin(u_e) / u_e)
    fe_val = f1_val * fce_val

    # Площина H: формула (3.41)
    u_h = (numpy.pi * ap / lambd) * sin_t
    denom_h = 1.0 - (2.0 * ap / lambd * sin_t) ** 2
    if abs(denom_h) < 1e-8:
        fch_val = numpy.pi / 4.0  # розкриття невизначеності 0/0 за правилом Лопіталя
    else:
        fch_val = abs(numpy.cos(u_h) / denom_h)
    fh_val = f1_val * fch_val

    F1.append(f1_val)
    FCE.append(fce_val)
    FCH.append(fch_val)
    FE.append(fe_val)
    FH.append(fh_val)

    deg = math.degrees(teta)
    steps.append(deg)

    # Ширина головної пелюстки на рівні половинної потужності (0.707)
    if not found_H and fh_val <= 0.7071:
        SGP_H = 2.0 * deg
        fS_H = fh_val
        found_H = True

    if not found_E and fe_val <= 0.7071:
        SGP_E = 2.0 * deg
        fS_E = fe_val
        found_E = True

# Пошук точних чисельних екстремумів (максимумів бокових пелюсток та нулів)
for i in range(1, len(FH) - 1):
    if FH[i] > FH[i - 1] and FH[i] > FH[i + 1]:
        max_x_FH.append(steps[i])
        max_y_FH.append(FH[i])
    if FE[i] > FE[i - 1] and FE[i] > FE[i + 1]:
        max_x_FE.append(steps[i])
        max_y_FE.append(FE[i])

    if FH[i] < FH[i - 1] and FH[i] < FH[i + 1]:
        min_x_FH.append(steps[i])
        min_y_FH.append(FH[i])
    if FE[i] < FE[i - 1] and FE[i] < FE[i + 1]:
        min_x_FE.append(steps[i])
        min_y_FE.append(FE[i])

# Наближені оцінки з методичного посібника: формули (3.43), (3.44), (3.45)
SGP_E_approx = 53.0 * lambd / bp
SGP_H_approx = 80.0 * lambd / ap
Dm_opt = 0.52 * (4.0 * numpy.pi / (lambd**2)) * ap * bp

print(f"\nШирина головної пелюстки за ДС (рівень 0.707):")
print(
    f"  Площина H: 2θ_0.707H = {SGP_H:.2f}\u00b0 (за формулою 3.44 для оптим. рупора: {SGP_H_approx:.2f}\u00b0)"
)
print(
    f"  Площина E: 2θ_0.707E = {SGP_E:.2f}\u00b0 (за формулою 3.43 для оптим. рупора: {SGP_E_approx:.2f}\u00b0)"
)
print(
    f"Рівень 1-ї бокової пелюстки в площині H = {max_y_FH[0]:.4f} ({20 * math.log10(max_y_FH[0]):.2f} дБ)"
)
print(
    f"Рівень 1-ї бокової пелюстки в площині E = {max_y_FE[0]:.4f} ({20 * math.log10(max_y_FE[0]):.2f} дБ)"
)
print(
    f"Оцінка КСД оптимального рупора (ν_A = 0.52): D_m = {Dm_opt:.2f} ({10 * math.log10(Dm_opt):.2f} дБ)"
)

# ---------------------------------------------------------------------------
# 2. Таблиця точного чисельного аналізу ДС (як у прикладі ЛР №1)
# ---------------------------------------------------------------------------
len_value = [len(max_x_FH), len(max_x_FE), len(min_x_FH), len(min_x_FE)]
print(
    "\nТабл. 1 - Точний чисельний аналіз ДС пірамідальної рупорної антени в площинах H та E"
)
print("-" * 55)
print("| № | θminH | θminE | θmaxH |  FH(θ) | θmaxE |  FE(θ) |")
print("-" * 55)
for i in range(0, max(len_value)):
    v1 = f"{i + 1:^3d}"
    v2 = f"{min_x_FH[i]:^7.2f}" if i < len(min_x_FH) else "   -   "
    v3 = f"{min_x_FE[i]:^7.2f}" if i < len(min_x_FE) else "   -   "
    v4 = f"{max_x_FH[i]:^7.2f}" if i < len(max_x_FH) else "   -   "
    h4 = f"{max_y_FH[i]:^8.4f}" if i < len(max_y_FH) else "   -    "
    v5 = f"{max_x_FE[i]:^7.2f}" if i < len(max_x_FE) else "   -   "
    h5 = f"{max_y_FE[i]:^8.4f}" if i < len(max_y_FE) else "   -    "
    print(f"|{v1}|{v2}|{v3}|{v4}|{h4}|{v5}|{h5}|")
print("-" * 55)

# ---------------------------------------------------------------------------
# 3. Покроковий аналітичний розрахунок за методикою п. 3.7.1 та 3.7.2
# ---------------------------------------------------------------------------
print("\nТабл. 2 - Покроковий аналітичний розрахунок за п. 3.7.1 (площина E)")
print("  Точка   |  θ, °  | |FCE(θ)| | |F1E(θ)| | |FE(θ)|")
print("-" * 50)
print(f"  θ = 0°  |  0.00  |  1.0000  |  1.0000  | 1.0000")
n = 1
while n * lambd / bp <= 1.0:
    th0 = math.degrees(math.asin(n * lambd / bp))
    f1_0 = (1.0 + math.cos(math.radians(th0))) / 2.0
    print(f"  θ_0{n}    | {th0:6.2f} |  0.0000  |  {f1_0:.4f}  | 0.0000")
    if (2 * n + 1) / 2.0 * lambd / bp <= 1.0:
        thm = math.degrees(math.asin((2 * n + 1) / 2.0 * lambd / bp))
        fce_m = 2.0 / ((2 * n + 1) * math.pi)
        f1_m = (1.0 + math.cos(math.radians(thm))) / 2.0
        print(
            f"  θ_m{n}    | {thm:6.2f} |  {fce_m:.4f}  |  {f1_m:.4f}  | {fce_m * f1_m:.4f}"
        )
    n += 1
fce_90 = abs(math.sin(math.pi * bp / lambd) / (math.pi * bp / lambd))
print(f"  θ = 90° | 90.00  |  {fce_90:.4f}  |  0.5000  | {fce_90 * 0.5:.4f}")

print("\nТабл. 3 - Покроковий аналітичний розрахунок за п. 3.7.2 (площина H)")
print("  Точка   |  θ, °  | |FCH(θ)| | |F1H(θ)| | |FH(θ)|")
print("-" * 50)
print(f"  θ = 0°  |  0.00  |  1.0000  |  1.0000  | 1.0000")
n = 1
while (2 * n + 1) / 2.0 * lambd / ap <= 1.0:
    th0 = math.degrees(math.asin((2 * n + 1) / 2.0 * lambd / ap))
    f1_0 = (1.0 + math.cos(math.radians(th0))) / 2.0
    print(f"  θ_0{n}    | {th0:6.2f} |  0.0000  |  {f1_0:.4f}  | 0.0000")
    if (n + 1) * lambd / ap <= 1.0:
        thm = math.degrees(math.asin((n + 1) * lambd / ap))
        fch_m = 1.0 / abs(1.0 - (2 * (n + 1)) ** 2)
        f1_m = (1.0 + math.cos(math.radians(thm))) / 2.0
        print(
            f"  θ_m{n}    | {thm:6.2f} |  {fch_m:.4f}  |  {f1_m:.4f}  | {fch_m * f1_m:.4f}"
        )
    n += 1
fch_90 = abs(math.cos(math.pi * ap / lambd) / (1.0 - (2.0 * ap / lambd) ** 2))
print(f"  θ = 90° | 90.00  |  {fch_90:.4f}  |  0.5000  | {fch_90 * 0.5:.4f}")

# ---------------------------------------------------------------------------
# 4. Графік 1: Суміщені нормовані ДС у площинах H та E (прямокутна СК)
# ---------------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(20 / 2.54, 12 / 2.54))
ax1.plot(
    steps,
    F1,
    linewidth=0.8,
    linestyle="--",
    color="green",
    alpha=0.65,
    label="$|F_1(\\theta)|$ (елемент Гюйгенса)",
)
ax1.plot(steps, FH, linewidth=1.1, color="blue", label="$|F_H(\\theta)|$")
ax1.plot(steps, FE, linewidth=1.1, color="red", label="$|F_E(\\theta)|$")

ax1.plot(SGP_H / 2, fS_H, "bo", markersize=4.5, label="Рівень 0.707 у площині H")
ax1.plot(SGP_E / 2, fS_E, "ro", markersize=4.5, label="Рівень 0.707 у площині E")

ax1.annotate(
    f"H: ({fS_H:.3f}; {SGP_H / 2:.2f}\u00b0)",
    xy=(SGP_H / 2, fS_H),
    xytext=((SGP_H / 2) + 6, fS_H + 0.06),
    arrowprops=dict(arrowstyle="->", color="blue"),
    fontsize=7,
    color="blue",
)

ax1.annotate(
    f"E: ({fS_E:.3f}; {SGP_E / 2:.2f}\u00b0)",
    xy=(SGP_E / 2, fS_E),
    xytext=((SGP_E / 2) + 8, fS_E - 0.10),
    arrowprops=dict(arrowstyle="->", color="red"),
    fontsize=7,
    color="red",
)

ax1.plot([0, SGP_H / 2], [fS_H, fS_H], "k--", linewidth=0.5)
ax1.plot([SGP_E / 2, SGP_E / 2], [0, fS_E], "r--", linewidth=0.5)
ax1.plot([SGP_H / 2, SGP_H / 2], [0, fS_H], "b--", linewidth=0.5)

ax1.plot(
    max_x_FH, max_y_FH, "o", markersize=4, color="navy", label="$\\theta_{max}$ FH"
)
ax1.plot(
    max_x_FE, max_y_FE, "o", markersize=4, color="darkred", label="$\\theta_{max}$ FE"
)
ax1.plot(
    min_x_FH, min_y_FH, "x", markersize=5, color="blue", label="$\\theta_{min}$ FH"
)
ax1.plot(min_x_FE, min_y_FE, "x", markersize=5, color="red", label="$\\theta_{min}$ FE")

ax1.set_title(
    f"Нормовані ДС пірамідальної рупорної антени (Варіант {variant}: λ={lambd_cm[variant-1]} см, {ap_cm[variant-1]}×{bp_cm[variant-1]} см)",
    fontsize=10,
)
ax1.set_xlabel("θ\u00b0", fontsize=10)
ax1.set_ylabel("$|F_H(\\theta)|, |F_E(\\theta)|, |F_1(\\theta)|$", fontsize=10)
ax1.set_xticks(numpy.arange(0, 92, 2))
ax1.set_yticks(numpy.arange(0, 1.1, 0.1))
ax1.tick_params(labelsize=7)
ax1.set_ylim(-0.02, 1.03)
ax1.set_xlim(0, 90.5)
ax1.legend(loc="upper right", fontsize=7)
ax1.grid(which="both", linestyle="--", linewidth=0.3, color="gray")
fig1.tight_layout()
fig1.savefig("ДС у площині H та E, лабораторна 3.jpg", dpi=600)
plt.close(fig1)

# ---------------------------------------------------------------------------
# 5. Графік 2: Покрокова побудова ДС у площині E (аналог Рис. 3.8 методички)
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(20 / 2.54, 11 / 2.54))
ax2.plot(
    steps,
    F1,
    linewidth=1.0,
    color="green",
    label="$|F_{1E}(\\theta)| = (1+\\cos\\theta)/2$",
)
ax2.plot(
    steps,
    FCE,
    linewidth=1.0,
    color="black",
    label="$|F_{CE}(\\theta)|$ (основний множник)",
)
ax2.plot(
    steps,
    FE,
    linewidth=1.2,
    linestyle="--",
    color="red",
    label="$|F_E(\\theta)| = |F_{CE}(\\theta)| \\cdot |F_{1E}(\\theta)|$",
)
ax2.plot(
    SGP_E / 2,
    fS_E,
    "ro",
    markersize=4.5,
    label=f"Рівень 0.707 ($2\\theta_{{0.707E}} = {SGP_E:.2f}\\degree$)",
)
ax2.plot([0, SGP_E / 2], [fS_E, fS_E], "r:", linewidth=0.7)
ax2.plot([SGP_E / 2, SGP_E / 2], [0, fS_E], "r:", linewidth=0.7)
ax2.plot(max_x_FE, max_y_FE, "o", markersize=4, color="darkred")
ax2.plot(min_x_FE, min_y_FE, "x", markersize=5, color="black")

ax2.set_title(
    f"Розрахункова ДС пірамідального рупора у площині E за п. 3.7.1 (Варіант {variant})",
    fontsize=10,
)
ax2.set_xlabel("θ\u00b0", fontsize=10)
ax2.set_ylabel("$|F_E(\\theta)|, |F_{CE}(\\theta)|, |F_{1E}(\\theta)|$", fontsize=10)
ax2.set_xticks(numpy.arange(0, 92, 2))
ax2.set_yticks(numpy.arange(0, 1.1, 0.1))
ax2.tick_params(labelsize=7)
ax2.set_ylim(-0.02, 1.03)
ax2.set_xlim(0, 90.5)
ax2.legend(loc="upper right", fontsize=8)
ax2.grid(which="both", linestyle="--", linewidth=0.3, color="gray")
fig2.tight_layout()
fig2.savefig("ДС у площині E (Рис 3.8), лабораторна 3.jpg", dpi=600)
plt.close(fig2)

# ---------------------------------------------------------------------------
# 6. Графік 3: Покрокова побудова ДС у площині H (аналог Рис. 3.9 методички)
# ---------------------------------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(20 / 2.54, 11 / 2.54))
ax3.plot(
    steps,
    F1,
    linewidth=1.0,
    color="green",
    label="$|F_{1H}(\\theta)| = (1+\\cos\\theta)/2$",
)
ax3.plot(
    steps,
    FCH,
    linewidth=1.0,
    color="black",
    label="$|F_{CH}(\\theta)|$ (основний множник)",
)
ax3.plot(
    steps,
    FH,
    linewidth=1.2,
    linestyle="--",
    color="blue",
    label="$|F_H(\\theta)| = |F_{CH}(\\theta)| \\cdot |F_{1H}(\\theta)|$",
)
ax3.plot(
    SGP_H / 2,
    fS_H,
    "bo",
    markersize=4.5,
    label=f"Рівень 0.707 ($2\\theta_{{0.707H}} = {SGP_H:.2f}\\degree$)",
)
ax3.plot([0, SGP_H / 2], [fS_H, fS_H], "b:", linewidth=0.7)
ax3.plot([SGP_H / 2, SGP_H / 2], [0, fS_H], "b:", linewidth=0.7)
ax3.plot(max_x_FH, max_y_FH, "o", markersize=4, color="navy")
ax3.plot(min_x_FH, min_y_FH, "x", markersize=5, color="black")

ax3.set_title(
    f"Розрахункова ДС пірамідального рупора у площині H за п. 3.7.2 (Варіант {variant})",
    fontsize=10,
)
ax3.set_xlabel("θ\u00b0", fontsize=10)
ax3.set_ylabel("$|F_H(\\theta)|, |F_{CH}(\\theta)|, |F_{1H}(\\theta)|$", fontsize=10)
ax3.set_xticks(numpy.arange(0, 92, 2))
ax3.set_yticks(numpy.arange(0, 1.1, 0.1))
ax3.tick_params(labelsize=7)
ax3.set_ylim(-0.02, 1.03)
ax3.set_xlim(0, 90.5)
ax3.legend(loc="upper right", fontsize=8)
ax3.grid(which="both", linestyle="--", linewidth=0.3, color="gray")
fig3.tight_layout()
fig3.savefig("ДС у площині H (Рис 3.9), лабораторна 3.jpg", dpi=600)
plt.close(fig3)

# ---------------------------------------------------------------------------
# 7. Графік 4: Радіальна (полярна) ДС у передній напівплощині
# ---------------------------------------------------------------------------
fig4 = plt.figure(figsize=(20 / 2.54, 11 / 2.54))
ax4 = fig4.add_subplot(111, projection="polar")
theta_rad = numpy.radians(steps)
ax4.plot(theta_rad, FH, linewidth=0.9, color="blue", label="$|F_H(\\theta)|$")
ax4.plot(theta_rad, FE, linewidth=0.9, color="red", label="$|F_E(\\theta)|$")
ax4.plot(-theta_rad, FH, linewidth=0.9, color="blue", alpha=0.8)
ax4.plot(-theta_rad, FE, linewidth=0.9, color="red", alpha=0.8)

ax4.scatter(numpy.radians(max_x_FH), max_y_FH, color="navy", s=18, label="Макс. FH")
ax4.scatter(numpy.radians(max_x_FE), max_y_FE, color="darkred", s=18, label="Макс. FE")

ax4.set_theta_zero_location("N")
ax4.set_theta_direction(-1)
ax4.set_thetamin(-90)
ax4.set_thetamax(90)
ax4.set_thetagrids(range(-90, 91, 10))
ax4.set_title(
    f"Радіальна ДС пірамідальної рупорної антени (Варіант {variant})",
    fontsize=11,
    pad=10,
)
ax4.set_rlabel_position(90)
ax4.tick_params(axis="y", labelsize=7)
ax4.grid(True, linestyle="--", linewidth=0.3)
for label in ax4.get_xticklabels():
    label.set_fontsize(7)
ax4.legend(loc="upper right", bbox_to_anchor=(1.15, 0.92), fontsize=8)
fig4.savefig(
    "ДС радіальна у площині H та E, лабораторна 3.jpg", dpi=600, bbox_inches="tight"
)
plt.close(fig4)
