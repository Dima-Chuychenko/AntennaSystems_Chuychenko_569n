import numpy
import matplotlib.pyplot as plt
import math

# Початкові дані з Таблиці 3 (діелектрична стрижнева антена, ДСА)
# Довжина хвилі λ [см]
lambd_cm = [3.0, 3.2, 3.4, 3.5, 3.6, 3.7, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.45,
            3.0, 3.0, 2.8, 2.8, 3.1, 3.1, 3.6, 3.4, 2.5, 3.2, 3.0, 3.0]

# Відстань між стрижнями h [см]
h_cm = [5, 8, 10, 12, 14, 15, 16, 15, 14, 12, 10, 8, 5,
        10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]

variant = 9

# Параметри діелектричного стрижня
eps_r = 2.2
mu_r = 1.0
tg_delta = 2e-4
d_max_cm = 2.9
d_min_cm = 1.7
d_cep_cm = 2.3
l_cm = 23.7

lambd = lambd_cm[variant - 1] / 100.0   # довжина хвилі [м]
h = h_cm[variant - 1] / 100.0           # відстань між стрижнями [м]
l = l_cm / 100.0                        # довжина стрижня [м]
d_cep = d_cep_cm / 100.0                # середній діаметр стрижня [м]

c = 299792458.0
f = c / lambd                           # робоча частота [Гц]
k = (2.0 * numpy.pi) / lambd            # хвильове число [рад/м]

# Оптимальний коефіцієнт уповільнення за формулою (4.7) (умова Хансена–Вуд’ярда)
xi = 1.0 + lambd / (2.0 * l)            # ξ_опт = 1 + λ / (2l) = 1.0865

# Оптимальна довжина хвилі стрижня за формулами (4.9)-(4.10)
k_d = 0.5 * (1.0 / math.sqrt(math.pi * (eps_r - 1.0)) +
             1.0 / math.sqrt(2.5 * math.pi * (eps_r - 1.0)))
lambd_opt_cm = d_cep_cm / k_d
f_opt = c / (lambd_opt_cm / 100.0)

# ККД (4.11)-(4.13), КСД (4.8), оптимальна відстань (4.14), наближені оцінки (4.22)-(4.23)
R_phi = 0.689                           # фактор загасання за Рис. 4.8 при d_cep/λ = 0.561, εr = 2.2
beta_sig = 1.0 / l
beta_p = math.pi * eps_r * (R_phi / lambd) * tg_delta
eta_A = (beta_sig + beta_p * math.exp(-2.0 * (beta_sig + beta_p) * l)) / (beta_sig + beta_p)
Dm1_min = 7.0 * (l / lambd)
Dm1_max = 8.0 * (l / lambd)
h_opt_cm = math.sqrt(lambd_cm[variant - 1] * l_cm)
bw_null_422 = 115.0 * math.sqrt(lambd / l)
bw_half_423 = 61.0 * math.sqrt(lambd / l)

print(f"Варіант №{variant}")
print(f"Довжина хвилі λ = {lambd_cm[variant - 1]:.2f} см ({lambd:.4f} м), частота f = {f / 1e9:.3f} ГГц")
print(f"Хвильове число k = {k:.3f} рад/м")
print(f"Відстань між стрижнями h = {h_cm[variant - 1]} см ({h:.2f} м), h/λ = {h / lambd:.4f}")
print(f"Параметри стрижня: l = {l_cm} см (l/λ = {l / lambd:.4f}), d_cep = {d_cep_cm} см (d_cep/λ = {d_cep / lambd:.4f})")
print(f"Оптимальна довжина хвилі стрижня (4.9-4.10): λ_опт = {lambd_opt_cm:.2f} см (f_опт = {f_opt / 1e9:.3f} ГГц)")
print(f"Оптимальний коефіцієнт уповільнення (4.7): ξ_опт = {xi:.4f}")
print(f"ККД стрижня η_A = {eta_A:.5f} ({eta_A * 100:.3f}%), КСД D_m1 = {Dm1_min:.2f}..{Dm1_max:.2f}")
print(f"Оптимальна відстань між стрижнями (4.14): h_опт = {h_opt_cm:.2f} см")
print(f"Наближені оцінки (4.22)-(4.23): 2θ_0 = {bw_null_422:.2f}°, 2θ_0.5 = {bw_half_423:.2f}°")

# ---------------------------------------------------------------------------
# 1. Чисельний розрахунок нормованих ДС для кутів θ ∈ [0°, 90°]
#    Методика підрозділів 4.5 та 4.6 (формули 4.3, 4.7, 4.18, 4.24, 4.25, 4.29)
# ---------------------------------------------------------------------------
steps = [0.0]
COS_T = [1.0]
Fb = [1.0]     # ДС решітки біжучої хвилі — формула (4.3)
Fc = [1.0]     # Множник системи з двох стрижнів — формула (4.18)

FH1 = [1.0]    # Однострижнева ДСА, площина H: |F_б(θ)| (п. 4.5.1)
FE1 = [1.0]    # Однострижнева ДСА, площина E: |F_б(θ) * cos(θ)| (4.24)
FH2 = [1.0]    # Двострижнева ДСА, площина H: |F_б(θ) * F_c(θ)| (4.25)
FE2 = [1.0]    # Двострижнева ДСА, площина E: |F_б(θ) * F_c(θ) * cos(θ)| (4.29)

u0 = (numpy.pi * l / lambd) * (xi - 1.0)  # π/2 для ξ_опт
sin_u0 = numpy.sin(u0)                    # 1.0

for teta in numpy.arange(0.00005, numpy.pi / 2.0 + 1e-9, 0.00005):
    sin_t = numpy.sin(teta)
    cos_t = numpy.cos(teta)

    # Формула (4.3): множник біжучої хвилі F_б(θ)
    u = (numpy.pi * l / lambd) * (xi - cos_t)
    fb_val = abs(((xi - 1.0) / sin_u0) * (numpy.sin(u) / (xi - cos_t)))

    # Формула (4.18): множник системи з двох стрижнів F_c(θ)
    fc_val = abs(numpy.cos((numpy.pi * h / lambd) * sin_t))

    fh1_val = fb_val
    fe1_val = fb_val * cos_t
    fh2_val = fb_val * fc_val
    fe2_val = fh2_val * cos_t

    steps.append(math.degrees(teta))
    COS_T.append(cos_t)
    Fb.append(fb_val)
    Fc.append(fc_val)
    FH1.append(fh1_val)
    FE1.append(fe1_val)
    FH2.append(fh2_val)
    FE2.append(fe2_val)

def analyze_pattern(F_arr, deg_arr):
    sgp, f_s = 0.0, 0.0
    for idx in range(len(F_arr)):
        if F_arr[idx] <= 0.70710678:
            sgp = 2.0 * deg_arr[idx]
            f_s = F_arr[idx]
            break
    max_x, max_y, min_x, min_y = [], [], [], []
    for idx in range(1, len(F_arr) - 1):
        if F_arr[idx] > F_arr[idx - 1] and F_arr[idx] > F_arr[idx + 1]:
            max_x.append(deg_arr[idx])
            max_y.append(F_arr[idx])
        if F_arr[idx] < F_arr[idx - 1] and F_arr[idx] < F_arr[idx + 1]:
            min_x.append(deg_arr[idx])
            min_y.append(F_arr[idx])
    return sgp, f_s, max_x, max_y, min_x, min_y

SGP_H1, fS_H1, max_x_H1, max_y_H1, min_x_H1, min_y_H1 = analyze_pattern(FH1, steps)
SGP_E1, fS_E1, max_x_E1, max_y_E1, min_x_E1, min_y_E1 = analyze_pattern(FE1, steps)
SGP_H2, fS_H2, max_x_H2, max_y_H2, min_x_H2, min_y_H2 = analyze_pattern(FH2, steps)
SGP_E2, fS_E2, max_x_E2, max_y_E2, min_x_E2, min_y_E2 = analyze_pattern(FE2, steps)

def print_summary_table(title, min_xh, min_xe, max_xh, max_yh, max_xe, max_ye):
    n_rows = max(len(min_xh), len(min_xe), len(max_xh), len(max_xe))
    print(f"\n{title}")
    print("-" * 55)
    print("| № | θminH | θminE | θmaxH |  FH(θ) | θmaxE |  FE(θ) |")
    print("-" * 55)
    for i in range(n_rows):
        v1 = f"{i + 1:^3d}"
        v2 = f"{min_xh[i]:^7.2f}" if i < len(min_xh) else "   -   "
        v3 = f"{min_xe[i]:^7.2f}" if i < len(min_xe) else "   -   "
        v4 = f"{max_xh[i]:^7.2f}" if i < len(max_xh) else "   -   "
        h4 = f"{max_yh[i]:^8.4f}" if i < len(max_yh) else "   -    "
        v5 = f"{max_xe[i]:^7.2f}" if i < len(max_xe) else "   -   "
        h5 = f"{max_ye[i]:^8.4f}" if i < len(max_ye) else "   -    "
        print(f"|{v1}|{v2}|{v3}|{v4}|{h4}|{v5}|{h5}|")
    print("-" * 55)

print(f"\nОднострижнева ДСА: 2θ_0.707H = {SGP_H1:.2f}° (θ_0.707H = {SGP_H1/2:.2f}°), 2θ_0.707E = {SGP_E1:.2f}° (θ_0.707E = {SGP_E1/2:.2f}°)")
print_summary_table("Табл. 1 - Аналіз ДС однострижневої ДСА в площинах H та E",
                    min_x_H1, min_x_E1, max_x_H1, max_y_H1, max_x_E1, max_y_E1)

print(f"\nДвострижнева ДСА: 2θ_0.707H = {SGP_H2:.2f}° (θ_0.707H = {SGP_H2/2:.2f}°), 2θ_0.707E = {SGP_E2:.2f}° (θ_0.707E = {SGP_E2/2:.2f}°)")
print_summary_table("Табл. 2 - Аналіз ДС двострижневої ДСА в площинах H та E",
                    min_x_H2, min_x_E2, max_x_H2, max_y_H2, max_x_E2, max_y_E2)

bbox_lbl = dict(boxstyle='round,pad=0.2', fc='white', ec='#cccccc', lw=0.5, alpha=0.90)

# ---------------------------------------------------------------------------
# 2. Графік 1: Однострижнева ДСА — прямокутна система координат (θ ∈ [0°, 90°])
# ---------------------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(20 / 2.54, 12 / 2.54))
ax1.plot(steps, COS_T, linewidth=0.8, linestyle=':', color="gray", alpha=0.85, label="$\\cos(\\theta)$")
ax1.plot(steps, FH1, linewidth=1.25, color="blue", label="$|F_{H1}(\\theta)| = |F_б(\\theta)|$ (площина H)")
ax1.plot(steps, FE1, linewidth=1.25, color="red", label="$|F_{E1}(\\theta)| = |F_б(\\theta)\\cos\\theta|$ (площина E)")

ax1.plot(SGP_H1 / 2, fS_H1, 'bo', markersize=4.5, label="Рівень 0,707 у площині H")
ax1.plot(SGP_E1 / 2, fS_E1, 'ro', markersize=4.5, label="Рівень 0,707 у площині E")

ax1.annotate(f'H: ({fS_H1:.3f}; {SGP_H1 / 2:.2f}°)',
             xy=(SGP_H1 / 2, fS_H1), xytext=(19.5, 0.78),
             arrowprops=dict(arrowstyle='->', color='blue', lw=0.85),
             fontsize=7.5, color='blue', bbox=bbox_lbl)
ax1.annotate(f'E: ({fS_E1:.3f}; {SGP_E1 / 2:.2f}°)',
             xy=(SGP_E1 / 2, fS_E1), xytext=(19.5, 0.60),
             arrowprops=dict(arrowstyle='->', color='red', lw=0.85),
             fontsize=7.5, color='red', bbox=bbox_lbl)

ax1.plot([0, SGP_H1 / 2], [fS_H1, fS_H1], 'k--', linewidth=0.55)
ax1.plot([SGP_H1 / 2, SGP_H1 / 2], [0, fS_H1], 'b--', linewidth=0.55)
ax1.plot([SGP_E1 / 2, SGP_E1 / 2], [0, fS_E1], 'r--', linewidth=0.55)

ax1.plot(max_x_H1, max_y_H1, "o", markersize=4.0, color="navy", label="$\\theta_{max}$ (площина H)")
ax1.plot(max_x_E1, max_y_E1, "o", markersize=4.0, color="darkred", label="$\\theta_{max}$ (площина E)")
ax1.plot(min_x_H1, min_y_H1, "x", markersize=5.5, color="black", label="$\\theta_{min}$ (нулі H та E)")

ax1.set_title(f"Нормовані ДС однострижневої ДСА у площинах H та E (Варіант {variant}: λ={lambd_cm[variant-1]} см, ξ={xi:.4f})", fontsize=9.5)
ax1.set_xlabel('θ°', fontsize=10)
ax1.set_ylabel('$|F_{H1}(\\theta)|, |F_{E1}(\\theta)|, \\cos\\theta$', fontsize=10)
ax1.set_xticks(numpy.arange(0, 92, 2))
ax1.set_yticks(numpy.arange(0, 1.1, 0.1))
ax1.tick_params(labelsize=7)
ax1.set_ylim(-0.02, 1.04)
ax1.set_xlim(0, 90.5)
ax1.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
ax1.grid(which='both', linestyle='--', linewidth=0.3, color='gray')
fig1.tight_layout()
fig1.savefig("ДС однострижневої ДСА (лінійна), лабораторна 4.jpg", dpi=600)
plt.close(fig1)

# ---------------------------------------------------------------------------
# 3. Графік 2: Однострижнева ДСА — полярна система координат (θ ∈ [-90°, 90°])
# ---------------------------------------------------------------------------
fig2 = plt.figure(figsize=(20 / 2.54, 11.2 / 2.54))
ax2 = fig2.add_subplot(111, projection='polar')
theta_rad = numpy.radians(steps)
ax2.plot(theta_rad, FH1, linewidth=1.05, color="blue", label="$|F_{H1}(\\theta)|$")
ax2.plot(theta_rad, FE1, linewidth=1.05, color="red", label="$|F_{E1}(\\theta)|$")
ax2.plot(-theta_rad, FH1, linewidth=1.05, color="blue", alpha=0.85)
ax2.plot(-theta_rad, FE1, linewidth=1.05, color="red", alpha=0.85)

ax2.scatter(numpy.radians(max_x_H1), max_y_H1, color="navy", s=18, zorder=5, label="Макс. $F_{H1}$")
ax2.scatter(numpy.radians(max_x_E1), max_y_E1, color="darkred", s=18, zorder=5, label="Макс. $F_{E1}$")

ax2.set_theta_zero_location("N")
ax2.set_theta_direction(-1)
ax2.set_thetamin(-90)
ax2.set_thetamax(90)
ax2.set_thetagrids(range(-90, 91, 10))
ax2.set_title(f"Радіальна ДС однострижневої ДСА (Варіант {variant}: λ={lambd_cm[variant-1]} см)", fontsize=10.5, pad=12)
ax2.set_rlabel_position(90)
ax2.tick_params(axis='y', labelsize=7)
ax2.grid(True, linestyle='--', linewidth=0.3)
for lbl in ax2.get_xticklabels():
    lbl.set_fontsize(7.5)
ax2.legend(loc="upper right", bbox_to_anchor=(1.23, 0.96), fontsize=8)
fig2.savefig("ДС однострижневої ДСА (полярна), лабораторна 4.jpg", dpi=600, bbox_inches='tight')
plt.close(fig2)

# ---------------------------------------------------------------------------
# 4. Графік 3: Двострижнева ДСА — прямокутна система координат (θ ∈ [0°, 90°])
# ---------------------------------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(20 / 2.54, 12 / 2.54))
ax3.plot(steps, COS_T, linewidth=0.75, linestyle=':', color="gray", alpha=0.75, label="$\\cos(\\theta)$")
ax3.plot(steps, Fc, linewidth=0.75, linestyle='-.', color="green", alpha=0.55, label="$|F_c(\\theta)| = |\\cos(\\frac{\\pi h}{\\lambda}\\sin\\theta)|$")
ax3.plot(steps, Fb, linewidth=0.8, linestyle='--', color="purple", alpha=0.65, label="$|F_б(\\theta)|$ (огинаюча 1 стрижня)")
ax3.plot(steps, FH2, linewidth=1.25, color="blue", label="$|F_{H2}(\\theta)|$ (площина H)")
ax3.plot(steps, FE2, linewidth=1.25, color="red", label="$|F_{E2}(\\theta)|$ (площина E)")

ax3.plot(SGP_H2 / 2, fS_H2, 'bo', markersize=4.5, label="Рівень 0,707 у площині H")
ax3.plot(SGP_E2 / 2, fS_E2, 'ro', markersize=4.5, label="Рівень 0,707 у площині E")

ax3.annotate(f'H: ({fS_H2:.3f}; {SGP_H2 / 2:.2f}°)',
             xy=(SGP_H2 / 2, fS_H2), xytext=(11.5, 0.80),
             arrowprops=dict(arrowstyle='->', color='blue', lw=0.85),
             fontsize=7.5, color='blue', bbox=bbox_lbl)
ax3.annotate(f'E: ({fS_E2:.3f}; {SGP_E2 / 2:.2f}°)',
             xy=(SGP_E2 / 2, fS_E2), xytext=(11.5, 0.62),
             arrowprops=dict(arrowstyle='->', color='red', lw=0.85),
             fontsize=7.5, color='red', bbox=bbox_lbl)

ax3.plot([0, SGP_H2 / 2], [fS_H2, fS_H2], 'k--', linewidth=0.55)
ax3.plot([SGP_H2 / 2, SGP_H2 / 2], [0, fS_H2], 'b--', linewidth=0.55)
ax3.plot([SGP_E2 / 2, SGP_E2 / 2], [0, fS_E2], 'r--', linewidth=0.55)

ax3.plot(max_x_H2, max_y_H2, "o", markersize=3.8, color="navy", label="$\\theta_{max}$ (площина H)")
ax3.plot(max_x_E2, max_y_E2, "o", markersize=3.8, color="darkred", label="$\\theta_{max}$ (площина E)")
ax3.plot(min_x_H2, min_y_H2, "x", markersize=5.2, color="black", label="$\\theta_{min}$ (нулі H та E)")

ax3.set_title(f"Нормовані ДС двострижневої ДСА у площинах H та E (Варіант {variant}: λ={lambd_cm[variant-1]} см, h={h_cm[variant-1]} см)", fontsize=9.5)
ax3.set_xlabel('θ°', fontsize=10)
ax3.set_ylabel('$|F_{H2}(\\theta)|, |F_{E2}(\\theta)|, |F_c(\\theta)|, |F_б(\\theta)|$', fontsize=10)
ax3.set_xticks(numpy.arange(0, 92, 2))
ax3.set_yticks(numpy.arange(0, 1.1, 0.1))
ax3.tick_params(labelsize=7)
ax3.set_ylim(-0.02, 1.04)
ax3.set_xlim(0, 90.5)
ax3.legend(loc="upper right", fontsize=6.5, framealpha=0.92)
ax3.grid(which='both', linestyle='--', linewidth=0.3, color='gray')
fig3.tight_layout()
fig3.savefig("ДС двострижневої ДСА (лінійна), лабораторна 4.jpg", dpi=600)
plt.close(fig3)

# ---------------------------------------------------------------------------
# 5. Графік 4: Двострижнева ДСА — полярна система координат (θ ∈ [-90°, 90°])
# ---------------------------------------------------------------------------
fig4 = plt.figure(figsize=(20 / 2.54, 11.2 / 2.54))
ax4 = fig4.add_subplot(111, projection='polar')
ax4.plot(theta_rad, FH2, linewidth=1.05, color="blue", label="$|F_{H2}(\\theta)|$")
ax4.plot(theta_rad, FE2, linewidth=1.05, color="red", label="$|F_{E2}(\\theta)|$")
ax4.plot(-theta_rad, FH2, linewidth=1.05, color="blue", alpha=0.85)
ax4.plot(-theta_rad, FE2, linewidth=1.05, color="red", alpha=0.85)

ax4.scatter(numpy.radians(max_x_H2), max_y_H2, color="navy", s=16, zorder=5, label="Макс. $F_{H2}$")
ax4.scatter(numpy.radians(max_x_E2), max_y_E2, color="darkred", s=16, zorder=5, label="Макс. $F_{E2}$")

ax4.set_theta_zero_location("N")
ax4.set_theta_direction(-1)
ax4.set_thetamin(-90)
ax4.set_thetamax(90)
ax4.set_thetagrids(range(-90, 91, 10))
ax4.set_title(f"Радіальна ДС двострижневої ДСА (Варіант {variant}: λ={lambd_cm[variant-1]} см, h={h_cm[variant-1]} см)", fontsize=10.2, pad=12)
ax4.set_rlabel_position(90)
ax4.tick_params(axis='y', labelsize=7)
ax4.grid(True, linestyle='--', linewidth=0.3)
for lbl in ax4.get_xticklabels():
    lbl.set_fontsize(7.5)
ax4.legend(loc="upper right", bbox_to_anchor=(1.23, 0.96), fontsize=8)
fig4.savefig("ДС двострижневої ДСА (полярна), лабораторна 4.jpg", dpi=600, bbox_inches='tight')
plt.close(fig4)
