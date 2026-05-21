# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 
#╔══════════════════════════════════════════════════════════════════════════╗#
#║                                                                          ║#
#║   ██████╗ ██████╗ ██████╗ ███╗   ███╗███████╗                            ║#
#║  ██╔════╝ ╚════██╗██╔══██╗████╗ ████║██╔════╝                            ║#
#║  ██║       █████╔╝██████╔╝██╔████╔██║█████╗                              ║#
#║  ██║      ██╔═══╝ ██╔══██╗██║╚██╔╝██║██╔══╝                              ║#
#║  ╚██████╗ ███████╗██║  ██║██║ ╚═╝ ██║██║                                 ║#
#║   ╚═════╝ ╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝                                 ║#
#║                                                                          ║#
#║  ┌─────────────────────────────────────────────────────────────────┐     ║#
#║  │  Code par        : Adrien Tarquinio                             │     ║#
#║  │  Lieu            : C2RMF                                        │     ║#
#║  │  Date            : Mars 2026                                    │     ║#
#║  │  Contexte        : Stage de fin de Master                       │     ║#
#║  │                    Advanced Imaging and Materials Appearance    │     ║#
#║  └─────────────────────────────────────────────────────────────────┘     ║#
#║                                                                          ║#
#║                      ~~ Mesure de Brillant ~~                            ║#
#║                                                                          ║#
#║ Projet dirigé par : Clotilde Boust (clotilde.boust@culture.gouv.fr)      ║#
#╚══════════════════════════════════════════════════════════════════════════╝#
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 

"""
brdf_ggxV4.py
───────────
Module de calcul et d'optimisation BRDF Cook-Torrance GGX.

Usage le plus simple — donner un dossier :
    from brdf_ggx import traiter_dossier
    traiter_dossier("/chemin/vers/mon/dossier/csv")
    # → génère RésultatsTraitements/ avec un PDF par fichier CSV

Autres usages :
    from brdf_ggx import traiter_fichier, traiter_liste

    # Fichier unique
    res = traiter_fichier("mon_fichier.csv")

    # Liste de fichiers
    resultats = traiter_liste([
        "/chemin/vers/echantillon1.csv",
        "/chemin/vers/echantillon2.csv",
    ])
"""

import os
import numpy as np
import pandas as pd
import csv
from scipy.optimize import differential_evolution, minimize
import matplotlib
matplotlib.use("Agg")          # pas d'affichage interactif en mode batch
import matplotlib.pyplot as plt
from typing import List, Optional

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False


# ══════════════════════════════════════════════
#  CONFIGURATION GLOBALE
# ══════════════════════════════════════════════

BRDF_SPECTRALON = 0.315    # BRDF absolue Spectralon (sr⁻¹) — conservé pour compatibilité
DELTA_DOI       = 0.0      # Demi-largeur lobe spéculaire pour DOI (degrés)
DOSSIER_SORTIE  = "RésultatsTraitements"
DOSSIER_SORTIE_sans_res  = "RésultatsTraitementsSansResidus"
CHEMIN_EXCEL    = str(parent_dir) + "/DOI_CG_res.xlsx"

# ── Calibration par référence Spectralon ──────────────────────
#    BRDF = (ADU_par_us_échantillon / ADU_par_us_calibration) × FR_CALIB
#    fr   = ρ / π  avec ρ = 0.95 (Spectralon Lambertien)
FR_CALIB     = 0.95 / np.pi   # BRDF de la référence Spectralon (sr⁻¹)
MOTIF_CALIB  = "calib"        # sous-chaîne (insensible à la casse) identifiant
                               # le fichier de calibration dans le dossier de mesures
# ──────────────────────────────────────────────────────────────

# ── Paramètres caméra & géométrie (legacy — non utilisés depuis V5) ───
THETA_R_CAMERA  = 15.0    # angle fixe du détecteur (°)
OMEGA_R         = 1.0e-3  # angle solide du détecteur (sr)
PHI_S           = 1.0     # flux incident (unités caméra)
GAIN_CAMERA     = 1.0     # gain de la caméra (comptes/photon)
OFFSET_CAMERA   = 0.0     # offset / courant obscurité (comptes)
D_CAMERA        = 1.0     # paramètre de distance (m)
DOSSIER_BRDF    = str(parent_dir) + "/BRDF"   # dossier de sortie valeurs BRDF calibrées
# ─────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════
#  1. CHARGEMENT & CALIBRATION
# ══════════════════════════════════════════════

def _lire_csv_mesure(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Fonction interne — lit un CSV de mesure et retourne (angles_deg, ADU_par_us).

    Formats supportés
    ─────────────────
    Nouveau (avec en-tête) :
        theta_i(deg) | Mesure1_white | Mesure0_black | (ADU_ON - ADU_OFF)/us
        Colonne angle  détectée par le mot-clé « theta » (insensible à la casse).
        Colonne ADU/µs détectée par les mots-clés « adu » ET « us ».

    Legacy (sans en-tête) :
        col 0 = θi (°),  col 1 = ADU/µs  (ou mesure_sur_calib)
    """
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        premiere_valeur = f.readline().split(',')[0].split(';')[0].strip()

    try:
        float(premiere_valeur)
        # ── Format legacy : pas d'en-tête ────────────────────────
        df = pd.read_csv(filepath, header=None, sep=None, engine='python',
                         names=['_theta', '_adu'])
        angles = pd.to_numeric(df['_theta'], errors='coerce').values
        adu_us = pd.to_numeric(df['_adu'],   errors='coerce').values

    except ValueError:
        # ── Format nouveau : en-tête présente ────────────────────
        df = pd.read_csv(filepath, header=0, sep=None, engine='python')

        col_theta = next(
            (c for c in df.columns if 'theta' in c.lower()), None
        )
        col_adu = next(
            (c for c in df.columns
             if 'adu' in c.lower() and 'us' in c.lower()), None
        )

        if col_theta is None or col_adu is None:
            raise ValueError(
                f"Colonnes theta/ADU introuvables dans {filepath}.\n"
                f"Colonnes disponibles : {list(df.columns)}"
            )

        angles = pd.to_numeric(df[col_theta], errors='coerce').values
        adu_us = pd.to_numeric(df[col_adu],   errors='coerce').values

    return angles, adu_us


def load_and_calibrate(filepath: str,
                       filepath_calib: Optional[str] = None,
                       dossier_brdf: str = DOSSIER_BRDF
                       ) -> tuple[np.ndarray, np.ndarray]:
    """
    Charge un CSV échantillon et son CSV de calibration Spectralon,
    puis calcule la BRDF absolue (sr⁻¹) selon :

        BRDF = (ADU_par_us_échantillon / ADU_par_us_calibration) × fr
        fr   = 0.95 / π   (BRDF Spectralon Lambertien, ρ = 0.95)

    Paramètres
    ----------
    filepath        : chemin du CSV échantillon.
    filepath_calib  : chemin du CSV de calibration.
                      Si None, recherche automatiquement dans le même dossier
                      un fichier dont le nom contient MOTIF_CALIB (défaut "calib").
    dossier_brdf    : dossier de sauvegarde du CSV BRDF calibrée.

    Retourne (angles_deg, brdf_sr⁻¹).
    """
    # ── Auto-détection du fichier de calibration ──────────────────
    if filepath_calib is None:
        dossier = os.path.dirname(os.path.abspath(filepath))
        candidats = sorted([
            os.path.join(dossier, f)
            for f in os.listdir(dossier)
            if f.lower().endswith('.csv') and MOTIF_CALIB in f.lower()
        ])
        if not candidats:
            raise FileNotFoundError(
                f"Aucun fichier de calibration (motif '{MOTIF_CALIB}') "
                f"trouvé dans : {dossier}"
            )
        filepath_calib = candidats[0]
        if len(candidats) > 1:
            print(f"  ⚠️  Plusieurs fichiers calib détectés, "
                  f"utilisation de : {os.path.basename(filepath_calib)}")

    # ── Lecture de l'échantillon ──────────────────────────────────
    angles, adu_us_sample = _lire_csv_mesure(filepath)

    # ── Lecture de la calibration ─────────────────────────────────
    angles_calib, adu_us_calib = _lire_csv_mesure(filepath_calib)

    # ── Interpolation de la calibration aux angles de l'échantillon ──
    #    np.interp applique une extrapolation plate (valeur de bord) si
    #    un angle échantillon sort du domaine de calibration.
    adu_us_calib_interp = np.interp(angles, angles_calib, adu_us_calib)

    # ── Calcul BRDF ────────────────────────────────────────────────
    brdf = (adu_us_sample / adu_us_calib_interp) * FR_CALIB

    # ── Sauvegarde dans BRDF/ ─────────────────────────────────────
    nom = os.path.splitext(os.path.basename(filepath))[0]
    os.makedirs(dossier_brdf, exist_ok=True)
    chemin_brdf = os.path.join(dossier_brdf, f"{nom}.csv")
    pd.DataFrame({
        "theta_i_deg":        angles,
        "ADU_par_us_sample":  adu_us_sample,
        "ADU_par_us_calib":   adu_us_calib_interp,
        "BRDF_sr-1":          brdf,
    }).to_csv(chemin_brdf, index=False)

    return angles, brdf


# ══════════════════════════════════════════════
#  2. MODÈLE COOK-TORRANCE GGX
# ══════════════════════════════════════════════

def cook_torrance_ggx(theta_i_deg: float,
                      alpha: float,
                      Ks: float,
                      Rd: float,
                      theta_r_deg: float) -> float:
    """
    BRDF Cook-Torrance GGX dans le plan d'incidence.

    Géométrie :
      wi = [+sin(θi), 0, cos(θi)]   source mobile
      wo = [-sin(θr), 0, cos(θr)]   détecteur fixe, côté opposé

    Paramètres :
      alpha : rugosité GGX          [0.01 – 1.0]
      Ks    : réflectance F0        [0.0  – 1.0]
      Rd    : albédo diffus         [0.0  – 5.0]
      theta_r_deg : angle détecteur (degrés)
    """
    ti = np.radians(np.clip(theta_i_deg, 0.01, 89.99))
    tr = np.radians(np.clip(theta_r_deg, 0.01, 89.99))

    wi = np.array([ np.sin(ti), 0.0, np.cos(ti)])
    wo = np.array([-np.sin(tr), 0.0, np.cos(tr)])
    n  = np.array([0.0, 0.0, 1.0])

    NdotL = max(float(np.dot(n, wi)), 1e-6)
    NdotV = max(float(np.dot(n, wo)), 1e-6)

    h  = wi + wo
    hn = np.linalg.norm(h)
    h  = h / hn if hn > 1e-10 else n

    NdotH = max(float(np.dot(n, h)), 1e-6)
    VdotH = max(float(np.dot(wo, h)), 1e-6)

    a2 = alpha ** 2
    D  = a2 / max(np.pi * ((NdotH**2 * (a2 - 1.0) + 1.0)**2), 1e-10)

    def G1(c):
        c = max(c, 1e-6)
        return (2.0 * c) / max(c + np.sqrt(a2 + (1.0 - a2) * c**2), 1e-10)

    G = G1(NdotL) * G1(NdotV)
    F = Ks + (1.0 - Ks) * ((1.0 - VdotH) ** 5)

    specular = (D * G * F) / max(4.0 * NdotL * NdotV, 1e-10)
    diffuse  = Rd / np.pi

    return specular + diffuse


# ══════════════════════════════════════════════
#  3. OPTIMISATION
# ══════════════════════════════════════════════

def optimize(angles: np.ndarray,
             brdfs: np.ndarray,
             theta_r: float,
             n_pic: int = 4,
             lambda_apex: float = 100.0,
             lambda_pic: float = 10.0,
             lambda_fond: float = 1.0) -> dict:
    """
    Optimise [alpha, Ks, Rd] par évolution différentielle + L-BFGS-B.

    Loss composite en trois termes :

      loss_apex : erreur au point maximum SEUL avec pénalité asymétrique.
                  Sous-estimer le pic est puni 5x plus fort que le sur-estimer :
                  le modèle est contraint de passer par (ou légèrement au-dessus
                  de) la valeur mesurée au sommet.

      loss_pic  : MSE normalisé sur les n_pic points de part et d'autre du max.
                  Contraint la largeur et la forme du lobe spéculaire.

      loss_fond : MSE normalisé sur tous les autres points.
                  Contraint Rd (plancher diffus) et les ailes du lobe.

      loss_totale = lambda_apex × loss_apex
                  + lambda_pic  × loss_pic
                  + lambda_fond × loss_fond

    Paramètres
    ----------
    n_pic        : demi-fenêtre autour du pic (total 2*n_pic+1 points)
    lambda_apex  : poids terme apex  (défaut 100 — contrainte quasi-dure)
    lambda_pic   : poids terme pic   (défaut 10)
    lambda_fond  : poids terme fond  (défaut 1)
    """
    bounds = [
        (0.010000, 1.000000),   # alpha
        (0.000000, 1.000000),   # Ks
        (0.000000, 5.000000),   # Rd
        (14.0, 18.5)            # theta_r libre
    ]

    # ── Isolation apex / pic / fond ───────────────────────────────
    idx_max    = np.argmax(brdfs)
    brdf_apex  = brdfs[idx_max]
    angle_apex = angles[idx_max]

    idx_left  = max(0, idx_max - n_pic)
    idx_right = min(len(brdfs), idx_max + n_pic + 1)
    mask_pic  = np.zeros(len(brdfs), dtype=bool)
    mask_pic[idx_left:idx_right] = True
    mask_pic[idx_max] = False           # apex géré séparément
    mask_fond = ~mask_pic
    mask_fond[idx_max] = False

    angles_pic  = angles[mask_pic];   brdfs_pic  = brdfs[mask_pic]
    angles_fond = angles[mask_fond];  brdfs_fond = brdfs[mask_fond]

    norm_apex = max(brdf_apex, 1e-6)
    norm_pic  = max(np.max(brdfs_pic),  1e-6)
    norm_fond = max(np.mean(brdfs_fond), 1e-6)

    def loss(params):
        alpha, Ks, Rd, theta_r_fit = params

        # ── Terme apex : pénalité asymétrique ─────────────────────
        pred_apex = cook_torrance_ggx(angle_apex, alpha, Ks, Rd, theta_r_fit)
        err_apex  = (pred_apex - brdf_apex) / norm_apex
        asym      = 5.0 if err_apex < 0 else 1.0
        loss_apex = asym * (err_apex ** 2)

        # ── Terme pic : MSE normalisé (cube root) ─────────────────
        pred_pic  = np.array([cook_torrance_ggx(a, alpha, Ks, Rd, theta_r_fit)
                               for a in angles_pic])
        loss_pic  = np.mean((((pred_pic - brdfs_pic) / norm_pic) ** 2) ** (1/3))

        # ── Terme fond : MSE normalisé ────────────────────────────
        pred_fond = np.array([cook_torrance_ggx(a, alpha, Ks, Rd, theta_r_fit)
                               for a in angles_fond])
        loss_fond = np.mean(((pred_fond - brdfs_fond) / norm_fond) ** 2)

        return lambda_apex * loss_apex + lambda_pic * loss_pic + lambda_fond * loss_fond

    # ── Optimisation globale puis raffinement local ────────────────
    res_de = differential_evolution(
        loss, bounds, seed=42, maxiter=3000, tol=1e-14,
        popsize=30, mutation=(0.4, 1.8), recombination=0.9, polish=False
    )
    res = minimize(loss, res_de.x, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 10000, "ftol": 1e-16, "gtol": 1e-11})

    alpha, Ks, Rd, theta_r_fit = res.x
    predicted = np.array([
        cook_torrance_ggx(a, alpha, Ks, Rd, theta_r_fit)
        for a in angles
    ])

    rmse = np.sqrt(np.mean((predicted - brdfs) ** 2))
    r2   = (1.0 - np.sum((brdfs - predicted) ** 2)
            / max(np.sum((brdfs - np.mean(brdfs)) ** 2), 1e-10))

    # ── RMSE séparés pic / fond ────────────────────────────────────
    mask_pic_avec_apex          = mask_pic.copy()
    mask_pic_avec_apex[idx_max] = True      # réintègre l'apex dans la zone pic

    rmse_pic  = np.sqrt(np.mean((predicted[mask_pic_avec_apex] - brdfs[mask_pic_avec_apex]) ** 2))
    rmse_fond = np.sqrt(np.mean((predicted[mask_fond]          - brdfs[mask_fond])          ** 2))

    return {
        "alpha": alpha, "Ks": Ks, "Rd": Rd,
        "RMSE": rmse, "RMSE_pic": rmse_pic, "RMSE_fond": rmse_fond,
        "R2": r2,
        "angles": angles, "measured": brdfs, "predicted": predicted,
        "mask_pic": mask_pic,
        "theta_r_fit": theta_r_fit,
    }


# ══════════════════════════════════════════════
#  4. DOI (Distinctness Of Image)
# ══════════════════════════════════════════════

def compute_doi(alpha: float, Ks: float, Rd: float,
                theta_r: float,
                delta_deg: float = DELTA_DOI,
                n_points: int = 5000) -> dict:
    """
    DOI = flux dans le lobe spéculaire étroit (±delta_deg)
          ──────────────────────────────────────────────────
          flux total réfléchi hémisphérique

    DOI ∈ [0, 1] :  1 = miroir parfait  /  0 = matériau parfaitement diffus
    """
    theta_grid = np.linspace(0.01, 89.99, n_points)
    brdf_grid  = np.array([cook_torrance_ggx(t, alpha, Ks, Rd, theta_r)
                           for t in theta_grid])
    cos_grid   = np.cos(np.radians(theta_grid))
    dtheta     = np.radians(theta_grid[1] - theta_grid[0])

    flux_total = np.trapz(brdf_grid * cos_grid, dx=dtheta)

    mask      = np.abs(theta_grid - theta_r) <= delta_deg
    flux_lobe = np.trapz((brdf_grid * cos_grid)[mask], dx=dtheta)

    doi     = 1 - alpha
    doi_pct = doi * 100

    return {
        "DOI":            doi,
        "DOI_pct":        doi_pct,
        "flux_lobe":      flux_lobe,
        "flux_total":     flux_total,
        "delta_deg":      delta_deg,
    }

def compute_CG(Ks: float, Rd: float ):
    D_sur_G = ((Ks + (Rd/2))**(1/3))-((Rd/2)**(1/3))
    cg = (1 - D_sur_G)
    return {"CG": cg}


# ══════════════════════════════════════════════
#  5. VISUALISATION & EXPORT PDF
# ══════════════════════════════════════════════

def save_figure(res: dict,cg:dict, doi: dict,
                theta_r: float,
                nom_echantillon: str,
                dossier_sortie: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"{nom_echantillon}  │θcamera = 15°,  θi_pic = {theta_r:.1f}°\n"
        f"α = {res['alpha']:.4f}   Ks = {res['Ks']:.4f}   "
        f"Rd = {res['Rd']:.4f}   R² = {res['R2']:.4f}   "
        f"RMSE = {res['RMSE']:.3e} sr⁻¹   "
        f"RMSE_pic = {res['RMSE_pic']:.3e} sr⁻¹   "
        f"RMSE_fond = {res['RMSE_fond']:.3e} sr⁻¹\n"
        f"DOI = {doi['DOI_pct']:.4f}%   "
        f"CG = {cg['CG']:.4f}",
        fontsize=9
    )

    th, m, p = res["angles"], res["measured"], res["predicted"]

    # — Panneau 1 : Mesures vs Modèle —
    ax = axes[0]

    # Points fantômes : mesures brutes issues de csv_output (calibrées via
    # le fichier calib présent dans ce même sous-dossier, s'il existe)
    _csv_fantome = os.path.join(str(parent_dir), "csv_output",
                                f"{nom_echantillon}.csv")
    if os.path.isfile(_csv_fantome):
        try:
            # filepath_calib=None → auto-détection dans csv_output/
            _ang_f, _brf_f = load_and_calibrate(_csv_fantome, filepath_calib=None)
            ax.plot(_ang_f, _brf_f, "o", ms=7, color="royalblue",
                    alpha=0.20, markeredgewidth=0,
                    label="Mesures brutes (csv_output)", zorder=2)
        except Exception:
            pass

    ax.plot(th, m, "o", ms=5, color="royalblue", label="Mesures", zorder=3)
    # Grille fine pour affichage smooth
    theta_smooth = np.linspace(min(th), max(th), 1000)
    p_smooth = np.array([
        cook_torrance_ggx(t, res["alpha"], res["Ks"], res["Rd"], theta_r)
        for t in theta_smooth
    ])
    ax.plot(theta_smooth, p_smooth, "-", lw=2, color="tomato",    label="Modèle GGX")
    ax.axvline(theta_r, color="green", lw=1.2, ls="--",
               label=f"θr = {theta_r:.1f}°")
    ax.axvspan(theta_r - doi["delta_deg"], theta_r + doi["delta_deg"],
               alpha=0.12, color="green",
               label=f"Lobe ±{doi['delta_deg']:.0f}° (DOI)")
    ax.set_xlabel("θi (°)")
    ax.set_ylabel("BRDF (sr⁻¹)")
    ax.set_title("Mesures vs Modèle GGX")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # — Panneau 2 : Résidus absolus —
    residuals = p - m
    ax2 = axes[1]
    ax2.bar(th, residuals,
            color=["tomato" if v < 0 else "steelblue" for v in residuals],
            alpha=0.75, width=1.5)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("θi (°)")
    ax2.set_ylabel("Résidu (modèle − mesure)  sr⁻¹")
    ax2.set_title("Résidus absolus")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    chemin_pdf = os.path.join(dossier_sortie, f"{nom_echantillon}.pdf")
    fig.savefig(chemin_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)

    return chemin_pdf

def save_figure_sans_res(res: dict, cg: dict, doi: dict,
                         theta_r: float,
                         nom_echantillon: str,
                         dossier_sortie: str) -> str:

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_title(
        f"{nom_echantillon}  │θcamera = 15°,  θi_pic = {theta_r:.1f}°\n"
        f"α = {res['alpha']:.4f}   Ks = {res['Ks']:.4f}   "
        f"Rd = {res['Rd']:.4f}   R2 = {res['R2']:.4f}   "
        f"RMSE = {res['RMSE']:.3e} sr−1   "
        f"RMSE_pic = {res['RMSE_pic']:.3e} sr−1   "
        f"RMSE_fond = {res['RMSE_fond']:.3e} sr−1\n"
        f"DOI = {doi['DOI_pct']:.2f}%   "
        f"CG = {cg['CG']:.4f}",
        fontsize=9
    )

    th, m, p = res["angles"], res["measured"], res["predicted"]

    # Points fantômes : mesures brutes issues de csv_output (calibrées via
    # le fichier calib présent dans ce même sous-dossier, s'il existe)
    _csv_fantome = os.path.join(str(parent_dir), "csv_output",
                                f"{nom_echantillon}.csv")
    if os.path.isfile(_csv_fantome):
        try:
            # filepath_calib=None → auto-détection dans csv_output/
            _ang_f, _brf_f = load_and_calibrate(_csv_fantome, filepath_calib=None)
            ax.plot(_ang_f, _brf_f, "o", ms=7, color="royalblue",
                    alpha=0.20, markeredgewidth=0,
                    label="Mesures brutes (csv_output)", zorder=2)
        except Exception:
            pass

    ax.plot(th, m, "o", ms=5, color="royalblue", label="Mesures", zorder=3)
    theta_smooth = np.linspace(min(th), max(th), 1000)
    p_smooth = np.array([
        cook_torrance_ggx(t, res["alpha"], res["Ks"], res["Rd"], theta_r)
        for t in theta_smooth
    ])
    ax.plot(theta_smooth, p_smooth, "-", lw=2, color="tomato", label="Modèle GGX")
    ax.axvline(theta_r, color="green", lw=1.2, ls="--",
               label=f"θr = {theta_r:.1f}°")
    ax.axvspan(theta_r - doi["delta_deg"], theta_r + doi["delta_deg"],
               alpha=0.12, color="green",
               label=f"Lobe ±{doi['delta_deg']:.0f}° (DOI)")
    ax.set_xlabel("θi (°)")
    ax.set_ylabel("BRDF (sr−1)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    chemin_pdf = os.path.join(dossier_sortie, f"{nom_echantillon}.pdf")
    fig.savefig(chemin_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)

    # ── Export CSV ──────────────────────────────────────────────────────────
    dossier_csv = str(parent_dir) + "/DataPlot"
    os.makedirs(dossier_csv, exist_ok=True)

    chemin_csv = os.path.join(dossier_csv, f"{nom_echantillon}.csv")
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["theta_i_deg", "BRDF_mesure_sr-1", "BRDF_fit_sr-1"])
        writer.writerows(zip(th, m*10, p*10))
    # ────────────────────────────────────────────────────────────────────────

    return chemin_pdf


# ══════════════════════════════════════════════
#  5b. EXPORT EXCEL DOI / CG
# ══════════════════════════════════════════════

def exporter_excel(resultats: List[dict],
                   chemin_excel: str = CHEMIN_EXCEL) -> str:
    """
    Exporte un fichier Excel (.xlsx) contenant, pour chaque échantillon :
      • Échantillon          : nom du fichier source
      • Hauteur pic spéc.   : valeur BRDF au maximum mesuré (sr⁻¹)
      • Pos. angulaire pic  : angle θi du maximum mesuré (°)
      • RMSE                : erreur quadratique moyenne globale (sr⁻¹)
      • RMSE_pic            : RMSE sur la zone du lobe spéculaire (sr⁻¹)
      • RMSE_fond           : RMSE sur la zone du fond diffus (sr⁻¹)
      • DOI (%)             : Distinctness of Image en pourcentage
      • CG                  : Contrast Gloss
      • alpha               : rugosité GGX
      • Ks                  : réflectance F0 (spéculaire)
      • Kd                  : albédo diffus (Rd)

    Les lignes sont classées du DOI le plus grand au plus petit.
    """
    if not resultats:
        print("  ⚠️  Aucun résultat à exporter.")
        return ""

    if not OPENPYXL_AVAILABLE:
        raise ImportError(
            "openpyxl est requis pour l'export Excel.\n"
            "Installez-le avec : pip install openpyxl"
        )

    # ── Préparation des données triées par DOI décroissant ────────
    rows = []
    for r in resultats:
        cg_val = r["CG"]["CG"] if isinstance(r["CG"], dict) else r["CG"]

        angles_arr   = np.array(r["angles"])
        measured_arr = np.array(r["measured"])
        idx_pic      = int(np.argmax(measured_arr))
        hauteur_pic  = float(measured_arr[idx_pic])
        pos_ang_pic  = float(angles_arr[idx_pic])

        rows.append({
            "echantillon": r["nom"],
            "hauteur_pic": hauteur_pic,
            "pos_ang_pic": pos_ang_pic,
            "rmse":        r["RMSE"],
            "rmse_pic":    r["RMSE_pic"],    # ← nouveau
            "rmse_fond":   r["RMSE_fond"],   # ← nouveau
            "doi_pct":     r["DOI_pct"],
            "cg":          cg_val,
            "alpha":       r["alpha"],
            "Ks":          r["Ks"],
            "Kd":          r["Rd"],
        })
    rows.sort(key=lambda x: x["doi_pct"], reverse=True)

    # ── Styles ────────────────────────────────────────────────────
    wb = Workbook()
    ws = wb.active
    ws.title = "Résultats BRDF-GGX"

    COLOR_HEADER_BG = "1F4E79"
    COLOR_HEADER_FG = "FFFFFF"
    COLOR_ROW_ALT   = "D6E4F0"
    COLOR_BORDER    = "BDD7EE"

    thin   = Side(style="thin", color=COLOR_BORDER)
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    font_title  = Font(name="Arial", bold=True, size=13, color="1F4E79")
    font_sub    = Font(name="Arial", italic=True, size=9, color="666666")
    font_header = Font(name="Arial", bold=True, color=COLOR_HEADER_FG, size=11)
    font_data   = Font(name="Arial", size=10)

    fill_header = PatternFill("solid", start_color=COLOR_HEADER_BG)
    fill_alt    = PatternFill("solid", start_color=COLOR_ROW_ALT)
    fill_white  = PatternFill("solid", start_color="FFFFFF")

    align_center = Alignment(horizontal="center", vertical="center")
    align_left   = Alignment(horizontal="left",   vertical="center")

    # ── Titre ─────────────────────────────────────────────────────
    NB_COLS  = 11                                   # ← 9 → 11
    merge_end = chr(ord("A") + NB_COLS - 1)         # → "K"
    ws.merge_cells(f"A1:{merge_end}1")
    ws["A1"] = "Résultats BRDF-GGX — Paramètres complets"
    ws["A1"].font      = font_title
    ws["A1"].alignment = align_center
    ws.row_dimensions[1].height = 28

    ws.merge_cells(f"A2:{merge_end}2")
    ws["A2"] = "Classement par DOI décroissant"
    ws["A2"].font      = font_sub
    ws["A2"].alignment = align_center
    ws.row_dimensions[2].height = 16

    # ── En-têtes colonnes ─────────────────────────────────────────
    headers = [
        "Échantillon",
        "Hauteur pic spéc. (sr⁻¹)",
        "Pos. angulaire pic (°)",
        "RMSE (sr⁻¹)",
        "RMSE pic (sr⁻¹)",      # ← nouveau
        "RMSE fond (sr⁻¹)",     # ← nouveau
        "DOI (%)",
        "CG",
        "alpha",
        "Ks",
        "Kd",
    ]
    col_formats = [
        None,             # Échantillon  → texte
        "0.000000E+00",   # Hauteur pic
        "0.00",           # Pos. angulaire
        "0.000000E+00",   # RMSE global
        "0.000000E+00",   # RMSE pic     ← nouveau
        "0.000000E+00",   # RMSE fond    ← nouveau
        "0.0000",         # DOI
        "0.0000",         # CG
        "0.000000",       # alpha
        "0.000000",       # Ks
        "0.000000",       # Kd
    ]
    col_widths = [32, 26, 24, 20, 20, 20, 12, 12, 12, 12, 12]

    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=3, column=col_idx, value=header)
        cell.font      = font_header
        cell.fill      = fill_header
        cell.alignment = align_center
        cell.border    = border
    ws.row_dimensions[3].height = 22

    # ── Données ───────────────────────────────────────────────────
    data_keys = [
        "echantillon", "hauteur_pic", "pos_ang_pic",
        "rmse", "rmse_pic", "rmse_fond",            # ← rmse_pic / rmse_fond ajoutés
        "doi_pct", "cg", "alpha", "Ks", "Kd",
    ]

    for i, row in enumerate(rows):
        excel_row = i + 4
        fill = fill_alt if i % 2 == 0 else fill_white

        for col_idx, (key, fmt, width) in enumerate(
                zip(data_keys, col_formats, col_widths), start=1):

            value = row[key]
            if isinstance(value, float):
                value = float(value)

            cell = ws.cell(row=excel_row, column=col_idx, value=value)
            cell.font      = font_data
            cell.fill      = fill
            cell.border    = border
            cell.alignment = align_left if col_idx == 1 else align_center
            if fmt:
                cell.number_format = fmt

        ws.row_dimensions[excel_row].height = 18

    # ── Largeurs de colonnes ──────────────────────────────────────
    for col_idx, width in enumerate(col_widths, start=1):
        ws.column_dimensions[chr(ord("A") + col_idx - 1)].width = width

    # ── Sauvegarde ────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(chemin_excel)), exist_ok=True)
    wb.save(chemin_excel)

    print(f"\n  📊 Excel exporté : {chemin_excel}")
    print(f"     {len(rows)} échantillon(s) — classés par DOI décroissant")
    print(f"     Colonnes : Échantillon | Hauteur pic | Pos. angulaire | "
          f"RMSE | RMSE pic | RMSE fond | DOI | CG | alpha | Ks | Kd")

    return chemin_excel


# ══════════════════════════════════════════════
#  6. FONCTION PRINCIPALE : un fichier
# ══════════════════════════════════════════════

def traiter_fichier(filepath: str,
                    brdf_spectralon: float = BRDF_SPECTRALON,   # conservé pour compatibilité
                    delta_doi: float = DELTA_DOI,
                    dossier_sortie: str = DOSSIER_SORTIE,
                    dossier_sortie_sans_res: str = DOSSIER_SORTIE_sans_res,
                    filepath_calib: Optional[str] = None,
                    verbose: bool = True) -> dict:

    os.makedirs(dossier_sortie, exist_ok=True)
    nom = os.path.splitext(os.path.basename(filepath))[0]

    if verbose:
        print(f"\n{'═'*55}")
        print(f"  Traitement : {nom}")
        print(f"{'═'*55}")

    # Chargement & calibration (sauvegarde BRDF/ automatique)
    # filepath_calib=None → auto-détection dans le même dossier que filepath
    angles, brdfs = load_and_calibrate(filepath, filepath_calib=filepath_calib)
    theta_r = THETA_R_CAMERA          # angle détecteur fixe (14°)

    if verbose:
        print(f"  θr fixe (caméra) : {theta_r:.1f}°\n")

    # Optimisation
    if verbose:
        print("  🔄 Optimisation...")
    res = optimize(angles, brdfs, theta_r)

    # DOI
    doi = compute_doi(res["alpha"], res["Ks"], res["Rd"],
                      res["theta_r_fit"], delta_deg=delta_doi)

    # Contrast Gloss
    idx_max    = np.argmax(brdfs)
    angle_apex = angles[idx_max]
    cg = compute_CG(res["Ks"], res["Rd"])

    # Export PDF
    chemin_pdf = save_figure(res, cg,doi, res["theta_r_fit"], nom, dossier_sortie)
    chemin_pdf_sans_res = save_figure_sans_res(res,cg, doi,res["theta_r_fit"], nom, dossier_sortie_sans_res)

    if verbose:
        print(f"\n  ─── Résultats ───────────────────────────────")
        print(f"  alpha     = {res['alpha']:.6f}")
        print(f"  Ks        = {res['Ks']:.6f}")
        print(f"  Rd        = {res['Rd']:.6f}")
        print(f"  R²        = {res['R2']:.6f}")
        print(f"  RMSE      = {res['RMSE']:.4e} sr⁻¹")
        print(f"  RMSE_pic  = {res['RMSE_pic']:.4e} sr⁻¹")
        print(f"  RMSE_fond = {res['RMSE_fond']:.4e} sr⁻¹")
        print(f"  DOI       = {doi['DOI_pct']:.2f}")
        print(f"  CG        = {cg['CG']:.2f}")
        print(f"  📄 PDF sauvegardé : {chemin_pdf}")
        print(f"  📄 PDF sans résidus sauvegardé : {chemin_pdf_sans_res}")

    return {
        "nom":            nom,
        "fichier_pdf":    chemin_pdf,
        "fichier_pdf_sans_res":    chemin_pdf_sans_res,
        "theta_r":        theta_r,
        "alpha":          res["alpha"],
        "Ks":             res["Ks"],
        "Rd":             res["Rd"],
        "R2":             res["R2"],
        "RMSE":           res["RMSE"],
        "RMSE_pic":       res["RMSE_pic"],
        "RMSE_fond":      res["RMSE_fond"],
        "CG":             cg,
        "DOI":            doi["DOI"],
        "DOI_pct":        doi["DOI_pct"],
        "angles":         angles,
        "measured":       brdfs,
        "predicted":      res["predicted"],
    }


# ══════════════════════════════════════════════
#  7. FONCTION BATCH : liste de fichiers
# ══════════════════════════════════════════════

def traiter_liste(fichiers: List[str],
                  brdf_spectralon: float = BRDF_SPECTRALON,
                  delta_doi: float = DELTA_DOI,
                  dossier_sortie: str = DOSSIER_SORTIE,
                  dossier_sortie_sans_res: str = DOSSIER_SORTIE_sans_res,
                  chemin_excel: str = CHEMIN_EXCEL,
                  filepath_calib: Optional[str] = None,
                  verbose: bool = True) -> List[dict]:

    os.makedirs(dossier_sortie, exist_ok=True)
    resultats = []
    erreurs   = []

    print(f"\n{'╔' + '═'*53 + '╗'}")
    print(f"║  Traitement BRDF-GGX — {len(fichiers)} fichier(s){' '*max(0,23-len(str(len(fichiers))))}║")
    print(f"║  Dossier sortie : {dossier_sortie:<35}║")
    if filepath_calib:
        nom_c = os.path.basename(filepath_calib)
        print(f"║  Calibration    : {nom_c:<35}║")
    print(f"{'╚' + '═'*53 + '╝'}\n")

    for i, fpath in enumerate(fichiers, 1):
        print(f"[{i}/{len(fichiers)}] {os.path.basename(fpath)}")

        if not os.path.isfile(fpath):
            print(f"  ⚠️  Fichier introuvable, ignoré.\n")
            erreurs.append({"fichier": fpath, "erreur": "Fichier introuvable"})
            continue

        try:
            res = traiter_fichier(
                fpath,
                brdf_spectralon=brdf_spectralon,
                delta_doi=delta_doi,
                dossier_sortie=dossier_sortie,
                dossier_sortie_sans_res=dossier_sortie_sans_res,
                filepath_calib=filepath_calib,
                verbose=verbose,
            )
            resultats.append(res)

        except Exception as e:
            msg = str(e)
            print(f"  ❌ Erreur : {msg}\n")
            erreurs.append({"fichier": fpath, "erreur": msg})

    # ── Résumé final ──
    print(f"\n{'═'*55}")
    print(f"  RÉSUMÉ — {len(resultats)}/{len(fichiers)} fichiers traités avec succès")
    print(f"{'═'*55}")
    if resultats:
        print(f"  {'Échantillon':<25} {'α':>7} {'Ks':>7} {'Rd':>7} "
              f"{'R²':>7} {'DOI%':>7}")
        print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
        for r in resultats:
            cg_val = r['CG']['CG'] if isinstance(r['CG'], dict) else r['CG']
            print(f"  {r['nom']:<25} {r['alpha']:>7.4f} {r['Ks']:>7.4f} "
                  f"{r['Rd']:>7.4f} {r['R2']:>7.4f} {r['DOI_pct']:>6.1f}%"
                  f"{cg_val:>7.4f}")

    if erreurs:
        print(f"\n  ⚠️  {len(erreurs)} fichier(s) en erreur :")
        for e in erreurs:
            print(f"     • {os.path.basename(e['fichier'])} : {e['erreur']}")

    # ── Export CSV récapitulatif DOI ──
    if resultats:
        chemin_csv = os.path.join(dossier_sortie, "_Résultat_Final.csv")
        df_doi = pd.DataFrame([
            {"echantillon": r["nom"], "DOI": r["DOI"]}
            for r in resultats
        ])
        df_doi.to_csv(chemin_csv, index=False)
        print(f"\n  📊 CSV DOI sauvegardé : {chemin_csv}")

        # ── Export Excel DOI + CG ──────────────────────────────────
        exporter_excel(resultats, chemin_excel=chemin_excel)
        print('Excel Sauvegardé')

    print(f"  📁 PDFs disponibles dans : {os.path.abspath(dossier_sortie)}/")
    print(f"  📁 PDFs sans résidus disponibles dans : {os.path.abspath(dossier_sortie_sans_res)}/")
    print(f"{'═'*55}\n")

    return resultats


# ══════════════════════════════════════════════
#  8. FONCTION DOSSIER : scan automatique
# ══════════════════════════════════════════════

def traiter_dossier(dossier_entree: str,
                    brdf_spectralon: float = BRDF_SPECTRALON,
                    delta_doi: float = DELTA_DOI,
                    dossier_sortie: Optional[str] = None,
                    dossier_sortie_sans_res: Optional[str] = None,
                    chemin_excel: str = CHEMIN_EXCEL,
                    motif_calib: str = MOTIF_CALIB,
                    verbose: bool = True) -> List[dict]:

    dossier_entree = os.path.abspath(dossier_entree)

    if not os.path.isdir(dossier_entree):
        raise NotADirectoryError(f"Dossier introuvable : {dossier_entree}")

    # Dossier de sortie par défaut : à côté du dossier d'entrée
    if dossier_sortie is None:
        parent = os.path.dirname(dossier_entree)
        dossier_sortie = os.path.join(parent, DOSSIER_SORTIE)

    if dossier_sortie_sans_res is None:
        parent = os.path.dirname(dossier_entree)
        dossier_sortie_sans_res = os.path.join(parent, DOSSIER_SORTIE_sans_res)

    # ── Collecte de tous les .csv du dossier ─────────────────────
    tous_csv = sorted([
        os.path.join(dossier_entree, f)
        for f in os.listdir(dossier_entree)
        if f.lower().endswith(".csv")
    ])

    if not tous_csv:
        print(f"⚠️  Aucun fichier .csv trouvé dans : {dossier_entree}")
        return []

    # ── Identification du fichier de calibration ──────────────────
    fichiers_calib = [
        f for f in tous_csv
        if motif_calib in os.path.basename(f).lower()
    ]

    if not fichiers_calib:
        raise FileNotFoundError(
            f"Aucun fichier de calibration (motif '{motif_calib}') "
            f"trouvé dans : {dossier_entree}\n"
            f"Vérifiez que le nom du fichier contient '{motif_calib}' "
            f"ou modifiez MOTIF_CALIB en tête de brdf_ggxV4.py."
        )

    filepath_calib = fichiers_calib[0]
    if len(fichiers_calib) > 1:
        print(f"⚠️  Plusieurs fichiers calib détectés :")
        for fc in fichiers_calib:
            print(f"     • {os.path.basename(fc)}")
        print(f"   Utilisation de : {os.path.basename(filepath_calib)}")

    # ── Échantillons = tous les CSV sauf la (les) calibration(s) ──
    fichiers = [f for f in tous_csv if f not in fichiers_calib]

    print(f"📂 Dossier scanné : {dossier_entree}")
    print(f"   {len(tous_csv)} fichier(s) .csv détecté(s)")
    print(f"   Calibration : {os.path.basename(filepath_calib)}")
    print(f"   Échantillons à traiter : {len(fichiers)}")

    if not fichiers:
        print("⚠️  Aucun fichier échantillon à traiter (seul le fichier de "
              "calibration a été trouvé).")
        return []

    return traiter_liste(
        fichiers,
        brdf_spectralon=brdf_spectralon,
        delta_doi=delta_doi,
        dossier_sortie=dossier_sortie,
        dossier_sortie_sans_res=dossier_sortie_sans_res,
        chemin_excel=chemin_excel,
        filepath_calib=filepath_calib,
        verbose=verbose,
    )


# ══════════════════════════════════════════════
#  POINT D'ENTRÉE — exécution directe
# ══════════════════════════════════════════════

if __name__ == "__main__":

    # ── Modifiez uniquement ces lignes ───────────────────────────────
    DOSSIER_CSV  = str(parent_dir) + "/csv_output"
    EXCEL_SORTIE = str(parent_dir) + "/Résultat_Final.xlsx"
    # ─────────────────────────────────────────────────────────────────
    # Le dossier doit contenir :
    #   • un fichier de calibration dont le nom contient MOTIF_CALIB
    #     (défaut : "calib")  → sera exclu du traitement automatiquement
    #   • tous les fichiers échantillons (.csv)
    # Pour changer le motif de détection : modifiez MOTIF_CALIB en tête
    # de fichier, ou passez motif_calib=… à traiter_dossier().
    # ─────────────────────────────────────────────────────────────────

    traiter_dossier(DOSSIER_CSV, chemin_excel=EXCEL_SORTIE)