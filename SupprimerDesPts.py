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
luncher.py
───────────
Code de permettant de lire un dossier de mesures avec fit et de supprimer des points de mesure en vue d'un nouveau traitement ultérieurement.

Le code demande un dossier d'entré qui doit contenir des fichiers .csv avec: theta, mesures, fit
Le code demande un dossier de sortie où seront stocker des fichier .csv avec: theta, mesures_corrigées 

"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
import numpy as np



script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

def process_csv(input_folder: str, output_folder: str) -> None:
    """
    Lit les fichiers .csv sans en-tête dans input_folder, renomme les colonnes
    (Theta, Mesure, Fit), affiche un graphique interactif permettant de
    sélectionner des points de Mesure à supprimer, puis sauvegarde un nouveau
    .csv sans ces points dans output_folder.

    Args:
        input_folder  : chemin du dossier contenant les fichiers .csv sources.
        output_folder : chemin du dossier où seront écrits les fichiers traités.
    """
    os.makedirs(output_folder, exist_ok=True)

    csv_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".csv")]
    if not csv_files:
        print(f"Aucun fichier .csv trouvé dans : {input_folder}")
        return

    for filename in csv_files:
        filepath = os.path.join(input_folder, filename)
        print(f"\n── Traitement : {filename}")

        # ── Lecture ────────────────────────────────────────────────────────────
        df = pd.read_csv(filepath, dtype=float)
        df.columns = ["Theta", "Mesure", "Fit"]

        # Indices des points sélectionnés pour suppression
        selected_indices: set[int] = set()

        # ── Figure ─────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.subplots_adjust(bottom=0.18)
        fig.canvas.manager.set_window_title(filename)

        # Tracé Fit (non cliquable)
        (line_fit,) = ax.plot(
            df["Theta"], df["Fit"],
            color="steelblue", linewidth=1.5, label="Fit", zorder=1
        )

        # Tracé Mesure — points cliquables (picker activé)
        (scatter_mesure,) = ax.plot(
            df["Theta"], df["Mesure"],
            "o", color="darkorange", markersize=6,
            label="Mesure", picker=8, zorder=2        # picker = tolérance px
        )

        # Tracé des points sélectionnés (rouge)
        (scatter_selected,) = ax.plot(
            [], [], "x", color="red", markersize=9,
            markeredgewidth=2, label="À supprimer", zorder=3
        )

        ax.set_xlabel("Theta")
        ax.set_ylabel("Valeur")
        ax.set_title(
            f"{filename}\n"
            "Clic gauche : sélectionner/désélectionner un point de Mesure"
        )
        ax.legend(handles=[
            line_fit,
            scatter_mesure,
            mpatches.Patch(color="red", label="À supprimer"),
        ])
        ax.grid(True, linestyle="--", alpha=0.5)

        # ── Mise à jour de l'affichage des points sélectionnés ─────────────────
        def refresh_selected():
            if selected_indices:
                xs = df["Theta"].iloc[sorted(selected_indices)].values
                ys = df["Mesure"].iloc[sorted(selected_indices)].values
            else:
                xs, ys = [], []
            scatter_selected.set_data(xs, ys)
            fig.canvas.draw_idle()

        # ── Gestionnaire de clic sur les points Mesure ─────────────────────────
        def on_pick(event):
            if event.artist is not scatter_mesure:
                return
            for idx in event.ind:                  # peut y avoir plusieurs hits
                if idx in selected_indices:
                    selected_indices.discard(idx)
                    print(f"  Désélectionné → index {idx}  (Theta={df['Theta'].iloc[idx]})")
                else:
                    selected_indices.add(idx)
                    print(f"  Sélectionné   → index {idx}  (Theta={df['Theta'].iloc[idx]})")
            refresh_selected()

        fig.canvas.mpl_connect("pick_event", on_pick)

        # ── Bouton « Tout désélectionner » ─────────────────────────────────────
        ax_clear = plt.axes([0.15, 0.04, 0.22, 0.07])
        btn_clear = Button(ax_clear, "Tout désélectionner", color="lightyellow")

        def on_clear(event):
            selected_indices.clear()
            print("  Sélection effacée.")
            refresh_selected()

        btn_clear.on_clicked(on_clear)

        # ── Bouton « Valider et sauvegarder » ──────────────────────────────────
        ax_save = plt.axes([0.63, 0.04, 0.22, 0.07])
        btn_save = Button(ax_save, "Valider et sauvegarder", color="lightgreen")

        def on_save(event):
            df_clean = df.drop(index=sorted(selected_indices)).reset_index(drop=True)
            df_clean = df_clean[["Theta", "Mesure"]].sort_values("Theta").reset_index(drop=True)
            out_path = os.path.join(output_folder, filename)
            df_clean.to_csv(out_path, header=False, index=False)
            n_removed = len(selected_indices)
            print(f"  ✓ {n_removed} point(s) supprimé(s). Fichier sauvegardé : {out_path}")
            plt.close(fig)

        btn_save.on_clicked(on_save)

        plt.show()   # bloquant : attend la fermeture avant le fichier suivant

choix = str(input("Choix du INPUT Folder à traiter\n Lequel ?\n\n  1 → DataPlot\n  2 → MesCorr\n"))
print("Vous avez choisi :", "DataPlot" if choix == "OUI" else "MesCorr")

if choix == "1":
    INPUT_Folder = str(parent_dir) + '/DataPlot'
else:
    INPUT_Folder = str(parent_dir) + '/MesCorr'

OUTPUT_Folder = str(parent_dir) + '/MesCorr'

process_csv(INPUT_Folder, OUTPUT_Folder)

