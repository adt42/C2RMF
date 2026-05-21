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
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 2

"""
luncher.py
───────────
Code de lancement de gestion et sauvegarde de la pipeline de traitement d'un dossier de mesure.

"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import brdf_ggxV6  # type: ignore

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

choix = str(input("Choix du fichier .csv à traiter\n csv_output ou MesCorr ?\n\n  1 → csv_output\n  2 → MesCorr\n"))
print("Vous avez choisi :", "csv_output" if choix == "1" else "MesCorr")

if choix == "1":
    DOSSIER_CSV = str(parent_dir) + "/csv_output"                               
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()

    # Sauvegarder les flux originaux
    original_stdout = sys.stdout  
    original_stderr = sys.stderr  

    log_file = open(str(parent_dir) + '/Résultats_Complets.txt', 'w') 
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    EXCEL_SORTIE = str(parent_dir) + "/RésultatsAvantSuppDesPts.xlsx" 
    brdf_ggxV6.traiter_dossier(DOSSIER_CSV, chemin_excel=EXCEL_SORTIE)

    # Restaurer les flux AVANT de fermer le fichier 
    #sys.stdout = original_stdout
    #sys.stderr = original_stderr
    #log_file.close()

    #os.system('cls' if os.name == 'nt' else 'clear')

    #log_file.close()

    #os.system('cls' if os.name == 'nt' else 'clear')

else:
    EXCEL_SORTIE = str(parent_dir) + "/Résultat_Final.xlsx" 
    DOSSIER_CSV = str(parent_dir) + '/MesCorr' 
    brdf_ggxV6.traiter_dossier(DOSSIER_CSV, chemin_excel=EXCEL_SORTIE)