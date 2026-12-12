"""Lancement en ligne de commande :  python -m droneopt.run job.json sortie/ [config_materiel.json]"""

import sys

from .config import JobConfig
from .optimizer import run_job

if __name__ == "__main__":
    if len(sys.argv) not in {3, 4}:
        sys.exit("usage : python -m droneopt.run job.json dossier_de_sortie [config_materiel.json]")
    job = JobConfig.from_json(sys.argv[1])
    if len(sys.argv) == 4:
        job.load_hardware_json(sys.argv[3])
    run_job(job, sys.argv[2])
