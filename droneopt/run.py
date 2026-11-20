"""Lancement en ligne de commande :  python -m droneopt.run job.json sortie/"""
import sys

from .config import JobConfig
from .optimizer import run_job

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage : python -m droneopt.run job.json dossier_de_sortie")
    run_job(JobConfig.from_json(sys.argv[1]), sys.argv[2])
