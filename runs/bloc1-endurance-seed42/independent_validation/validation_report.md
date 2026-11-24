# Rapport de validation et de robustesse

- **Moteur :** AeroSandbox VortexLatticeMethod
- **Run :** `runs/bloc1-endurance-seed42` (critère `endurance`)
- **Aile :** envergure 2.377 m, surface 0.439 m², CMA 0.190 m, masse 2.247 kg

## Validation aérodynamique indépendante

- Au point de croisière (V=16.0 m/s), CL=0.3235, α=4.484°.
- Cm au repère aérodynamique : 0.033480; Cm transféré au CG d'équilibre : 6.94e-18.
- Cm_alpha au CG requis : -0.454471/rad; marge statique : 8.76 % CMA.
- Cn_beta : **0.0001120/rad** (alerte : inférieur à 0,001/rad).
- Le VLM d'une aile seule ne comprend ni dérive ni fuselage : cette faible valeur positive confirme une stabilité directionnelle marginale dans le modèle analysé.
- Finesse maximale de la polaire : 25.07 à α=10.00°. Le Cx total additionne le CD du VLM et une estimation séparée de traînée parasite (CD0=0.01612); ce n'est pas une polaire visqueuse CFD.

## Faisabilité du centrage

- CG aérodynamique requis : x=0.09211 m.
- Plage indicative de 15–30 % CMA : [0.09278, 0.12135] m.
- **Indéterminé :** aucun inventaire réel des masses et positions n'a été fourni. Le CG aérodynamique requis est calculé, mais la faisabilité du placement de la batterie et du CG réel ne peut pas être conclue.
- Pour vérifier le montage réel, fournir `--mass-breakdown` avec les masses et positions longitudinales des composants; le composant mobile (par exemple la batterie) peut préciser `x_bounds_m`.

## Sensibilité

| Perturbation | Autonomie (min) | Δ autonomie | V endurance (m/s) | Δ V | Marge statique (% CMA) |
|---|---:|---:|---:|---:|---:|
| Référence | 130.36 | — | 10.86 | — | 8.76 |
| traînée parasite -10% | 136.72 | +4.87 % | 10.86 | +0.00 % | 8.76 |
| traînée parasite +10% | 124.57 | -4.44 % | 10.86 | -0.00 % | 8.76 |
| masse totale -10% | 146.49 | +12.37 % | 10.30 | -5.13 % | 9.72 |
| masse totale +10% | 116.92 | -10.31 % | 11.38 | +4.88 % | 7.97 |
| CG avant -5% CMA | 130.36 | +0.00 % | 10.86 | +0.00 % | 13.76 |
| CG arrière +5% CMA | 130.36 | +0.00 % | 10.86 | +0.00 % | 3.76 |

Les variations de CG ne modifient pas l'autonomie dans ce modèle sans gouvernes ni traînée de compensation; elles ne font que déplacer la marge statique.

## Bilan

**Design fragile** : Cn_beta est sous le seuil d'alerte et les perturbations de masse/traînée produisent des variations d'autonomie significatives.
Cette conclusion est limitée au modèle VLM et aux estimations de traînée/masse décrites ci-dessus; elle ne remplace ni une validation physique du centrage, ni un essai en vol.
