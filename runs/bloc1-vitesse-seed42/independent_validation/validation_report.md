# Rapport de validation et de robustesse

- **Moteur :** AeroSandbox VortexLatticeMethod
- **Run :** `runs/bloc1-vitesse-seed42` (critère `vmax`)
- **Aile :** envergure 1.001 m, surface 0.188 m², CMA 0.193 m, masse 1.727 kg

## Validation aérodynamique indépendante

- Au point de croisière (V=16.0 m/s), CL=0.5796, α=8.841°.
- Cm au repère aérodynamique : 0.046350; Cm transféré au CG d'équilibre : 6.94e-18.
- Cm_alpha au CG requis : -0.249251/rad; marge statique : 6.13 % CMA.
- Cn_beta : **0.0001626/rad** (alerte : inférieur à 0,001/rad).
- Le VLM d'une aile seule ne comprend ni dérive ni fuselage : cette faible valeur positive confirme une stabilité directionnelle marginale dans le modèle analysé.
- Finesse maximale de la polaire : 15.37 à α=8.50°. Le Cx total additionne le CD du VLM et une estimation séparée de traînée parasite (CD0=0.01757); ce n'est pas une polaire visqueuse CFD.

## Faisabilité du centrage

- CG aérodynamique requis : x=0.06940 m.
- Plage indicative de 15–30 % CMA : [0.06554, 0.09448] m.
- **Indéterminé :** aucun inventaire réel des masses et positions n'a été fourni. Le CG aérodynamique requis est calculé, mais la faisabilité du placement de la batterie et du CG réel ne peut pas être conclue.
- Pour vérifier le montage réel, fournir `--mass-breakdown` avec les masses et positions longitudinales des composants; le composant mobile (par exemple la batterie) peut préciser `x_bounds_m`.

## Sensibilité

| Perturbation | Autonomie (min) | Δ autonomie | V endurance (m/s) | Δ V | Marge statique (% CMA) |
|---|---:|---:|---:|---:|---:|
| Référence | 86.20 | — | 14.70 | — | 6.13 |
| traînée parasite -10% | 89.17 | +3.44 % | 14.70 | -0.00 % | 6.13 |
| traînée parasite +10% | 83.43 | -3.22 % | 14.70 | -0.00 % | 6.13 |
| masse totale -10% | 98.23 | +13.96 % | 13.95 | -5.13 % | 6.79 |
| masse totale +10% | 76.40 | -11.37 % | 15.42 | +4.88 % | 5.59 |
| CG avant -5% CMA | 86.20 | +0.00 % | 14.70 | +0.00 % | 11.13 |
| CG arrière +5% CMA | 86.20 | +0.00 % | 14.70 | +0.00 % | 1.13 |

Les variations de CG ne modifient pas l'autonomie dans ce modèle sans gouvernes ni traînée de compensation; elles ne font que déplacer la marge statique.

## Bilan

**Design fragile** : Cn_beta est sous le seuil d'alerte et les perturbations de masse/traînée produisent des variations d'autonomie significatives.
Cette conclusion est limitée au modèle VLM et aux estimations de traînée/masse décrites ci-dessus; elle ne remplace ni une validation physique du centrage, ni un essai en vol.
