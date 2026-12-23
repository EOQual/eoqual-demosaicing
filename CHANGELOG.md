# Change Log

## Version History

0.3.2 (2026-12-23)

:   -   Exemples `joint_denoising_study.py`,
        `demosaicing_noise_benchmark.py` et `real_data_protocol.py`
        (`--simulate`) : l'image se donne aussi par son nom dans le
        catalogue d'eoqual-images (`capitole_2048`), seul l'extrait
        utilisé étant lu (`examples/_images.py`, groupe de dépendances
        optionnel `examples`).

0.3.1 (2026-12-19)

:   -   eoqual-core épinglé sur v0.7.0, pour rester installable avec les
        autres modules EOQual qui en utilisent les nouveautés. Aucun
        changement de code ni de comportement.

0.3.0 (2026-12-19)

:   -   eoqual-core épinglé sur v0.6.0 (modules rangés en
        sous-paquets) : imports `eoqual.core.sensor.bayer` et
        `eoqual.core.image.detrend`. Aucun changement de
        comportement.
    -   Nommage PEP 8 (snake_case, avec exception pour la notation
        physique et mathématique, dont les canaux `R`, `Gr`, `Gb`, `B`).
        **Fonctions renommées** dans `core.bayer` :
        `get_mosaic_masks_rgb` (ex-`get_mosaic_masks_RGB`) et
        `get_mosaic_masks_ggrb` (ex-`get_mosaic_masks_GGRB`). Modules
        internes des méthodes ARI et RI renommés (`backends/ari/lib/`,
        `backends/ri/lib/`, ex. `ari_green_interpolation.py`), sans
        changement de résultat ; `demosaic()` et le registre des méthodes
        sont inchangés.
    -   Référence technique découpée en documents spécialisés dans
        `docs/technique/` (méthodes génériques, propres, publiées ;
        démosaïçage et bruit dans `bruit/`) ; les chapitres gardent leur
        numéro.
    -   Documentation réorganisée : documents techniques dans
        `docs/technique/`, publiés avec l'API et les notes de version
        par Sphinx et MyST (`docs/`). Les documents décrivent l'état
        présent ; ce qui change d'une version à l'autre est dans ce
        fichier, et les variantes de méthode écartées sont décrites au
        présent dans les documents.

0.2.2 (2026-11-18)

:   -   **Notation du modèle de bruit : σ² = a + b·L** (`a` plancher, `b` pente ; bruit stationnaire a = σ², b = 0), commune à tous les modules EOQual, eoqual-measure 0.4.0 compris (dont la PTC suit désormais les mêmes lettres). Lettres inversées par rapport à 0.2.1.
        Chapitre 11, `README.md`, exemples et notebook. ⚠️ **`examples/real_data_protocol.py`** : `--a` est de nouveau le plancher (DN²) et `--b` la pente (DN) ; `noise_model_to_normalized(a_dn, b_dn, …)` suit la même convention (a = a_DN/S², b = b_DN/S).

0.2.1 (2026-11-17)

:   -   **Notation du modèle de bruit alignée sur eoqual-measure** : **σ² = a·L + b**, `a` pente (1/gain), `b` plancher (bruit de lecture²) ; les `a` et `b` de la PTC d'eoqual-measure s'emploient tels quels. Les versions précédentes notaient `var = a + b·L`, lettres inversées.
        Chapitre 11, `README.md`, exemples et notebook. ⚠️ **`examples/real_data_protocol.py`** : `--a` est désormais la pente (DN) et `--b` le plancher (DN²), comme `measure_ptc` ; `noise_model_to_normalized(a_dn, b_dn, …)` suit la même convention.
    -   Renvois vers eoqual-denoising mis à jour (§4 à §6, `OPTIMISATION.md`).

0.2.0 (2026-11-04)

:   -   **Démosaïçage et bruit** (REFERENCE_TECHNIQUE.md chapitre 11) :
        modèle physique du bruit du capteur (``var = a + b·L``),
        propagation du bruit par le démosaïçage (κ_Y, κ_U, κ_V mesurés
        pour les 26 méthodes), règle ``σ = √κ_Y + 0.2`` pour le
        débruiteur (validée à 0.1 dB près), analyse de Jin, Facciolo &
        Morel (2020), étude de 16 chaînes et comparaison des
        démosaïqueurs (qualité et temps de calcul) sur l'Orthophotoplan
        2024 de Toulouse Métropole. Scripts
        `examples/joint_denoising_study.py` et
        `examples/demosaicing_noise_benchmark.py` ; figures dans
        `docs/figures/joint_denoising/`. Renvois croisés avec
        eoqual-denoising (§10).
    -   **Mode opératoire sur données réelles** (§11.11) :
        `examples/real_data_protocol.py` (HA et GBTF, conversion des
        unités du modèle de bruit, balayage de C, bruit de chrominance
        résiduel et détails conservés sans vérité terrain, vignettes ;
        mode `--simulate`) et notebook Plotly
        `examples/demosaicing_noise.ipynb` ; tests
        `tests/test_real_data_protocol.py`.
    -   Renvois internes du §9 corrigés (§10 au lieu de §11).
    -   **Compatibilité NumPy 2 des méthodes `colour_*`** : contraintes
        colour-demosaicing (0.2.6 sous Python 3.10, >= 0.2.7 de 3.11 à
        3.14) et colour-science (0.4.5-0.4.6 sous 3.10, >= 0.4.7 ensuite).
        Avec `colour-demosaicing = "*"`, Poetry retombait sur une ancienne
        version qui utilise `np.float_` (supprimé dans NumPy 2) : échec de
        `test_method_smoke[colour_bilinear]` en CI.
    -   Intégration continue des tests (`.github/workflows/tests.yml`).
    -   `license.txt` : titulaire des droits (Olivier Amram) au lieu du
        nom du module.
    -   **Correction** : `core/bayer.py::extract_channel` traitait le
        motif `GBRG` comme `BGGR` (B en haut à gauche, R en bas à droite)
        au lieu de `G B` / `R G`. Les méthodes d'interpolation génériques
        (`backends/interpolation/generic.py`) inversaient donc R et B, et
        décalaient G, sur une mosaïque `GBRG`. Les autres motifs, et les
        méthodes qui passent par `get_mosaic_masks_GGRB`, n'étaient pas
        concernés. Test de cohérence des quatre motifs ajouté
        (`tests/test_bayer.py`).
    -   **Dépendance à eoqual-core** (épinglée sur `v0.1.0`) : les
        fonctions de `core/bayer.py` (`extract_channel`,
        `get_mosaic_masks_GGRB`, `get_mosaic_masks_RGB`,
        `extract_bayer_separated_planes`, `rgb_to_bayer`) dérivent
        désormais de la table unique de motifs d'`eoqual.core.bayer`.
        Signatures, types et sorties inchangés (vérifié sur les quatre
        motifs et toutes les méthodes du registre).

0.1.0 (2026-09-06)

:   -   Première version publique.
    -   **26 méthodes** cataloguées : interpolation générique
        (`interp_bilinear`, `interp_bicubic`, `interp_spline`), OpenCV
        (`opencv_bilinear`, `opencv_vng`, `opencv_ea`), colour-demosaicing
        (`colour_bilinear`, `colour_malvar2004`, `colour_menon2007`),
        implémentations propres du projet (`bilinear`,
        `green_edge_based`, `malvar_bilateral`, `edge_aware`,
        `edge_aware_simplified`, `ahd`, `mrf`), `malvar` (adapté de
        prysm), la famille IPOL (`ha`, `ari`, `ri`, `gbtf`, `mlri`,
        `wmlri`), `dlmmse` (Zhang & Wu, réimplémenté depuis une source
        BSD de Pascal Getreuer), `cdm` (Zhang, Wu, Buades & Li —
        interpolation directionnelle + seuillage non local) et `lslcd`
        (Dubois — démultiplexage luma-chroma fréquentiel).
    -   Registre central unique (`config.py::METHODS_CONFIGS`) et
        dispatcher générique `eoqual.demosaicing.runner.demosaic(image,
        method=...)`, en plus de l'import direct de chaque fonction.
    -   Audit de licence complet des sources amont
        (`THIRD_PARTY_LICENSES.md`) : vérification directe (fichier
        LICENSE, champ `license` de l'API GitHub) pour chaque dépendance
        tierce ou code adapté. Aucune méthode cataloguée n'est écartée
        pour raison de licence à ce jour ; les méthodes non implémentées
        sont documentées en roadmap (`THIRD_PARTY_LICENSES.md` §3).
    -   Documentation : `README.md` (installation, catalogue, licence),
        `REFERENCE_TECHNIQUE.md` (principe/implémentation/limites par
        méthode), `THIRD_PARTY_LICENSES.md` (audit des licences
        tierces), `CONTRIBUTING.md` (signaler un bug, proposer/
        implémenter une méthode).
    -   Tests : smoke tests (`tests/test_backends.py`, 26/26 méthodes)
        sur une image Bayer réelle (suite Kodak), exemples
        (`examples/`).

## Évolutions futures

Voir `THIRD_PARTY_LICENSES.md` §4 (pistes de remédiation sur
`LSLCD-NE`, `RCD`, `SSD`) et `CONTRIBUTING.md` (proposer/implémenter
une méthode).
