"""French names mapped to their English twins. One line per name, nothing else.

This is the French dictionary (``docs/fr/reference/dictionnaire.md``), as code.
No accents in names: ``reflechit_avec``, not ``réfléchit_avec``.
"""

from __future__ import annotations

#: ``sb.<français>`` -> ``sb.<english>``: functions, and things made by functions.
FONCTIONS: dict[str, str] = {
    # 1. numbers and blame
    "nombres": "numbers",
    "zeros": "zeros",
    "uns": "ones",
    "hasard": "random",
    "empiler": "stack",
    "sans_blame": "no_blame",
    # 2. what it looks at, what it answers
    "colonnes": "columns",
    "image": "image",
    "phrases": "sentences",
    "un_parmi": "one_of",
    "oui_ou_non": "yes_or_no",
    "plusieurs_parmi": "some_of",
    "un_nombre": "a_number",
    "mot_suivant": "next_word",
    # 3. layers
    "neurones": "neurons",
    "chercheur_de_motifs": "pattern_finder",
    "retrecir": "shrink",
    "aplatir": "flatten",
    "oublier_expres": "forget_on_purpose",
    "rendre_equitable": "make_it_fair",
    "chambouler": "mess_with_it",
    "mots_en_nombres": "word_to_numbers",
    "ecraser": "mash",
    "retient_l_ordre": "remembers_order",
    "faire_attention": "pay_attention",
    "numero_de_place": "position_tag",
    "garder_stable": "keep_it_steady",
    "raccourci": "shortcut",
    "bloc_de_reflexion": "thinking_block",
    # 3. activations
    "ignorer_negatifs": "ignore_negatives",
    "ignorer_negatifs_en_douceur": "smooth_ignore_negatives",
    "ecraser01": "squash01",
    "ecraser_des_deux_cotes": "squash_both_ways",
    "en_pourcentages": "into_percentages",
    "swish": "swish",
    # 4. data
    "depuis_listes": "from_lists",
    "depuis_csv": "from_csv",
    "depuis_dossier": "from_folder",
    "vers_dossier": "to_folder",
    "depuis_phrases": "from_sentences",
    "depuis_texte": "from_text",
    "diviser": "split",
    "melanger": "shuffle",
    "jeter_un_oeil": "peek",
    # 5. learning
    "se_tromper_moins": "be_wrong_less",
    "a_quel_point_faux": "how_wrong",
    "meme_chance": "same_luck",
    "erreur_au_carre": "squared_error",
    "surprise": "surprise",
    "surprise_oui_non": "yes_no_surprise",
    # 7. the machine
    "ce_que_je_peux_me_payer": "what_can_i_afford",
    # 10. language models
    "fabriquer_un_decoupeur": "make_chopper",
    "invoquer": "summon",
    # 11. keeping
    "ouvrir": "open",
    "garder_nombres": "keep_numbers",
    "ouvrir_nombres": "open_numbers",
    # 14. the engine
    "tourner_sur": "run_on",
    "moteur": "engine",
}

#: ``sb.<Français>`` -> ``sb.<English>``: the classes.
CLASSES: dict[str, str] = {
    "Cerveau": "Brain",
    "Bavard": "Blabber",
    "Couche": "Layer",
    "Nombres": "Numbers",
    "Donnees": "Dataset",
    "Texte": "Text",
    "Decoupeur": "Chopper",
    "PasMalins": "SmartSteps",
    "PasSimples": "PlainSteps",
}

#: ``sb.datasets.<français>`` -> ``sb.datasets.<english>``.
DATASETS: dict[str, str] = {
    "chiffres": "digits",
    "vetements": "clothes",
    "fleurs": "flowers",
    "maisons": "houses",
    "qui_l_a_fait": "who_did_it",
    "shakespeare": "shakespeare",
    "moliere": "moliere",
}

#: ``bro.<français>()`` -> ``bro.<english>()``, on every class that has the English one.
METHODES: dict[str, str] = {
    # a brain
    "regarde": "looks_at",
    "reflechit_avec": "thinks_with",
    "oublier_expres": "forget_on_purpose",
    "repond": "answers",
    "apprend_comme": "learns_like",
    "juge_par": "judged_by",
    "ralentir_avec_le_temps": "slow_down_over_time",
    "se_calmer": "calm_down",
    "arreter_quand_ca_saoule": "stop_when_bored",
    "faire_semblant_de_grosses_bouchees": "pretend_bigger_bites",
    "touche_pas": "dont_touch",
    "tu_peux_toucher": "touch_again",
    "voila_des_trucs": "here_is_stuff",
    "se_tromper_moins": "be_wrong_less",
    "a_quel_point_faux": "how_wrong",
    "deviner": "guess",
    "prouve_le": "prove_it",
    "a_quel_point_sur": "how_sure",
    "ou_ca_coince": "where_it_fails",
    "pires_reponses": "worst_guesses",
    "ce_qu_il_regarde": "what_it_looks_at",
    "ce_qu_il_voit": "what_it_sees",
    "qui_regarde_qui": "who_looks_at_whom",
    "montrer_les_progres": "show_progress",
    "pourquoi": "why",
    "montre_l_interieur": "show_me_inside",
    "garder": "keep",
    "peser": "weigh",
    "budget": "budget",
    "serrer": "squeeze",
    "tenir_dans": "fit_in",
    # a brain that writes
    "utilise_le_decoupeur": "uses_chopper",
    "decouper": "chop",
    "recoller": "unchop",
    "compter_les_morceaux": "count_pieces",
    "inventer_des_trucs": "make_stuff_up",
    "joue_le_role": "act_like",
    "discuter": "talk",
    "discuter_avec": "talk_with",
    "se_souvenir_jusqu_a": "remember_up_to",
    "apprendre_encore_un_peu": "learn_a_bit_more",
    "fusionner_ce_qu_il_a_appris": "merge_what_it_learned",
    # numbers
    "valeur": "item",
    "en_listes": "tolist",
    "somme": "sum",
    "moyenne": "mean",
    "reformer": "reshape",
    "aplatir": "flatten",
    "transposer": "transpose",
    "fenetres": "windows",
    "trouver_les_coupables": "find_who_to_blame",
    "oublier_blame": "forget_blame",
    # layers
    "reflechir": "think",
    "faire_connaissance": "get_to_know",
    "ce_qui_apprend": "learnable",
    "ce_qu_il_sait": "what_it_knows",
    "se_souvenir": "remember",
    # data
    "prendre": "pick",
    "exemple": "example",
    "bonnes_reponses": "right_answers",
    # a chopper
    "nombres": "numbers",
}

#: ``bro.<français>`` -> ``bro.<english>``: what it has, not what it does.
PROPRIETES: dict[str, str] = {
    "forme": "shape",
    "taille": "size",
    "type": "dtype",
    "nom": "name",
    "couches": "layers",
    "historique": "history",
    "decoupeur": "chopper",
    "contexte": "context",
    "role": "role",
    "morceaux": "pieces",
    "tours": "rounds",
    "premier": "first",
    "dernier": "last",
    "meilleur": "best",
}

#: ``fois=3`` -> ``times=3``: the names of settings, for every function and method.
MOTS_CLES: dict[str, str] = {
    "a_blamer": "blame_me",
    "nom": "name",
    "blocs": "blocks",
    "axe": "axis",
    "garder_dims": "keepdims",
    "entrees": "inputs",
    "reponses": "answers",
    "reponse": "answer",
    "ignorer": "ignore",
    "chemin": "path",
    "couleurs": "colors",
    "hauteur": "height",
    "largeur": "width",
    "longueur": "length",
    "vocabulaire": "vocabulary",
    "phrases": "sentences",
    "puis": "then",
    "nombre": "count",
    "taille": "size",
    "pas": "step",
    "garder_la_taille": "keep_size",
    "part": "share",
    "remplir_les_trous": "fill_missing",
    "retourner": "flip",
    "tourner": "rotate",
    "decaler": "shift",
    "mots": "words",
    "sorte": "kind",
    "a_chaque_pas": "every_step",
    "tetes": "heads",
    "regarde_seulement_avant": "only_looks_back",
    "partager_etiquettes": "share_labels",
    "tourne": "spins",
    "vitesse_de_rotation": "spin_speed",
    "biais": "biases",
    "plus_large": "wider",
    "milieu": "middle",
    "avec_porte": "gated",
    "centrer": "center",
    "garder_pour_plus_tard": "keep_for_later",
    "valeur": "value",
    "fichier": "file",
    "couche": "layer",
    "tete": "head",
    "phrase": "sentence",
    "exemple": "example",
    "donnees": "data",
    "texte": "text",
    "fois": "times",
    "prudemment": "carefully",
    "taille_des_bouchees": "bite_size",
    "verifier_avec": "check_with",
    "silencieux": "quiet",
    "moteur": "engine",
    "juge_par": "judged_by",
    "apprend_comme": "learns_like",
    "faire_semblant_de_grosses_bouchees": "pretend_bigger_bites",
    "se_calmer": "calm_down",
    "ralentir_avec_le_temps": "slow_down_over_time",
    "arreter_quand_ca_saoule": "stop_when_bored",
    "cerveau": "brain",
    "comment": "how",
    "juge": "judge",
    "limite": "limit",
    "actif": "on",
    "dessin": "picture",
    "quoi": "what",
    "lignes": "rows",
    "place": "position",
    "bits": "bits",
    "connu": "known",
    "apprend": "learns",
    "decoupeur": "chopper",
    "contexte": "context",
    "max_morceaux": "max_pieces",
    "bizarrerie": "weirdness",
    "arreter_a": "stop_at",
    "en_direct": "live",
    "morceaux": "pieces",
    "role": "role",
    "historique": "history",
    "rang": "rank",
    "ou": "where",
    "fenetre": "window",
    "tenir_dans": "fit_in",
    "jeu_de_test": "test_set",
    "bavardage": "chatter",
}

#: Functions given as they are, not wrapped: they are passed around as values
#: (``puis=sb.ecraser01``, ``juge_par(sb.surprise)``), and kept in files by name.
DIRECT: frozenset[str] = frozenset(
    {
        "ignorer_negatifs",
        "ignorer_negatifs_en_douceur",
        "ecraser01",
        "ecraser_des_deux_cotes",
        "en_pourcentages",
        "swish",
        "erreur_au_carre",
        "surprise",
        "surprise_oui_non",
    }
)

#: Settings whose name is the same in French: nothing to translate.
MEMES_MOTS_CLES: frozenset[str] = frozenset(
    {"x", "dtype", "patience", "zoom", "prompt", "pad", "design", "places"}
)

#: ``taille="minuscule"`` -> ``size="tiny"``: values that are words.
VALEURS: dict[str, dict[str, str]] = {
    "engine": {"natif": "native", "processeur": "cpu", "carte_graphique": "gpu"},
    "size": {"minuscule": "tiny", "petit": "small", "moyen": "medium"},
    "where": {
        "questions": "questions",
        "etiquettes": "labels",
        "contenus": "contents",
        "melange": "mix",
    },
}
