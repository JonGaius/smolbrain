# smolbrain — Dictionnaire (version française)

> Ton : honnête et pince-sans-rire. Chaque fonction dit **littéralement** ce qui se passe.
> La colonne "Anglais" donne le nom équivalent dans l'API anglaise (voir le [dictionnaire anglais](/reference/dictionary)).
> ✅ **La couche française est là depuis le chapitre 13.** Chaque nom de ce dictionnaire dont la version anglaise existe marche avec `import smolbrain.fr as sb` ; les autres sont le plan, comme en anglais. La liste exacte des noms est [`smolbrain/fr/names.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/names.py), le dictionnaire en code. Voir le [chapitre 13](/fr/livre/13-en-francais).
>
> Les réglages aussi : `fois=3` est `times=3`, `taille="minuscule"` est `size="tiny"`. Les noms anglais marchent toujours, mélangés ou non.

```python
import smolbrain.fr as sb
```

**Comment ça marche :** `smolbrain.fr` est une couche de traduction par-dessus l'API anglaise. Les deux appellent exactement le même code, et on peut les mélanger.

**Pas d'accents dans les noms.** Python les accepte (`réfléchit_avec`), mais c'est pénible à taper sur la plupart des claviers. On écrit donc `reflechit_avec`.

---

## 0. Les règles de la lib

1. **Deux étages.**
   - En haut, `sb.Cerveau` : l'API qui se lit comme un livre.
   - En bas, `sb.nombres` + l'autograd : l'API bas niveau, quand l'étage du haut ne suffit plus.
2. **Des défauts intelligents.** Tout a une valeur par défaut raisonnable (optimiseur, loss, matériel, taille de batch). On ne règle que ce qu'on veut.
3. **Aucune magie cachée.** Tout ce que la lib décide seule peut être expliqué avec `.pourquoi()`.
4. **Des erreurs qui enseignent.** Chaque message explique le problème et dit quoi faire.
5. **Français et anglais interchangeables.** `se_tromper_moins()`, `be_wrong_less()` et `train()` font exactement la même chose.

---

## 1. Les bases : nombres et autograd (étage du bas)

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.nombres([[1, 2], [3, 4]])` | `numbers()` | Crée un tenseur |
| `sb.zeros(3, 4)` / `sb.uns(3, 4)` | `zeros()` / `ones()` | Tenseur rempli de 0 ou de 1 |
| `sb.hasard(3, 4)` | `random()` | Tenseur de nombres aléatoires |
| `x.forme` | `shape` | La forme du tenseur |
| `x.reformer(4, 3)` | `reshape()` | Change la forme sans changer les nombres |
| `x.aplatir()` | `flatten()` | Met tout sur une seule ligne |
| `x.T` / `x.transposer()` | `T` / `transpose()` | Les lignes deviennent des colonnes |
| `x.taille` / `x.type` | `size` / `dtype` | Nombre total de valeurs / type des nombres (`float32` par défaut) |
| `x.somme(axe=0)` / `x.moyenne()` | `sum()` / `mean()` | Additionne / fait la moyenne, sur tout ou sur certaines dimensions |
| `x.exp()` / `x.log()` | `exp()` / `log()` | Exponentielle / logarithme de chaque nombre |
| `x.tanh()` | `tanh()` | Écrase chaque nombre entre -1 et 1 |
| `x.max(axe=0)` | `max()` | Le plus grand nombre. Seul le gagnant reçoit le blâme |
| `x.fenetres(3)` | `windows()` | Tous les carrés de 3 x 3 d'un lot d'images, côte à côte |
| `x > 0`, `x <= y`... | comparaisons | Des 1 (vrai) et des 0 (faux). Ne renvoient jamais de blâme |
| `x.valeur()` / `x.en_listes()` | `item()` / `tolist()` | Un seul nombre Python / des listes Python |
| `a @ b` | `a @ b` | Multiplication de matrices |
| `sb.nombres(..., a_blamer=True)` | `blame_me=True` | Ce tenseur pourra recevoir sa part du blâme (gradient) |
| `perte.trouver_les_coupables()` | `find_who_to_blame()` | Calcule les gradients : quelle part de l'erreur revient à chaque nombre |
| `x.blame` | `blame` | Le gradient de `x` |
| `x.oublier_blame()` | `forget_blame()` | Remet le gradient à zéro |
| `with sb.sans_blame():` | `no_blame()` | Calcule sans suivre les gradients (plus rapide, moins de mémoire) |
| `sb.dessiner_le_blame(perte)` | `draw_blame_graph()` | Dessine le graphe de calcul, pour voir d'où vient le blâme *(chapitre 6)* |

---

## 2. Construire un cerveau

> ✅ **Disponible depuis le chapitre 4**, avec les noms anglais : `sb.Brain`, `looks_at` (`sb.columns`, `sb.image`), `thinks_with`, `answers` (`sb.one_of`, `sb.yes_or_no`, `sb.some_of`, `sb.a_number`), `forget_on_purpose`, `show_me_inside` et `guess`. Voir le [chapitre 4](/fr/livre/04-construire-un-cerveau).
> Raccourcis : `looks_at(8)`, `thinks_with(16, 16)`, `answers("chat", "chien")`. Sans `looks_at` ni `answers`, le cerveau les devine à partir des données, et le dit.

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.Cerveau("nom")` | `Brain` | Crée un modèle vide |
| `cerveau.regarde(sb.image(28, 28))` | `looks_at()` | Définit la forme des entrées |
| `cerveau.regarde(sb.colonnes(8))` | `looks_at(sb.columns())` | Entrée = 8 colonnes de chiffres (tableau, CSV) |
| `cerveau.reflechit_avec(couche1, couche2, ...)` | `thinks_with()` | Ajoute des couches (voir section 3) |
| `cerveau.repond(sb.un_parmi(10))` | `answers(sb.one_of())` | Sortie = un choix parmi 10 (classification) |
| `cerveau.repond(sb.oui_ou_non())` | `answers(sb.yes_or_no())` | Sortie = oui/non (classification binaire) |
| `cerveau.repond(sb.un_nombre())` | `answers(sb.a_number())` | Sortie = un nombre (régression) |
| `cerveau.repond(sb.plusieurs_parmi(5))` | `answers(sb.some_of())` | Sortie = plusieurs choix en même temps (multi-label) |
| `cerveau.repond(sb.mot_suivant(morceaux))` | `answers(sb.next_word())` | Sortie = le morceau de texte suivant, après chaque morceau (modèle de langage) *(chapitre 11)* |
| `cerveau.oublier_expres(0.2)` | `forget_on_purpose()` | Oublie 20 % des neurones au hasard pour ne pas apprendre par cœur |
| `cerveau.montre_l_interieur()` | `show_me_inside()` | Affiche les couches, le nombre de poids et la taille du modèle |

**Faire sa propre couche :**

```python
class Doubleur(sb.Couche):
    def reflechir(self, x):        # anglais : think()
        return x * 2
```

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `couche(x)` | `layer(x)` | Fait réfléchir la couche (appelle `reflechir`) |
| `couche.ce_qui_apprend()` | `learnable()` | Tous les nombres que la couche peut apprendre, y compris ceux des couches qu'elle contient |
| `couche.oublier_blame()` | `forget_blame()` | Efface le blâme de tous ces nombres |

---

## 3. Les types de couches

> ✅ **Disponible depuis le chapitre 8**, avec les noms anglais : `sb.pattern_finder`, `sb.shrink` et `sb.mess_with_it` (une couche, active seulement pendant l'apprentissage). Voir le [chapitre 8](/fr/livre/08-voir-des-choses).
> ✅ **Depuis le chapitre 10**, avec les noms anglais : `sb.word_to_numbers`, `sb.mash`, `sb.remembers_order` (GRU, ou `kind="simple"`), `sb.pay_attention`, `sb.position_tag`, `sb.keep_it_steady`, `sb.shortcut` et `sb.thinking_block`. Voir le [chapitre 10](/fr/livre/10-faire-attention).
> ✅ **Depuis le chapitre 11** : `only_looks_back=True` sur `pay_attention` et `thinking_block` (chaque mot ne regarde jamais les mots d'après). Voir le [chapitre 11](/fr/livre/11-des-cerveaux-qui-ecrivent).
> ✅ **En anglais depuis le chapitre 12** : `keep_it_steady(center=False)`, `pay_attention(share_labels=, spins=, biases=)`, `thinking_block(middle=, gated=)` et `sb.swish`. Voir le [chapitre 12](/fr/livre/12-apprendre-encore-un-peu).
> ✅ **Depuis les chapitres 15 à 17** (des chapitres bonus) : `sb.agrandir`, `sb.milieu_flou`, `sb.demander_aux_voisins`, et les cerveaux qui se recopient, qui apprennent d'un graphe et qui inventent (ci-dessous). Voir les chapitres [15](/fr/livre/15-se-recopier), [16](/fr/livre/16-qui-connait-qui) et [17](/fr/livre/17-inventer).

### Les types de réseaux

Où trouver chaque architecture connue, et ce qui la construit dans smolbrain.

| Architecture | Dans smolbrain | Chapitre |
|---|---|---|
| Réseau de neurones simple, **perceptron multicouche (MLP)** | `sb.neurones`, `cerveau.reflechit_avec(64, 64)` | [2](/fr/livre/02-neurones), [4](/fr/livre/04-construire-un-cerveau) |
| **Réseau convolutif (CNN)** | `sb.chercheur_de_motifs`, `sb.retrecir` | [8](/fr/livre/08-voir-des-choses) |
| **Réseau récurrent (RNN)**, **GRU** | `sb.retient_l_ordre` | [10](/fr/livre/10-faire-attention) |
| **Attention**, **transformer** | `sb.faire_attention`, `sb.bloc_de_reflexion` | [10](/fr/livre/10-faire-attention) |
| **Grand modèle de langage (LLM)**, type GPT, tokenizer BPE | `sb.Bavard`, `sb.Decoupeur` | [11](/fr/livre/11-des-cerveaux-qui-ecrivent) |
| LLM pré-entraîné, fine-tuning, **LoRA**, **QLoRA** | `sb.invoquer`, `cerveau.apprendre_encore_un_peu` | [12](/fr/livre/12-apprendre-encore-un-peu) |
| **Autoencodeur**, **autoencodeur variationnel (VAE)** | `sb.lui_meme`, `sb.milieu_flou` | [15](/fr/livre/15-se-recopier) |
| **Réseau sur graphe (GNN)**, **GCN** | `sb.depuis_un_graphe`, `sb.demander_aux_voisins` | [16](/fr/livre/16-qui-connait-qui) |
| **Réseau antagoniste génératif (GAN)** | `sb.faussaire_et_detective` | [17](/fr/livre/17-inventer) |
| **Modèle de diffusion** (DDPM) | `sb.moins_de_bruit`, `cerveau.rever` | [17](/fr/livre/17-inventer) |

### Couches

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.neurones(128)` | `neurons()` | Couche classique : 128 neurones connectés à tout |
| `sb.chercheur_de_motifs(32, taille=3)` | `pattern_finder()` | Cherche 32 motifs de 3 x 3 pixels partout dans une image. Donne une carte par motif |
| `sb.retrecir(2)` | `shrink()` | Garde le plus grand nombre de chaque carré de 2 x 2 : l'image devient 2 fois plus petite |
| `sb.aplatir()` | `flatten()` | Transforme une image en une ligne de nombres |
| `sb.mots_en_nombres(64)` | `word_to_numbers()` | Donne à chaque mot une liste de 64 nombres, apprise |
| `sb.ecraser()` | `mash()` | La moyenne des mots d'une phrase. L'ordre est perdu |
| `sb.retient_l_ordre(64)` | `remembers_order()` | Lit une phrase dans l'ordre, un mot à la fois, et garde un résumé (GRU ; `kind="simple"` pour un RNN) |
| `sb.faire_attention(tetes=4)` | `pay_attention()` | Chaque mot pose une question, la compare avec l'étiquette de chaque mot, et prend leurs contenus |
| `sb.numero_de_place()` | `position_tag()` | Ajoute à chaque mot une liste de nombres pour sa place. Sans elle, l'attention ne voit pas l'ordre |
| `sb.garder_stable()` | `keep_it_steady()` | Donne aux nombres de chaque mot une moyenne de 0 et un écart de 1 |
| `sb.garder_stable(centrer=False)` | `keep_it_steady(center=False)` | Divise seulement par la taille des nombres (RMSNorm) *(chapitre 12)* |
| `sb.faire_attention(9, partager_etiquettes=3)` | `share_labels=3` | Les têtes se partagent leurs étiquettes (GQA) *(chapitre 12)* |
| `sb.faire_attention(4, tourne=True)` | `spins=True` | La place de chaque mot fait tourner ses questions et étiquettes (RoPE) *(chapitre 12)* |
| `sb.bloc_de_reflexion(9, milieu=1536, avec_porte=True)` | `middle=, gated=True` | Des neurones à porte (SwiGLU) *(chapitre 12)* |
| `sb.raccourci(couches)` | `shortcut()` | Ajoute ce qui entre à ce que donnent ses couches. Aide les réseaux profonds |
| `sb.bloc_de_reflexion(tetes=4)` | `thinking_block()` | Un bloc de transformer : attention puis neurones sur chaque mot, avec des raccourcis |
| `sb.bloc_de_reflexion(4, regarde_seulement_avant=True)` | `only_looks_back=True` | Pareil, sans jamais regarder les mots d'après : pour un cerveau qui écrit *(chapitre 11)* |
| `sb.agrandir(2)` | `unshrink()` | Le contraire de `retrecir` : chaque pixel devient un carré de 2 x 2 *(chapitre 15)* |
| `sb.milieu_flou(8)` | `fuzzy_middle()` | Au milieu d'un autoencodeur : 8 nombres un peu flous, pour en inventer de nouveaux *(chapitre 15)* |
| `sb.demander_aux_voisins(64)` | `ask_the_neighbors()` | Chaque point d'un graphe mélange ce qu'il sait avec ce que savent ses voisins *(chapitre 16)* |

### D'autres sortes de cerveaux (chapitres bonus)

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.repond(sb.lui_meme())` | `itself()` | La réponse est l'exemple lui-même : le cerveau apprend à se recopier à travers un passage étroit *(chapitre 15)* |
| `cerveau.copies_de(donnees)` | `copies_of()` | Les copies du cerveau, comme des données, avec les réponses des originaux *(chapitre 15)* |
| `sb.depuis_un_graphe(points, liens, reponses)` | `from_graph()` | Des données en graphe : des points, et qui est relié à qui. `None` pour les réponses inconnues *(chapitre 16)* |
| `sb.faussaire_et_detective(faussaire, detective, idees=16)` | `forger_and_detective()` | Un faussaire transforme 16 nombres au hasard en image, un détective dit « vraie ou fausse ? ». Ils apprennent l'un contre l'autre *(chapitre 17)* |
| `cerveau.repond(sb.moins_de_bruit(etapes=100))` | `less_noise()` | Le cerveau apprend à retrouver l'image propre sous du bruit, en 100 niveaux *(chapitre 17)* |
| `cerveau.rever(10)` | `dream()` | Invente 10 nouveaux exemples *(chapitres 15 et 17)* |
| `cerveau.rever(4, tous_les=25)` | `dream(every=25)` | Pareil pour un cerveau `moins_de_bruit`, avec les images tous les 25 pas *(chapitre 17)* |

### Activations

Par défaut, `sb.neurones()` utilise `ignorer_negatifs`. Pour changer : `sb.neurones(128, puis=sb.ecraser01)`. Sans activation : `puis=None`. Pour créer les poids tout de suite : `sb.neurones(128, entrees=784)`.

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.ignorer_negatifs` | `ignore_negatives` | Remplace les nombres négatifs par 0. C'est tout. |
| `sb.ignorer_negatifs_en_douceur` | `smooth_ignore_negatives` | Pareil, mais en douceur (utilisé dans les LLM) |
| `sb.swish` | `swish` | Chaque nombre fois `ecraser01` de lui-même (Llama, SmolLM) *(chapitre 12)* |
| `sb.ecraser01` | `squash01` | Écrase tout entre 0 et 1 |
| `sb.ecraser_des_deux_cotes` | `squash_both_ways` | Écrase tout entre -1 et 1 |
| `sb.en_pourcentages` | `into_percentages` | Transforme des scores en pourcentages qui font 100 % |

---

## 4. Les données

> ✅ **Disponible depuis le chapitre 5**, avec les noms anglais : `sb.from_lists`, `sb.from_csv`, `sb.split`, `sb.shuffle`, `sb.peek`, `bro.here_is_stuff`, `data.right_answers()`, et `sb.datasets.flowers()`, `houses()`, `digits()`, `clothes()`. `make_it_fair` est devenu une **couche**. Voir le [chapitre 5](/fr/livre/05-donnees).
> ✅ **Depuis le chapitre 8** : `sb.from_folder` et `sb.to_folder` (les dossiers d'images), et `sb.mess_with_it`, devenu une couche.
> ✅ **Depuis le chapitre 10** : `sb.from_sentences(phrases, reponses)` (le vocabulaire, un numéro par mot) et `sb.datasets.who_did_it()`. 
> ✅ **Depuis le chapitre 11** : `sb.from_text(fichier)` (un `sb.Text`, le texte entier), `sb.split` qui garde la fin du texte sans mélanger, `sb.peek` qui montre les premières lignes, et `sb.datasets.shakespeare()`.

### Charger

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.depuis_dossier("chats_et_chiens/")` | `from_folder()` | Charge des images. Le nom de chaque sous-dossier = la réponse |
| `sb.vers_dossier(donnees, "quelques_chiffres/")` | `to_folder()` | Écrit les images d'un dataset en fichiers PNG, un dossier par réponse |
| `sb.depuis_csv("maisons.csv", reponse="prix")` | `from_csv()` | Charge un tableau, avec la colonne à prédire |
| `sb.depuis_texte("livre.txt")` | `from_text()` | Charge du texte brut |
| `sb.depuis_listes(entrees, reponses)` | `from_lists()` | Charge des données déjà en mémoire |
| `sb.depuis_phrases(phrases, reponses)` | `from_sentences()` | Des phrases : chaque mot devient son numéro dans le vocabulaire *(chapitre 10)* |

### Datasets intégrés

| Fonction | Anglais | Ce que c'est |
|---|---|---|
| `sb.datasets.chiffres()` | `digits()` | Chiffres écrits à la main (MNIST) |
| `sb.datasets.vetements()` | `clothes()` | Petites images de vêtements (FashionMNIST) |
| `sb.datasets.fleurs()` | `flowers()` | 150 fleurs mesurées (Iris), le classique |
| `sb.datasets.maisons()` | `houses()` | Prix de maisons, pour la régression |
| `sb.datasets.qui_l_a_fait()` | `who_did_it()` | 10 000 petites phrases sur deux animaux : lequel l'a fait ? *(chapitre 10)* |
| `sb.datasets.shakespeare()` | `shakespeare()` | Les pièces de Shakespeare, en anglais : de quoi entraîner un mini LLM *(chapitre 11)* |
| `sb.datasets.moliere()` | `moliere()` | 23 pièces de Molière, 1,4 million de caractères, sans les notes de l'éditeur. Bonus de la version FR, aussi en anglais *(chapitre 13)* |
| `sb.datasets.ecole()` | `school()` | Un graphe : 400 élèves, leurs goûts, leurs amitiés, et leur club parmi 4 *(chapitre 16)* |

### Préparer

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.voila_des_trucs(donnees)` | `here_is_stuff()` | Donne les données d'entraînement |
| `sb.diviser(donnees, garder_pour_plus_tard=0.2)` | `split()` | Met 20 % des données de côté pour tester plus tard |
| `sb.melanger(donnees)` | `shuffle()` | Mélange, pour que le cerveau ne retienne pas l'ordre |
| `cerveau.reflechit_avec(sb.rendre_equitable(), ...)` | `make_it_fair()` | Couche, en premier : met toutes les colonnes à la même échelle, et s'en souvient |
| `cerveau.reflechit_avec(sb.chambouler(), ...)` | `mess_with_it()` | Couche, en premier : pendant l'apprentissage, déplace, tourne et zoome chaque image un peu, au hasard |
| `sb.chambouler(retourner=True, tourner=15, zoom=0.1)` | `mess_with_it(flip=, rotate=, zoom=)` | Pareil, en retournant aussi la moitié des images |
| `sb.jeter_un_oeil(donnees, 5)` | `peek()` | Montre 5 exemples, pour vérifier ce qu'on donne au cerveau |

---

## 5. Apprendre

> ✅ **Disponible depuis le chapitre 3**, avec les noms anglais : `sb.be_wrong_less(cerveau, entrees, reponses, times=, judged_by=, learns_like=, step=, carefully=, bite_size=, calm_down=, slow_down_over_time=, stop_when_bored=, quiet=)`, qui renvoie un `History`, et `sb.how_wrong(...)`. Juges : `squared_error`, `surprise`, `yes_no_surprise`. Pas : `SmartSteps` (Adam), `PlainSteps` (SGD). Voir le [chapitre 3](/fr/livre/03-se-tromper-moins).
> Depuis le chapitre 4, ce sont aussi des méthodes du cerveau : `bro.be_wrong_less(entrees, reponses, ...)`, `bro.learns_like(...)`, `bro.calm_down()`... Les sauvegardes arrivent au chapitre 7.

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.se_tromper_moins(fois=5)` | `be_wrong_less()` | Entraîne pendant 5 epochs. Parce que c'est exactement ce qu'est l'entraînement |
| `cerveau.se_tromper_moins(fois=5, prudemment=True)` | `carefully=True` | Learning rate plus petit : plus lent mais plus sûr |
| `cerveau.se_tromper_moins(fois=5, pas=0.001)` | `step=0.001` | Learning rate exact, pour ceux qui savent |
| `cerveau.a_quel_point_faux()` | `how_wrong()` | Mesure à quel point le cerveau se trompe (la loss) |
| `cerveau.apprend_comme("adam")` | `learns_like()` | Choisit la méthode d'apprentissage (`"adam"` par défaut, `"sgd"`, `"adamw"`…) |
| `cerveau.juge_par("cross_entropy")` | `judged_by()` | Choisit comment on mesure l'erreur (choisie automatiquement selon `repond()`) |
| `cerveau.ralentir_avec_le_temps()` | `slow_down_over_time()` | Réduit le learning rate au fil de l'entraînement |
| `cerveau.se_calmer()` | `calm_down()` | Empêche le cerveau de sur-réagir à une erreur |
| `cerveau.arreter_quand_ca_saoule(patience=3)` | `stop_when_bored()` | Arrête si ça ne progresse plus pendant 3 rounds |
| `cerveau.sauver_tous_les(1)` | `save_progress_every()` | Sauvegarde après chaque round, au cas où |
| `cerveau.reprendre_depuis("sauvegarde.smol")` | `continue_from()` | Reprend un entraînement interrompu |
| `sb.meme_chance(42)` | `same_luck()` | Même hasard à chaque fois : des résultats reproductibles |

---

## 6. Économiser les ressources

Le cœur de smolbrain.

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.budget()` | `budget()` | Estime la mémoire nécessaire **avant** de lancer quoi que ce soit, ligne par ligne, et dit si ça rentre |
| `taille_des_bouchees=32` | `bite_size=` | Nombre d'exemples traités en même temps (moins = moins de mémoire) |
| `cerveau.faire_semblant_de_grosses_bouchees(4)` | `pretend_bigger_bites()` | Un pas toutes les 4 bouchées : les pas d'une bouchée 4× plus grosse, la mémoire d'une petite |
| `cerveau.serrer(8)` | `squeeze()` | Range chaque poids en 8 bits (ou 16) : 4 fois (ou 2 fois) plus petit. Le cerveau répond, mais n'apprend plus |
| `cerveau.utiliser_des_petits_nombres()` | `use_smaller_numbers()` | Calcule en 16 bits au lieu de 32 : deux fois moins de mémoire *(chapitre 14 : sur processeur, les `float16` sont des centaines de fois plus lents)* |
| `cerveau.echanger_vitesse_contre_memoire()` | `trade_speed_for_memory()` | Recalcule au lieu de stocker : plus lent, mais beaucoup moins de mémoire |
| `cerveau.tenir_dans("4Go")` | `fit_in()` | Compresse le modèle pour qu'il tienne dans cette mémoire (choisit 16, 8 ou 4 bits tout seul). Accepte `"4Go"` et `"4GB"` |
| `cerveau.charger_seulement_si_besoin()` | `load_only_when_needed()` | Lit les poids sur le disque au lieu de tout mettre en RAM |
| `cerveau.virer_l_inutile(0.3)` | `trim_useless()` | Supprime les 30 % de connexions les moins utiles |
| `gros.enseigner_a(petit)` | `teach()` | Un gros cerveau entraîne un petit à l'imiter |

> ✅ **En anglais depuis le chapitre 9** : `budget`, `pretend_bigger_bites`, `squeeze` et `fit_in`. Voir le [chapitre 9](/fr/livre/09-faire-plus-avec-moins).

---

## 7. Le matériel

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.ce_que_je_peux_me_payer()` | `what_can_i_afford()` | Montre la mémoire (totale et libre) et les cœurs. La carte graphique n'est pas utilisée : smolbrain calcule avec le processeur |
| `sb.tourner_sur("auto")` | `run_on()` | Choisit le moteur de calcul : `"natif"` (NumPy + boucles en C pour les tables serrées, compilées au premier usage) si l'ordinateur a un compilateur C, sinon `"numpy"`. Dit lequel tourne *(chapitre 14)* |
| `sb.tourner_sur("natif" / "numpy")` | `run_on()` | Force un moteur. `"natif"` sans compilateur → `ErreurIntrouvable` *(chapitre 14)* |
| `sb.tourner_sur("carte_graphique")` | `run_on("gpu")` | Calcule sur une carte graphique NVIDIA, avec CuPy (`pip install smolbrain[gpu]`). À appeler en premier, avant le cerveau et les données. Pas de carte ou pas de CuPy → `ErreurPasDeGpu` *(chapitre 14)* |
| `sb.moteur()` | `engine()` | Le nom du moteur qui calcule en ce moment *(chapitre 14)* |
| `sb.qu_est_ce_que_j_ai()` | `what_do_i_have()` | Liste le matériel détecté |
| `cerveau.utiliser_coeurs(4)` | `use_cores()` | Nombre de cœurs CPU à utiliser |

---

## 8. Vérifier et observer

> ✅ **Disponible depuis le chapitre 6**, avec les noms anglais : `bro.prove_it`, `bro.how_sure`, `bro.where_it_fails`, `bro.worst_guesses`, `bro.what_it_looks_at`, `bro.show_progress` (`picture=True` avec matplotlib), `bro.why`, et `check_with=` dans `be_wrong_less`. Voir le [chapitre 6](/fr/livre/06-a-t-il-vraiment-appris).

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.prouve_le(donnees_test)` | `prove_it()` | Teste sur des données jamais vues |
| `cerveau.deviner(x)` | `guess()` | Fait une prédiction. Un modèle devine, toujours |
| `cerveau.a_quel_point_sur(x)` | `how_sure()` | Donne le niveau de confiance de la prédiction |
| `cerveau.montrer_les_progres()` | `show_progress()` | Dessine la courbe de l'erreur au fil des rounds |
| `cerveau.historique` | `history` | Les chiffres bruts de chaque round |
| `cerveau.ou_ca_coince(donnees_test)` | `where_it_fails()` | Montre ce qu'il confond (ex : les 4 pris pour des 9) |
| `cerveau.pires_reponses(donnees_test, 10)` | `worst_guesses()` | Les 10 exemples où il s'est le plus trompé |
| `cerveau.ce_qu_il_regarde(image)` | `what_it_looks_at()` | Montre quelles parties de l'image ont compté |
| `cerveau.ce_qu_il_voit(image)` | `what_it_sees()` | Dessine les cartes d'un chercheur de motifs : où il a trouvé chaque motif |
| `cerveau.qui_regarde_qui(phrase)` | `who_looks_at_whom()` | Pour une phrase : combien chaque mot a regardé chaque mot *(chapitre 10)* |
| `cerveau.pourquoi()` | `why()` | Explique ses choix (architecture, réglages auto, quantization, résultats) |

---

## 9. Réutiliser un cerveau existant (transfer learning)

> ✅ **En anglais depuis le chapitre 12** : `dont_touch` et `touch_again`. Voir le [chapitre 12](/fr/livre/12-apprendre-encore-un-peu).

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.invoquer("smollm2-135m")` | `summon()` | Charge un modèle **déjà entraîné** par quelqu'un d'autre (pour l'instant, des LLM) |
| `cerveau.touche_pas(cerveau.couches[:-1])` | `dont_touch()` | Ces couches n'apprennent plus |
| `cerveau.tu_peux_toucher()` | `touch_again()` | Elles réapprennent |
| `cerveau.nouvelles_reponses(sb.un_parmi(3))` | `new_answers()` | Remplace la sortie pour une nouvelle tâche |

---

## 10. Les LLM

> ✅ **Disponible depuis le chapitre 11**, avec les noms anglais : `sb.Blabber`, `here_is_stuff`, `be_wrong_less`, `how_wrong`, `make_stuff_up` (avec `max_pieces`, `weirdness`, `stop_at`, `live`), `guess`, `how_sure`, `chop`, `unchop`, `count_pieces` et `sb.make_chopper(texte, pieces=500)`. `max_mots` devient `max_morceaux` : on compte des morceaux. Voir le [chapitre 11](/fr/livre/11-des-cerveaux-qui-ecrivent).

> ✅ **En anglais depuis le chapitre 12** : `sb.summon("smollm2-135m")`, `talk_with`, `talk`, `act_like`, `remember_up_to`, `learn_a_bit_more` (LoRA, et QLoRA avec `fit_in=`) et `merge_what_it_learned`. Voir le [chapitre 12](/fr/livre/12-apprendre-encore-un-peu).

### Utiliser

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.invoquer("smollm2-135m")` | `summon()` | Charge un LLM existant (SmolLM2-135M-Instruct) |
| `llm.tenir_dans("4Go")` | `fit_in()` | Compresse le modèle pour qu'il tienne en mémoire |
| `llm.inventer_des_trucs("prompt")` | `make_stuff_up()` | Génère du texte. Littéralement ce que fait un LLM |
| `llm.inventer_des_trucs("...", bizarrerie=0.8)` | `weirdness=` | Plus c'est haut, plus c'est créatif (et faux) |
| `llm.inventer_des_trucs("...", max_morceaux=200)` | `max_pieces=` | Limite la longueur de la réponse, en morceaux |
| `llm.deviner("To be, or not to b")` | `guess()` | Le morceau le plus probable juste après |
| `llm.a_quel_point_sur("To be, or not to b")` | `how_sure()` | Les 5 morceaux les plus probables juste après, avec leurs chances |
| `llm.inventer_des_trucs("...", arreter_a="\n\n")` | `stop_at=` | S'arrête quand ce texte apparaît |
| `llm.inventer_des_trucs("...", en_direct=True)` | `live=True` | Affiche les mots au fur et à mesure |
| `llm.joue_le_role("un bibliothécaire grognon")` | `act_like()` | Donne un rôle au modèle |
| `llm.discuter()` | `talk()` | Lance une conversation dans le terminal |
| `llm.discuter_avec(historique)` | `talk_with()` | Continue une conversation existante |
| `llm.se_souvenir_jusqu_a(2048)` | `remember_up_to()` | Taille de la mémoire de conversation (en tokens) |

### Les tokens

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `llm.decouper("bonjour le monde")` | `chop()` | Découpe le texte en morceaux (tokens) |
| `llm.recoller(tokens)` | `unchop()` | Recolle les morceaux en texte |
| `llm.compter_les_morceaux("bonjour")` | `count_pieces()` | Nombre de tokens dans un texte |
| `sb.fabriquer_un_decoupeur(texte)` | `make_chopper()` | Un découpeur : un morceau par lettre du texte |
| `sb.fabriquer_un_decoupeur(texte, morceaux=500)` | `make_chopper(pieces=)` | Les lettres, puis les paires les plus fréquentes collées, jusqu'à 500 morceaux (BPE) |

### Créer et entraîner

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `sb.Bavard("barde", taille="minuscule")` | `Blabber(size="tiny")` | Crée un petit LLM vide (~32 000 poids) |
| `llm.voila_des_trucs(texte)` | `here_is_stuff()` | Le texte à apprendre, coupé en fenêtres de 64 morceaux |
| `llm.a_quel_point_faux(plus_tard)` | `how_wrong()` | La surprise moyenne devant chaque morceau d'un texte |
| `llm.apprendre_encore_un_peu("mes_notes/")` | `learn_a_bit_more()` | Fine-tuning léger (LoRA en coulisses) |
| `llm.apprendre_encore_un_peu("...", tenir_dans="100Mo")` | `fit_in=` | Fine-tuning sur un modèle compressé (QLoRA), pour les petites machines |
| `llm.fusionner_ce_qu_il_a_appris()` | `merge_what_it_learned()` | Fusionne le fine-tuning dans le modèle |

---

## 11. Sauvegarder, charger, exporter

> ✅ **Disponible depuis le chapitre 7**, avec les noms anglais : `bro.keep`, `sb.open`, `bro.weigh`, et pour tes propres couches `sb.keep_numbers` et `sb.open_numbers`. Un `.smol` est un fichier safetensors, qui ne peut jamais lancer de code. Voir le [chapitre 7](/fr/livre/07-garder-un-cerveau).

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.garder("chiffres.smol")` | `keep()` | Sauvegarde **ton** modèle |
| `sb.ouvrir("chiffres.smol")` | `open()` | Recharge **ton** modèle |
| `sb.invoquer("nom")` | `summon()` | Charge un modèle pré-entraîné (voir sections 9 et 10) |
| `cerveau.peser()` | `weigh()` | Taille du modèle en mémoire et sur le disque |
| `cerveau.emballer_pour("onnx")` | `pack_for()` | Exporte pour l'utiliser ailleurs (`"onnx"`, `"gguf"`) |

---

## 12. Erreurs et alertes

Règle : chaque message **explique le problème** et **dit quoi faire**.
Avec `smolbrain.fr`, les erreurs et les alertes sortent sous leur nom français, et les noms dans leurs conseils sont traduits (`try: bro.se_calmer()`). Les phrases elles-mêmes restent en anglais pour l'instant. Les erreurs françaises héritent des anglaises : `except WrongShapeError` attrape aussi `ErreurMauvaiseForme`.

### Erreurs

| Nom | Anglais | Quand | Exemple de message |
|---|---|---|---|
| `ErreurMauvaiseForme` | `WrongShapeError` | Entrée de mauvaise forme | `j'attendais (784,), tu m'as donné (28, 28). essaie sb.aplatir().` |
| `ErreurTropGros` | `TooBigError` | Pas assez de mémoire | `il faut 12 Go, tu en as 4. essaie cerveau.tenir_dans("4Go") ou cerveau.taille_des_bouchees(8).` |
| `ErreurAbandon` | `GaveUpError` | La loss devient NaN | `les nombres ont explosé. essaie cerveau.se_calmer() ou prudemment=True.` |
| `ErreurPasDeDonnees` | `NoDataError` | Entraînement sans données | `me tromper moins… sur quoi ? utilise voila_des_trucs() d'abord.` |
| `ErreurDonneesPourries` | `BadDataError` | Données vides, NaN ou corrompues | `la ligne 1337 n'a pas de valeur dans "prix". commence par sb.rendre_equitable(remplir_les_trous=True).` |
| `ErreurPasDeReponse` | `NoAnswerError` | `repond()` jamais défini | `je sais regarder et réfléchir, mais pas quoi répondre. utilise cerveau.repond().` |
| `ErreurMauvaisJuge` | `WrongJudgeError` | La loss ne colle pas avec la sortie | `tu veux un_parmi(10) mais juge_par("mse"). utilise "cross_entropy" ou laisse-moi choisir.` |
| `ErreurPasDeGpu` | `NoGpuError` | `tourner_sur("carte_graphique")` sans carte NVIDIA ou sans CuPy | `smolbrain can't use a graphics card here: CuPy is not installed` |
| `ErreurIntrouvable` | `NotFoundError` | Fichier ou modèle introuvable | `pas de fichier "chifres.smol". tu voulais dire "chiffres.smol" ?` |
| `ErreurRienABlamer` | `NothingToBlameError` | `trouver_les_coupables()` sans aucun `a_blamer=True` | `rien à blâmer ici : aucun des nombres de départ n'a été créé avec a_blamer=True.` |
| `ErreurMauvaisFichier` | `BadFileError` | Un fichier qui n'est pas un `.smol`, abîmé, ou trop récent | `"casse.smol" est abîmé : ses nombres ne correspondent pas à l'empreinte écrite quand il a été gardé.` |
| `ErreurMauvaiseChose` | `WrongThingError` | La mauvaise sorte de chose (une fonction au lieu d'une couche…) | `reflechit_avec() veut des couches, pas une fonction. essaie : les activations vont dans les neurones.` |

### Alertes

| Nom | Anglais | Quand | Exemple de message |
|---|---|---|---|
| `AlertePasGarde` | `NotKeptWarning` | Quelque chose ne peut pas aller dans un `.smol` (ton propre juge…) | `son juge, mon_juge, est ta propre fonction : un fichier ne peut pas contenir de fonction, donc il n'est pas gardé.` |
| `AlerteParCoeur` | `MemorizedItWarning` | Overfitting | `100 % à l'entraînement, 54 % au test. il a appris par cœur au lieu de comprendre. essaie oublier_expres(0.3) ou plus de données.` |
| `AlertePasDeProgres` | `NotLearningWarning` | La loss ne bouge pas | `même nombre d'erreurs depuis 10 rounds. essaie un plus gros cerveau ou un plus grand pas.` |
| `AlerteTropLent` | `TooSlowWarning` | Tourne sur CPU alors qu'un GPU est dispo | `t'as un GPU et je tourne sur le CPU. essaie tourner_sur("auto").` |
| `AlerteDonneesInjustes` | `UnfairDataWarning` | Classes déséquilibrées | `95 % de tes exemples sont des "chat". je pourrais dire "chat" à chaque fois et avoir 95 % de bonnes réponses.` |
| `AlerteTropLong` | `TooMuchChoppingWarning` | Une phrase plus longue que ce que le cerveau lit : la fin est coupée (chapitre 10). Plus tard : le prompt dépasse la mémoire du LLM | `ton prompt fait 3000 tokens, je me souviens de 2048. le début sera oublié.` |

---

## 12 bis. Les autres noms *(chapitre 13)*

Des noms que les sections d'avant ne donnaient pas, venus avec la couche française.

| Fonction | Anglais | Ce que ça fait vraiment |
|---|---|---|
| `cerveau.couches` / `cerveau.nom` | `layers` / `name` | Ses couches, son nom |
| `cerveau.historique.tours` | `history.rounds` | Combien de tours il a faits ; aussi `.premier`, `.dernier`, `.meilleur` |
| `couche.faire_connaissance(entrees)` | `get_to_know()` | Dans ta propre `sb.Couche` : appelée une fois, avec les premières entrées, pour créer ses poids |
| `couche.ce_qu_il_sait()` / `couche.se_souvenir(connu)` | `what_it_knows()` / `remember()` | Tous ses nombres, avec leur nom / les remettre |
| `donnees.prendre([0, 5])` / `donnees.exemple(0)` | `pick()` / `example()` | Quelques exemples / un seul |
| `donnees.bonnes_reponses()` | `right_answers()` | Les réponses, en mots |
| `llm.utilise_le_decoupeur(d)` / `llm.decoupeur` | `uses_chopper()` / `chopper` | Son découpeur |
| `decoupeur.nombres("bonjour")` / `decoupeur.morceaux` | `numbers()` / `pieces` | Les numéros des morceaux / tous ses morceaux |
| `sb.empiler([a, b])` | `stack()` | Met des nombres les uns sur les autres |
| `sb.garder_nombres(couche, f)` / `sb.ouvrir_nombres(couche, f)` | `keep_numbers()` / `open_numbers()` | Garde / rouvre les nombres d'une seule couche |
| `sb.erreur_au_carre` / `sb.surprise_oui_non` | `squared_error` / `yes_no_surprise` | Les juges |
| `sb.PasMalins` / `sb.PasSimples` | `SmartSteps` / `PlainSteps` | Les façons d'apprendre (Adam, SGD) |
| `sb.Nombres`, `sb.Donnees`, `sb.Texte`, `sb.Decoupeur` | `Numbers`, `Dataset`, `Text`, `Chopper` | Les classes |
| `class Doubleur(sb.Couche)` | `Layer` | Ta propre couche : écris `reflechir(self, x)` |

---

## 13. Exemples complets

### Reconnaître des chiffres

```python
import smolbrain.fr as sb

sb.meme_chance(0)
entrainement, plus_tard = sb.diviser(sb.datasets.chiffres(), garder_pour_plus_tard=0.2)

cerveau = sb.Cerveau("chiffres endurcis")
cerveau.reflechit_avec(
    sb.chambouler(),
    sb.chercheur_de_motifs(8),
    sb.retrecir(2),
    sb.chercheur_de_motifs(16),
    sb.retrecir(2),
    sb.aplatir(),
    64,
)
cerveau.voila_des_trucs(entrainement)
cerveau.se_tromper_moins(fois=3)

cerveau.prouve_le(plus_tard)
# juste 11 695 fois sur 12 000 : 97,5 %  (27 562 nombres, chapitre 8)

cerveau.ou_ca_coince(plus_tard)
cerveau.garder("chiffres")
```

### Prédire un prix (tableau CSV)

```python
maisons = sb.depuis_csv("maisons.csv", reponse="prix")

cerveau = sb.Cerveau("estimateur de maisons")
cerveau.regarde(sb.colonnes(8))
cerveau.reflechit_avec(sb.rendre_equitable(remplir_les_trous=True), sb.neurones(64), sb.neurones(32))
cerveau.repond(sb.un_nombre())

cerveau.voila_des_trucs(maisons)
cerveau.arreter_quand_ca_saoule(patience=5)
cerveau.se_tromper_moins(fois=50, prudemment=True)

cerveau.deviner(ma_maison)
# 312 000 (à 18 000 près)
```

### Réutiliser un cerveau existant

```python
cerveau = sb.invoquer("image-brain-small")  # plus tard : pas encore de cerveau d'images
cerveau.touche_pas(cerveau.couches[:-1])
cerveau.nouvelles_reponses(sb.un_parmi(2))

cerveau.voila_des_trucs(sb.depuis_dossier("chats_et_chiens/"))
cerveau.se_tromper_moins(fois=3)
```

### Un mini LLM de zéro (en français)

```python
texte = sb.datasets.moliere()

llm = sb.Bavard(taille="10M")
llm.budget()
# il faut ~400 Mo pour l'entraîner. tu as 8 Go. vas-y.

llm.voila_des_trucs(texte)
llm.utiliser_des_petits_nombres()
llm.se_tromper_moins(fois=10)

llm.inventer_des_trucs("Le malade imaginaire", en_direct=True)
```

### Fine-tuner un LLM sur une petite machine

```python
llm = sb.invoquer("smollm2-135m")
llm.apprendre_encore_un_peu("mes_notes/", tenir_dans="100Mo")
llm.joue_le_role("un prof patient")
llm.discuter()

llm.pourquoi()
# poids serrés à 4 bits : 621,3 Mo devenus 87,6 Mo, puis LoRA par-dessus.
```

### L'étage du bas : autograd à la main

```python
w = sb.nombres([0.5], a_blamer=True)
x = sb.nombres([2.0])
cible = sb.nombres([3.0])

for _ in range(20):
    devine = w * x
    perte = (devine - cible) ** 2
    perte.trouver_les_coupables()
    w.data -= 0.1 * w.blame
    w.oublier_blame()

print(w)   # ~1.5
```
