---
pageClass: dictionary
outline: [2, 2]
---

# Dictionnaire

Chaque nom de smolbrain en français, de A à Z : ce que c'est, ce que ça fait, comment ça s'appelle ailleurs (PyTorch, Keras), son nom anglais, et le chapitre qui le construit. À la fin, [dans l'autre sens](#de-pytorch-a-smolbrain) : d'un nom connu à celui de smolbrain.

```python
import smolbrain.fr as sb
```

`bro` est un cerveau, `llm` un cerveau qui écrit, `x` des nombres. Les noms n'ont pas d'accents (`reflechit_avec`), et les réglages sont traduits aussi : `fois=3` est `times=3`. Les noms anglais marchent toujours, et certains noms *ailleurs* aussi : `bro.train()` est `bro.se_tromper_moins()`. Les erreurs et les alertes parlent français aussi. En anglais, voir le [dictionary](/reference/dictionary).

**[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [Z](#z)**

## A

<p class="entry" id="a-quel-point-faux-brain-method"><b>a_quel_point_faux</b> <i>méthode d'un cerveau</i></p>

À quel point le cerveau se trompe, en un nombre.

`bro.a_quel_point_faux(entrees, reponses)` · ailleurs : `loss()` · anglais : `how_wrong` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="a-quel-point-sur-brain-method"><b>a_quel_point_sur</b> <i>méthode d'un cerveau</i></p>

À quel point il est sûr de chaque réponse, en %.

`bro.a_quel_point_sur(x)` · ailleurs : `predict_proba()` · anglais : `how_sure` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="agrandir-layer"><b>agrandir</b> <i>couche</i></p>

Le contraire de `retrecir` : chaque pixel devient un carré de 2 x 2.

`sb.agrandir(2)` · ailleurs : `Upsample` · anglais : `unshrink` · [chap. 15](/fr/livre/15-se-recopier)

<p class="entry" id="aplatir-numbers-method"><b>aplatir</b> <i>méthode des nombres</i></p>

Met tous les nombres sur une seule ligne.

`x.aplatir()` · ailleurs : `flatten()` · anglais : `flatten` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="aplatir-layer"><b>aplatir</b> <i>couche</i></p>

Transforme une image en une ligne de nombres.

`sb.aplatir()` · ailleurs : `Flatten` · anglais : `flatten` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="apprend-comme-brain-method"><b>apprend_comme</b> <i>méthode d'un cerveau</i></p>

Comment le cerveau fait ses pas : `"adam"` (par défaut), `"sgd"`, `"adamw"`.

`bro.apprend_comme("sgd")` · ailleurs : `optimizer=` · anglais : `learns_like` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="apprendre-encore-un-peu-language-model-method"><b>apprendre_encore_un_peu</b> <i>méthode d'un modèle de langage</i></p>

Apprend encore un peu d'un texte, d'un dossier, ou de paires (question, réponse), avec de petits changements à côté (LoRA). Avec `tenir_dans=`, sur un modèle serré (QLoRA).

`llm.apprendre_encore_un_peu("my_notes/", tenir_dans="100MB")` · ailleurs : `finetune(), LoRA, QLoRA` · anglais : `learn_a_bit_more` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="arreter-quand-ca-saoule-brain-method"><b>arreter_quand_ca_saoule</b> <i>méthode d'un cerveau</i></p>

Arrête quand il ne s'est pas amélioré depuis 3 tours.

`bro.arreter_quand_ca_saoule(patience=3)` · ailleurs : `early_stopping()` · anglais : `stop_when_bored` · [chap. 4](/fr/livre/04-construire-un-cerveau)

## B

<p class="entry" id="baddataerror-error"><b>BadDataError</b> <i>erreur</i></p>

Des données vides ou abîmées, ou une valeur manquante. `example 5 (counting from 0) has a missing value in "total_bedrooms".`

[chap. 5](/fr/livre/05-donnees)

<p class="entry" id="badfileerror-error"><b>BadFileError</b> <i>erreur</i></p>

Un fichier qui n'est pas un `.smol`, ou abîmé. `"broken.smol" is damaged: its numbers don't match the fingerprint written when it was kept.`

[chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="bavard-class"><b>Bavard</b> <i>classe</i></p>

Un petit modèle de langage vide : `"tiny"`, `"small"` ou `"medium"`.

`sb.Bavard("bard", taille="minuscule")` · ailleurs : `GPT` · anglais : `Blabber` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="blame-property"><b>blame</b> <i>propriété</i></p>

La part de l'erreur qui vient de `x` (son gradient).

`x.blame` · ailleurs : `grad` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="bloc-de-reflexion-layer"><b>bloc_de_reflexion</b> <i>couche</i></p>

Un bloc de transformer : l'attention, puis des neurones sur chaque mot, avec `garder_stable` et des raccourcis. `avec_porte=True` pour SwiGLU.

`sb.bloc_de_reflexion(tetes=4)` · ailleurs : `TransformerBlock` · anglais : `thinking_block` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="bonnes-reponses-data-method"><b>bonnes_reponses</b> <i>méthode des données</i></p>

Les bonnes réponses, avec les mêmes mots que `bro.deviner()`.

`donnees.bonnes_reponses()` · ailleurs : `y` · anglais : `right_answers` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="budget-brain-method"><b>budget</b> <i>méthode d'un cerveau</i></p>

La mémoire nécessaire, ligne par ligne, **avant** de lancer quoi que ce soit, et si elle tient dans la mémoire libre.

`bro.budget(donnees, taille_des_bouchees=32)` · ailleurs : `estimate_memory()` · [chap. 9](/fr/livre/09-faire-plus-avec-moins)

## C

<p class="entry" id="ce-qu-il-regarde-brain-method"><b>ce_qu_il_regarde</b> <i>méthode d'un cerveau</i></p>

Quelles parties d'une image ont compté.

`bro.ce_qu_il_regarde(image)` · ailleurs : `saliency_map()` · anglais : `what_it_looks_at` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="ce-qu-il-sait-layer-method"><b>ce_qu_il_sait</b> <i>méthode d'une couche</i></p>

Tous les nombres que la couche a appris, par nom.

`couche.ce_qu_il_sait()` · ailleurs : `state_dict()` · anglais : `what_it_knows` · [chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="ce-qu-il-voit-brain-method"><b>ce_qu_il_voit</b> <i>méthode d'un cerveau</i></p>

Dessine les cartes d'un `chercheur_de_motifs` : où il a trouvé chaque motif.

`bro.ce_qu_il_voit(image)` · ailleurs : `feature_maps()` · anglais : `what_it_sees` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="ce-que-je-peux-me-payer-function"><b>ce_que_je_peux_me_payer</b> <i>fonction</i></p>

La mémoire (totale et libre), les cœurs et le système.

`sb.ce_que_je_peux_me_payer()` · ailleurs : `system_info()` · anglais : `what_can_i_afford` · [chap. 9](/fr/livre/09-faire-plus-avec-moins)

<p class="entry" id="ce-qui-apprend-layer-method"><b>ce_qui_apprend</b> <i>méthode d'une couche</i></p>

Tous les nombres que la couche peut apprendre, y compris ceux des couches qu'elle contient.

`couche.ce_qui_apprend()` · ailleurs : `parameters()` · anglais : `learnable` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="cerveau-class"><b>Cerveau</b> <i>classe</i></p>

Un cerveau vide, avec un nom.

`sb.Cerveau("digits")` · ailleurs : `Model` · anglais : `Brain` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="chambouler-layer"><b>chambouler</b> <i>couche</i></p>

Première couche : pendant l'apprentissage, déplace, tourne et zoome chaque image un peu, au hasard. `.on(donnees)` fait une fois une copie abîmée de données.

`sb.chambouler(decaler=2, tourner=10, zoom=0.1)` · ailleurs : `RandomAugment` · anglais : `mess_with_it` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="chercheur-de-motifs-layer"><b>chercheur_de_motifs</b> <i>couche</i></p>

Cherche 32 motifs de 3 x 3 pixels partout dans une image, et donne une carte par motif. `garder_la_taille=True` garde la taille de l'image, `pas=2` la divise par 2.

`sb.chercheur_de_motifs(32, taille=3)` · ailleurs : `Conv2d` · anglais : `pattern_finder` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="chiffres-built-in-data"><b>chiffres</b> <i>données fournies</i></p>

70 000 chiffres écrits à la main.

`sb.datasets.chiffres()` · ailleurs : `MNIST` · anglais : `digits` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="colonnes-function"><b>colonnes</b> <i>fonction</i></p>

8 colonnes de nombres (un tableau, un CSV). `bro.regarde(8)` dit la même chose.

`sb.colonnes(8)` · ailleurs : `input()` · anglais : `columns` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="compter-les-morceaux-language-model-method"><b>compter_les_morceaux</b> <i>méthode d'un modèle de langage</i></p>

Combien de morceaux fait un texte.

`llm.compter_les_morceaux("hello world")` · ailleurs : `count_tokens()` · anglais : `count_pieces` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="copies-de-brain-method"><b>copies_de</b> <i>méthode d'un cerveau</i></p>

Ses copies des exemples, en données.

`bro.copies_de(donnees)` · ailleurs : `reconstruct()` · anglais : `copies_of` · [chap. 15](/fr/livre/15-se-recopier)

<p class="entry" id="couche-class"><b>Couche</b> <i>classe</i></p>

Ta propre couche : écris sa méthode `reflechir(self, x)`.

`class Doubler(sb.Couche):` · ailleurs : `nn.Module` · anglais : `Layer` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="couches-property"><b>couches</b> <i>propriété</i></p>

Les couches du cerveau, en liste.

`bro.couches[:-1]` · ailleurs : `layers` · anglais : `layers` · [chap. 4](/fr/livre/04-construire-un-cerveau)

## D

<p class="entry" id="data-property"><b>data</b> <i>propriété</i></p>

Les nombres tout nus, pour les changer à la main sans que ça compte dans le blâme.

`w.data -= 0.1 * w.blame` · ailleurs : `data` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="decouper-language-model-method"><b>decouper</b> <i>méthode d'un modèle de langage</i></p>

Découpe un texte en morceaux (tokens).

`llm.decouper("hello world")` · ailleurs : `tokenize()` · anglais : `chop` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="demander-aux-voisins-layer"><b>demander_aux_voisins</b> <i>couche</i></p>

Chaque point d'un graphe fait la moyenne de lui-même et de ses voisins, puis 64 neurones réfléchissent.

`sb.demander_aux_voisins(64)` · ailleurs : `GCNConv` · anglais : `ask_the_neighbors` · [chap. 16](/fr/livre/16-qui-connait-qui)

<p class="entry" id="depuis-csv-function"><b>depuis_csv</b> <i>fonction</i></p>

Un tableau depuis un fichier CSV, avec la colonne à deviner.

`sb.depuis_csv("houses.csv", reponse="price")` · ailleurs : `read_csv()` · anglais : `from_csv` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="depuis-dossier-function"><b>depuis_dossier</b> <i>fonction</i></p>

Des images depuis un dossier : le nom de chaque sous-dossier est la réponse.

`sb.depuis_dossier("pets/", taille=(64, 64))` · ailleurs : `ImageFolder` · anglais : `from_folder` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="depuis-listes-function"><b>depuis_listes</b> <i>fonction</i></p>

Des données déjà en mémoire. Des réponses qui sont des noms deviennent des choix, par ordre alphabétique.

`sb.depuis_listes(entrees, reponses)` · ailleurs : `TensorDataset` · anglais : `from_lists` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="depuis-phrases-function"><b>depuis_phrases</b> <i>fonction</i></p>

Des phrases : chaque mot devient son numéro dans le vocabulaire.

`sb.depuis_phrases(phrases, reponses)` · ailleurs : `TextVectorization` · anglais : `from_sentences` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="depuis-texte-function"><b>depuis_texte</b> <i>fonction</i></p>

Un texte entier, depuis un fichier.

`sb.depuis_texte("book.txt")` · ailleurs : `TextDataset` · anglais : `from_text` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="depuis-un-graphe-function"><b>depuis_un_graphe</b> <i>fonction</i></p>

Un graphe : des points avec leurs nombres, et qui est relié à qui. `None` pour les réponses inconnues.

`sb.depuis_un_graphe(points, liens, reponses)` · ailleurs : `Data (PyG)` · anglais : `from_graph` · [chap. 16](/fr/livre/16-qui-connait-qui)

<p class="entry" id="deviner-brain-method"><b>deviner</b> <i>méthode d'un cerveau</i></p>

Sa réponse. Un cerveau devine, toujours.

`bro.deviner(x)` · ailleurs : `predict()` · anglais : `guess` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="discuter-language-model-method"><b>discuter</b> <i>méthode d'un modèle de langage</i></p>

Une conversation dans le terminal.

`llm.discuter()` · ailleurs : `chat()` · anglais : `talk` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="discuter-avec-language-model-method"><b>discuter_avec</b> <i>méthode d'un modèle de langage</i></p>

Répond à une question, ou continue une conversation.

`llm.discuter_avec("What is the capital of France?")` · ailleurs : `chat(messages)` · anglais : `talk_with` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="diviser-function"><b>diviser</b> <i>fonction</i></p>

Met 20 % des données de côté, pour tester plus tard. Sur un texte, garde la fin.

`sb.diviser(donnees, garder_pour_plus_tard=0.2)` · ailleurs : `train_test_split()` · anglais : `split` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="donnees-class"><b>Donnees</b> <i>classe</i></p>

Des exemples et leurs réponses.

`sb.Donnees` · ailleurs : `Dataset` · anglais : `Dataset` · [chap. 5](/fr/livre/05-donnees)

## E

<p class="entry" id="ecole-built-in-data"><b>ecole</b> <i>données fournies</i></p>

Un graphe : 400 élèves, leurs goûts, leurs amitiés, et leur club parmi 4.

`sb.datasets.ecole()` · anglais : `school` · [chap. 16](/fr/livre/16-qui-connait-qui)

<p class="entry" id="ecraser-layer"><b>ecraser</b> <i>couche</i></p>

La moyenne des mots d'une phrase : une seule liste de nombres. L'ordre est perdu.

`sb.ecraser()` · ailleurs : `GlobalAveragePooling1D` · anglais : `mash` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="ecraser01-activation"><b>ecraser01</b> <i>activation</i></p>

Écrase tout entre 0 et 1.

`sb.ecraser01` · ailleurs : `sigmoid` · anglais : `squash01` · [chap. 2](/fr/livre/02-neurones)

<p class="entry" id="ecraser-des-deux-cotes-activation"><b>ecraser_des_deux_cotes</b> <i>activation</i></p>

Écrase tout entre -1 et 1.

`sb.ecraser_des_deux_cotes` · ailleurs : `tanh` · anglais : `squash_both_ways` · [chap. 2](/fr/livre/02-neurones)

<p class="entry" id="empiler-function"><b>empiler</b> <i>fonction</i></p>

Empile des tableaux de même forme le long d'une nouvelle dimension.

`sb.empiler([a, b], axe=1)` · ailleurs : `torch.stack` · anglais : `stack` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="en-listes-numbers-method"><b>en_listes</b> <i>méthode des nombres</i></p>

Les nombres, en listes Python.

`x.en_listes()` · ailleurs : `tolist()` · anglais : `tolist` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="en-pourcentages-activation"><b>en_pourcentages</b> <i>activation</i></p>

Transforme des scores en pourcentages qui font 100 %.

`sb.en_pourcentages` · ailleurs : `softmax` · anglais : `into_percentages` · [chap. 2](/fr/livre/02-neurones)

<p class="entry" id="erreur-au-carre-judge"><b>erreur_au_carre</b> <i>juge</i></p>

L'écart entre la réponse devinée et la bonne, au carré. Pour les nombres.

`sb.erreur_au_carre` · ailleurs : `mse` · anglais : `squared_error` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="exemple-data-method"><b>exemple</b> <i>méthode des données</i></p>

Un seul exemple, par son numéro.

`donnees.exemple(3)` · ailleurs : `dataset[i]` · anglais : `example` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="exp-numbers-method"><b>exp</b> <i>méthode des nombres</i></p>

L'exponentielle de chaque nombre. `x.log()` fait le contraire.

`x.exp()` · ailleurs : `exp()` · [chap. 1](/fr/livre/01-nombres)

## F

<p class="entry" id="fabriquer-un-decoupeur-function"><b>fabriquer_un_decoupeur</b> <i>fonction</i></p>

Un découpeur : un morceau par lettre, puis les paires les plus fréquentes collées, jusqu'à 500 morceaux (BPE).

`sb.fabriquer_un_decoupeur(texte, morceaux=500)` · ailleurs : `train_tokenizer()` · anglais : `make_chopper` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="faire-attention-layer"><b>faire_attention</b> <i>couche</i></p>

Chaque mot pose une question, la compare avec l'étiquette de chaque mot, et prend leurs contenus. `regarde_seulement_avant=True` pour un cerveau qui écrit, `partager_etiquettes=3` pour GQA, `tourne=True` pour RoPE.

`sb.faire_attention(tetes=4)` · ailleurs : `MultiHeadAttention` · anglais : `pay_attention` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="faire-semblant-de-grosses-bouchees-brain-method"><b>faire_semblant_de_grosses_bouchees</b> <i>méthode d'un cerveau</i></p>

Un pas tous les 4 lots : les pas d'un lot 4 fois plus gros, la mémoire d'un petit.

`bro.faire_semblant_de_grosses_bouchees(4)` · ailleurs : `gradient_accumulation()` · anglais : `pretend_bigger_bites` · [chap. 9](/fr/livre/09-faire-plus-avec-moins)

<p class="entry" id="faussaire-et-detective-function"><b>faussaire_et_detective</b> <i>fonction</i></p>

Un faussaire transforme 16 nombres au hasard en image, un détective dit « vraie ou fausse ? ». Ils apprennent l'un contre l'autre.

`sb.faussaire_et_detective(faussaire, detective, idees=16)` · ailleurs : `GAN` · anglais : `forger_and_detective` · [chap. 17](/fr/livre/17-inventer)

<p class="entry" id="fenetres-numbers-method"><b>fenetres</b> <i>méthode des nombres</i></p>

Tous les carrés de 3 x 3 d'un lot d'images. Un pixel dans plusieurs carrés reçoit le blâme de chacun.

`x.fenetres(3, pas=1, pad=0)` · ailleurs : `unfold()` · anglais : `windows` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="fleurs-built-in-data"><b>fleurs</b> <i>données fournies</i></p>

150 fleurs mesurées, le classique.

`sb.datasets.fleurs()` · ailleurs : `Iris` · anglais : `flowers` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="forme-property"><b>forme</b> <i>propriété</i></p>

La forme du tableau : `(3, 4)`, c'est 3 lignes de 4.

`x.forme` · ailleurs : `shape` · anglais : `shape` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="fusionner-ce-qu-il-a-appris-language-model-method"><b>fusionner_ce_qu_il_a_appris</b> <i>méthode d'un modèle de langage</i></p>

Met les petits changements dans le modèle lui-même.

`llm.fusionner_ce_qu_il_a_appris()` · ailleurs : `merge_lora()` · anglais : `merge_what_it_learned` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

## G

<p class="entry" id="garder-brain-method"><b>garder</b> <i>méthode d'un cerveau</i></p>

Garde le cerveau dans un fichier `.smol` (du safetensors : l'ouvrir ne lance jamais de code).

`bro.garder("digits.smol")` · ailleurs : `save()` · anglais : `keep` · [chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="garder-nombres-function"><b>garder_nombres</b> <i>fonction</i></p>

Garde seulement les nombres d'une de tes couches.

`sb.garder_nombres(couche, "layer.smol")` · ailleurs : `save_weights()` · anglais : `keep_numbers` · [chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="garder-stable-layer"><b>garder_stable</b> <i>couche</i></p>

Donne aux nombres de chaque mot une moyenne de 0 et un écart de 1. `centrer=False` divise seulement par leur taille (RMSNorm).

`sb.garder_stable()` · ailleurs : `LayerNorm, RMSNorm` · anglais : `keep_it_steady` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="gaveuperror-error"><b>GaveUpError</b> <i>erreur</i></p>

Les nombres ont explosé pendant l'apprentissage. `the numbers exploded at round 3: the loss became nan.`

[chap. 4](/fr/livre/04-construire-un-cerveau)

## H

<p class="entry" id="hasard-function"><b>hasard</b> <i>fonction</i></p>

Un tableau de nombres au hasard, autour de 0.

`sb.hasard(3, 4)` · ailleurs : `randn` · anglais : `random` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="historique-property"><b>historique</b> <i>propriété</i></p>

À quel point il s'est trompé après chaque tour : `tours`, `premier`, `dernier`, `meilleur`.

`bro.historique.dernier` · ailleurs : `history` · anglais : `history` · [chap. 4](/fr/livre/04-construire-un-cerveau)

## I

<p class="entry" id="ignorer-negatifs-activation"><b>ignorer_negatifs</b> <i>activation</i></p>

Remplace les nombres négatifs par 0. C'est tout. Celle par défaut.

`sb.neurones(128, puis=sb.ignorer_negatifs)` · ailleurs : `relu` · anglais : `ignore_negatives` · [chap. 2](/fr/livre/02-neurones)

<p class="entry" id="ignorer-negatifs-en-douceur-activation"><b>ignorer_negatifs_en_douceur</b> <i>activation</i></p>

Pareil, en douceur.

`sb.ignorer_negatifs_en_douceur` · ailleurs : `gelu` · anglais : `smooth_ignore_negatives` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="image-function"><b>image</b> <i>fonction</i></p>

Des images de 28 x 28. Avec `couleurs=3`, en couleurs. `bro.regarde((28, 28))` dit la même chose.

`sb.image(28, 28)` · ailleurs : `input()` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="inventer-des-trucs-language-model-method"><b>inventer_des_trucs</b> <i>méthode d'un modèle de langage</i></p>

Écrit la suite. Littéralement ce que fait un modèle de langage. `bizarrerie=` est la température, `arreter_a=` s'arrête à un texte, `en_direct=True` affiche au fur et à mesure.

`llm.inventer_des_trucs("ROMEO:", max_morceaux=200, bizarrerie=0.8)` · ailleurs : `generate()` · anglais : `make_stuff_up` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="invoquer-function"><b>invoquer</b> <i>fonction</i></p>

Un modèle de langage entraîné par quelqu'un d'autre : SmolLM2-135M-Instruct, 135 millions de nombres, qui sait discuter.

`sb.invoquer("smollm2-135m")` · ailleurs : `from_pretrained()` · anglais : `summon` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

## J

<p class="entry" id="jeter-un-oeil-function"><b>jeter_un_oeil</b> <i>fonction</i></p>

Montre 5 exemples. Les images sont dessinées avec des caractères.

`sb.jeter_un_oeil(donnees, 5)` · ailleurs : `head()` · anglais : `peek` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="joue-le-role-language-model-method"><b>joue_le_role</b> <i>méthode d'un modèle de langage</i></p>

Donne un rôle au modèle.

`llm.joue_le_role("a grumpy librarian")` · ailleurs : `system prompt` · anglais : `act_like` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="juge-par-brain-method"><b>juge_par</b> <i>méthode d'un cerveau</i></p>

Comment on mesure l'erreur. Si on ne le dit pas, le cerveau prend le juge qui va avec ses réponses.

`bro.juge_par("surprise")` · ailleurs : `loss=` · anglais : `judged_by` · [chap. 4](/fr/livre/04-construire-un-cerveau)

## L

<p class="entry" id="log-numbers-method"><b>log</b> <i>méthode des nombres</i></p>

Le logarithme de chaque nombre.

`x.log()` · ailleurs : `log()` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="lui-meme-kind-of-answer"><b>lui_meme</b> <i>sorte de réponse</i></p>

L'exemple lui-même : le cerveau apprend à le recopier à travers un passage étroit.

`bro.repond(sb.lui_meme())` · ailleurs : `autoencoder` · anglais : `itself` · [chap. 15](/fr/livre/15-se-recopier)

## M

<p class="entry" id="maisons-built-in-data"><b>maisons</b> <i>données fournies</i></p>

Des prix de maisons, pour deviner un nombre.

`sb.datasets.maisons()` · ailleurs : `California Housing` · anglais : `houses` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="max-numbers-method"><b>max</b> <i>méthode des nombres</i></p>

Le plus grand nombre. Seul le gagnant reçoit le blâme.

`x.max(axe=0)` · ailleurs : `max()` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="melanger-function"><b>melanger</b> <i>fonction</i></p>

Mélange les exemples.

`sb.melanger(donnees)` · ailleurs : `shuffle()` · anglais : `shuffle` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="meme-chance-function"><b>meme_chance</b> <i>fonction</i></p>

La même chance à chaque fois : les mêmes résultats.

`sb.meme_chance(42)` · ailleurs : `seed()` · anglais : `same_luck` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="memorizeditwarning-warning"><b>MemorizedItWarning</b> <i>avertissement</i></p>

Bien meilleur sur ce dont il a appris que sur de nouveaux exemples : il a appris par cœur (overfitting).

[chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="milieu-flou-layer"><b>milieu_flou</b> <i>couche</i></p>

Le milieu d'un autoencodeur : 8 nombres un peu flous, pour pouvoir en inventer de nouveaux.

`sb.milieu_flou(8)` · ailleurs : `Reparameterize (VAE)` · anglais : `fuzzy_middle` · [chap. 15](/fr/livre/15-se-recopier)

<p class="entry" id="moins-de-bruit-kind-of-answer"><b>moins_de_bruit</b> <i>sorte de réponse</i></p>

L'image propre sous du bruit, avec 100 niveaux de bruit.

`bro.repond(sb.moins_de_bruit(etapes=100))` · ailleurs : `diffusion (DDPM)` · anglais : `less_noise` · [chap. 17](/fr/livre/17-inventer)

<p class="entry" id="moliere-built-in-data"><b>moliere</b> <i>données fournies</i></p>

23 pièces de Molière, 1,4 million de caractères.

`sb.datasets.moliere()` · [chap. 13](/fr/livre/13-en-francais)

<p class="entry" id="montre-l-interieur-brain-method"><b>montre_l_interieur</b> <i>méthode d'un cerveau</i></p>

Les couches, combien de nombres chacune apprend, et la taille du cerveau.

`bro.montre_l_interieur()` · ailleurs : `summary()` · anglais : `show_me_inside` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="montrer-les-progres-brain-method"><b>montrer_les_progres</b> <i>méthode d'un cerveau</i></p>

Dessine à quel point il s'est trompé, tour après tour.

`bro.montrer_les_progres()` · ailleurs : `plot_history()` · anglais : `show_progress` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="mot-suivant-kind-of-answer"><b>mot_suivant</b> <i>sorte de réponse</i></p>

Le morceau de texte suivant, après chaque morceau. `sb.Bavard` le règle tout seul.

`sb.mot_suivant(morceaux)` · ailleurs : `language modeling` · anglais : `next_word` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="moteur-function"><b>moteur</b> <i>fonction</i></p>

Le nom de ce qui calcule en ce moment.

`sb.moteur()` · anglais : `engine` · [chap. 14](/fr/livre/14-plus-vite)

<p class="entry" id="mots-en-nombres-layer"><b>mots_en_nombres</b> <i>couche</i></p>

Donne à chaque mot une liste de 64 nombres, apprise.

`sb.mots_en_nombres(64)` · ailleurs : `Embedding` · anglais : `word_to_numbers` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="moyenne-numbers-method"><b>moyenne</b> <i>méthode des nombres</i></p>

La moyenne, de tous les nombres ou le long d'une dimension.

`x.moyenne()` · ailleurs : `mean()` · anglais : `mean` · [chap. 1](/fr/livre/01-nombres)

## N

<p class="entry" id="neurones-layer"><b>neurones</b> <i>couche</i></p>

128 neurones, chacun relié à tout ce qui entre. `puis=` choisit l'activation.

`sb.neurones(128)` · ailleurs : `Dense, Linear` · anglais : `neurons` · [chap. 2](/fr/livre/02-neurones)

<p class="entry" id="noanswererror-error"><b>NoAnswerError</b> <i>erreur</i></p>

Le cerveau ne sait pas quoi répondre. `brain "x" knows how to look and think, but not what to answer.`

[chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="nodataerror-error"><b>NoDataError</b> <i>erreur</i></p>

Apprendre sans données. `be_wrong_less... with what? the brain has no data.`

[chap. 5](/fr/livre/05-donnees)

<p class="entry" id="nogpuerror-error"><b>NoGpuError</b> <i>erreur</i></p>

Pas de carte graphique utilisable. `smolbrain can't use a graphics card here: CuPy is not installed`

[chap. 14](/fr/livre/14-plus-vite)

<p class="entry" id="nombres-function"><b>nombres</b> <i>fonction</i></p>

Fabrique un tableau de nombres (un tenseur).

`sb.nombres([[1, 2], [3, 4]])` · ailleurs : `tensor` · anglais : `numbers` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="notfounderror-error"><b>NotFoundError</b> <i>erreur</i></p>

Un fichier ou un modèle introuvable. `there is no file "digts.smol".`

[chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="nothingtoblameerror-error"><b>NothingToBlameError</b> <i>erreur</i></p>

`trouver_les_coupables()` sans rien à blâmer. `nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.`

[chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="notkeptwarning-warning"><b>NotKeptWarning</b> <i>avertissement</i></p>

Quelque chose qui ne peut pas aller dans un `.smol`, comme ton propre juge. `its judge, my_judge, is your own function: a file can't hold a function, so it isn't kept.`

[chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="notlearningwarning-warning"><b>NotLearningWarning</b> <i>avertissement</i></p>

Autant d'erreurs, ou plus, après beaucoup de tours. `wrong by about the same amount after 12 rounds (4.0278 at first, 4.0278 at the end).`

[chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="numero-de-place-layer"><b>numero_de_place</b> <i>couche</i></p>

Ajoute à chaque mot une liste de nombres apprise pour sa place. Sans elle, l'attention ne voit pas l'ordre.

`sb.numero_de_place()` · ailleurs : `PositionalEmbedding` · anglais : `position_tag` · [chap. 10](/fr/livre/10-faire-attention)

## O

<p class="entry" id="ou-ca-coince-brain-method"><b>ou_ca_coince</b> <i>méthode d'un cerveau</i></p>

Ce qu'il confond : les 4 pris pour des 9.

`bro.ou_ca_coince(plus_tard)` · ailleurs : `confusion_matrix()` · anglais : `where_it_fails` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="oublier-blame-numbers-method"><b>oublier_blame</b> <i>méthode des nombres</i></p>

Remet le blâme à zéro.

`x.oublier_blame()` · ailleurs : `zero_grad()` · anglais : `forget_blame` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="oublier-expres-brain-method"><b>oublier_expres</b> <i>méthode d'un cerveau</i></p>

Oublie 20 % des neurones au hasard pendant l'apprentissage, pour que le cerveau n'apprenne pas par cœur.

`bro.oublier_expres(0.2)` · ailleurs : `dropout()` · anglais : `forget_on_purpose` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="oui-ou-non-kind-of-answer"><b>oui_ou_non</b> <i>sorte de réponse</i></p>

Oui ou non.

`sb.oui_ou_non()` · ailleurs : `binary classification` · anglais : `yes_or_no` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="ouvrir-function"><b>ouvrir</b> <i>fonction</i></p>

Ouvre un cerveau gardé.

`sb.ouvrir("digits.smol")` · ailleurs : `load()` · anglais : `open` · [chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="ouvrir-nombres-function"><b>ouvrir_nombres</b> <i>fonction</i></p>

Les remet.

`sb.ouvrir_nombres(couche, "layer.smol")` · ailleurs : `load_weights()` · anglais : `open_numbers` · [chap. 7](/fr/livre/07-garder-un-cerveau)

## P

<p class="entry" id="pasmalins-class"><b>PasMalins</b> <i>classe</i></p>

Des pas qui s'adaptent à chaque nombre. Ceux par défaut.

`sb.PasMalins` · ailleurs : `Adam` · anglais : `SmartSteps` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="passimples-class"><b>PasSimples</b> <i>classe</i></p>

Des pas simples, toujours de la même taille.

`sb.PasSimples` · ailleurs : `SGD` · anglais : `PlainSteps` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="peser-brain-method"><b>peser</b> <i>méthode d'un cerveau</i></p>

La taille du cerveau, en mémoire et sur le disque.

`bro.peser()` · ailleurs : `size()` · anglais : `weigh` · [chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="phrases-function"><b>phrases</b> <i>fonction</i></p>

Des phrases de 20 mots au plus, en numéros du vocabulaire.

`sb.phrases(20, vocabulaire)` · ailleurs : `input()` · anglais : `sentences` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="pires-reponses-brain-method"><b>pires_reponses</b> <i>méthode d'un cerveau</i></p>

Les 10 exemples où il s'est le plus trompé.

`bro.pires_reponses(plus_tard, 10)` · ailleurs : `top_errors()` · anglais : `worst_guesses` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="plusieurs-parmi-kind-of-answer"><b>plusieurs_parmi</b> <i>sorte de réponse</i></p>

Plusieurs choix parmi 5 à la fois.

`sb.plusieurs_parmi(5)` · ailleurs : `multi-label` · anglais : `some_of` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="pourquoi-brain-method"><b>pourquoi</b> <i>méthode d'un cerveau</i></p>

Explique chaque choix qu'il a fait tout seul.

`bro.pourquoi()` · ailleurs : `explain()` · anglais : `why` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

<p class="entry" id="prendre-data-method"><b>prendre</b> <i>méthode des données</i></p>

Une partie des exemples, par leurs numéros.

`donnees.prendre(range(1000))` · ailleurs : `Subset` · anglais : `pick` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="prouve-le-brain-method"><b>prouve_le</b> <i>méthode d'un cerveau</i></p>

Le score sur des données dont il n'a jamais appris, à côté de celui d'un cerveau qui donne toujours la réponse la plus courante.

`bro.prouve_le(plus_tard)` · ailleurs : `evaluate()` · anglais : `prove_it` · [chap. 6](/fr/livre/06-a-t-il-vraiment-appris)

## Q

<p class="entry" id="qui-l-a-fait-built-in-data"><b>qui_l_a_fait</b> <i>données fournies</i></p>

10 000 petites phrases sur deux animaux : lequel l'a fait ? Seul l'ordre des mots le dit.

`sb.datasets.qui_l_a_fait()` · anglais : `who_did_it` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="qui-regarde-qui-brain-method"><b>qui_regarde_qui</b> <i>méthode d'un cerveau</i></p>

Combien chaque mot a regardé chaque mot, en %.

`bro.qui_regarde_qui("the dog was seen by the cat")` · ailleurs : `attention_map()` · anglais : `who_looks_at_whom` · [chap. 10](/fr/livre/10-faire-attention)

## R

<p class="entry" id="raccourci-layer"><b>raccourci</b> <i>couche</i></p>

Ajoute ce qui entre à ce que donnent ses couches. Aide les cerveaux profonds à apprendre.

`sb.raccourci(*layers)` · ailleurs : `Residual` · anglais : `shortcut` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="ralentir-avec-le-temps-brain-method"><b>ralentir_avec_le_temps</b> <i>méthode d'un cerveau</i></p>

Des pas de plus en plus petits au fil de l'apprentissage.

`bro.ralentir_avec_le_temps()` · ailleurs : `lr_scheduler` · anglais : `slow_down_over_time` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="recoller-language-model-method"><b>recoller</b> <i>méthode d'un modèle de langage</i></p>

Recolle des morceaux en texte.

`llm.recoller(morceaux)` · ailleurs : `detokenize()` · anglais : `unchop` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="reflechir-layer-method"><b>reflechir</b> <i>méthode d'une couche</i></p>

Ce qu'une couche fait de ce qui entre. `couche(x)` l'appelle.

`def reflechir(self, x):` · ailleurs : `forward()` · anglais : `think` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="reflechit-avec-brain-method"><b>reflechit_avec</b> <i>méthode d'un cerveau</i></p>

Les couches, dans l'ordre. Un simple nombre, c'est autant de neurones.

`bro.reflechit_avec(sb.aplatir(), 128, 64)` · ailleurs : `layers` · anglais : `thinks_with` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="reformer-numbers-method"><b>reformer</b> <i>méthode des nombres</i></p>

Change la forme, garde les nombres.

`x.reformer(4, 3)` · ailleurs : `reshape()` · anglais : `reshape` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="regarde-brain-method"><b>regarde</b> <i>méthode d'un cerveau</i></p>

Ce que regarde le cerveau. Si on ne le dit pas, il le devine à partir des données.

`bro.regarde(sb.image(28, 28))` · ailleurs : `input()` · anglais : `looks_at` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="rendre-equitable-layer"><b>rendre_equitable</b> <i>couche</i></p>

Première couche : met toutes les colonnes à la même échelle, apprise sur les données d'entraînement. `remplir_les_trous=True` bouche les trous avec la moyenne de la colonne.

`sb.rendre_equitable(remplir_les_trous=True)` · ailleurs : `Normalization` · anglais : `make_it_fair` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="repond-brain-method"><b>repond</b> <i>méthode d'un cerveau</i></p>

Ce que répond le cerveau. Si on ne le dit pas, il le devine à partir des données.

`bro.repond("cat", "dog")` · ailleurs : `output()` · anglais : `answers` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="retient-l-ordre-layer"><b>retient_l_ordre</b> <i>couche</i></p>

Lit une phrase dans l'ordre, un mot à la fois, et garde un résumé de 64 nombres. `sorte="simple"` n'a pas de portes, `a_chaque_pas=True` donne la mémoire après chaque mot.

`sb.retient_l_ordre(64)` · ailleurs : `GRU, RNN` · anglais : `remembers_order` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="retrecir-layer"><b>retrecir</b> <i>couche</i></p>

Garde le plus grand nombre de chaque carré de 2 x 2 : l'image devient 2 fois plus petite dans chaque sens.

`sb.retrecir(2)` · ailleurs : `MaxPool2d` · anglais : `shrink` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="rever-brain-method"><b>rever</b> <i>méthode d'un cerveau</i></p>

Invente 4 nouveaux exemples. Pour un cerveau `moins_de_bruit`, `tous_les=25` les montre sortir du bruit.

`bro.rever(4, tous_les=25)` · ailleurs : `sample()` · anglais : `dream` · [chap. 17](/fr/livre/17-inventer)

## S

<p class="entry" id="sans-blame-function"><b>sans_blame</b> <i>fonction</i></p>

Calcule sans suivre le blâme : plus rapide, moins de mémoire.

`with sb.sans_blame():` · ailleurs : `no_grad()` · anglais : `no_blame` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="se-calmer-brain-method"><b>se_calmer</b> <i>méthode d'un cerveau</i></p>

Empêche le cerveau de sur-réagir à une erreur.

`bro.se_calmer()` · ailleurs : `clip_gradients()` · anglais : `calm_down` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="se-souvenir-layer-method"><b>se_souvenir</b> <i>méthode d'une couche</i></p>

Remet des nombres donnés par `ce_qu_il_sait`.

`couche.se_souvenir(nombres)` · ailleurs : `load_state_dict()` · anglais : `remember` · [chap. 7](/fr/livre/07-garder-un-cerveau)

<p class="entry" id="se-souvenir-jusqu-a-language-model-method"><b>se_souvenir_jusqu_a</b> <i>méthode d'un modèle de langage</i></p>

Combien de morceaux de texte il retient.

`llm.se_souvenir_jusqu_a(2048)` · ailleurs : `context_length` · anglais : `remember_up_to` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="se-tromper-moins-brain-method"><b>se_tromper_moins</b> <i>méthode d'un cerveau</i></p>

Apprend : parcourt les données 5 fois, et se trompe un peu moins à chaque fois. `prudemment=True` fait de plus petits pas, `pas=0.001` en donne la taille exacte, `taille_des_bouchees=32` la taille des lots, `verifier_avec=plus_tard` mesure sur d'autres données après chaque tour.

`bro.se_tromper_moins(fois=5)` · ailleurs : `train(), fit()` · anglais : `be_wrong_less` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="se-tromper-moins-function"><b>se_tromper_moins</b> <i>fonction</i></p>

Pareil, en fonction.

`sb.se_tromper_moins(bro, entrees, reponses, fois=100)` · ailleurs : `train()` · anglais : `be_wrong_less` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="serrer-brain-method"><b>serrer</b> <i>méthode d'un cerveau</i></p>

Range chaque nombre en 16, 8 ou 4 bits : 2, 4 ou environ 7 fois plus petit. Il répond toujours, mais n'apprend plus.

`bro.serrer(8)` · ailleurs : `quantize()` · anglais : `squeeze` · [chap. 9](/fr/livre/09-faire-plus-avec-moins)

<p class="entry" id="shakespeare-built-in-data"><b>shakespeare</b> <i>données fournies</i></p>

Les pièces de Shakespeare, 1,1 million de caractères.

`sb.datasets.shakespeare()` · ailleurs : `TinyShakespeare` · [chap. 11](/fr/livre/11-des-cerveaux-qui-ecrivent)

<p class="entry" id="somme-numbers-method"><b>somme</b> <i>méthode des nombres</i></p>

Additionne les nombres, tous ou le long d'une dimension.

`x.somme(axe=0)` · ailleurs : `sum()` · anglais : `sum` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="surprise-judge"><b>surprise</b> <i>juge</i></p>

À quel point le cerveau est surpris par la bonne réponse. Pour les choix.

`sb.surprise` · ailleurs : `cross_entropy` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="surprise-oui-non-judge"><b>surprise_oui_non</b> <i>juge</i></p>

Pareil, pour oui ou non.

`sb.surprise_oui_non` · ailleurs : `binary_cross_entropy` · anglais : `yes_no_surprise` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="swish-activation"><b>swish</b> <i>activation</i></p>

Chaque nombre fois `ecraser01` de lui-même.

`sb.swish` · ailleurs : `silu` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

## T

<p class="entry" id="taille-property"><b>taille</b> <i>propriété</i></p>

Combien de nombres contient le tableau.

`x.taille` · ailleurs : `numel()` · anglais : `size` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="tanh-numbers-method"><b>tanh</b> <i>méthode des nombres</i></p>

Écrase chaque nombre entre -1 et 1.

`x.tanh()` · ailleurs : `tanh()` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="tenir-dans-brain-method"><b>tenir_dans</b> <i>méthode d'un cerveau</i></p>

Serre juste assez pour tenir dans cette mémoire.

`bro.tenir_dans("150KB")` · anglais : `fit_in` · [chap. 9](/fr/livre/09-faire-plus-avec-moins)

<p class="entry" id="toobigerror-error"><b>TooBigError</b> <i>erreur</i></p>

Pas assez de mémoire. `brain "big" doesn't fit in 1.0 KB, even squeezed to 4 bits: it still takes 566.4 KB.`

[chap. 9](/fr/livre/09-faire-plus-avec-moins)

<p class="entry" id="touche-pas-brain-method"><b>touche_pas</b> <i>méthode d'un cerveau</i></p>

Ces couches n'apprennent plus. Si on ne donne rien, tout le cerveau.

`bro.touche_pas(bro.couches[:-1])` · ailleurs : `freeze()` · anglais : `dont_touch` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="tourner-sur-function"><b>tourner_sur</b> <i>fonction</i></p>

Choisit ce qui calcule : `"native"` (NumPy et un peu de C), `"numpy"`, ou `"gpu"` (une carte graphique NVIDIA, avec CuPy). `"auto"` choisit pour toi.

`sb.tourner_sur("carte_graphique")` · ailleurs : `set_backend()` · anglais : `run_on` · [chap. 14](/fr/livre/14-plus-vite)

<p class="entry" id="transposer-numbers-method"><b>transposer</b> <i>méthode des nombres</i></p>

Les lignes deviennent des colonnes.

`x.T` · ailleurs : `transpose(), .T` · anglais : `transpose` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="trouver-les-coupables-numbers-method"><b>trouver_les_coupables</b> <i>méthode des nombres</i></p>

Calcule quelle part de l'erreur vient de chaque nombre : les gradients.

`erreur.trouver_les_coupables()` · ailleurs : `backward()` · anglais : `find_who_to_blame` · [chap. 3](/fr/livre/03-se-tromper-moins)

<p class="entry" id="tu-peux-toucher-brain-method"><b>tu_peux_toucher</b> <i>méthode d'un cerveau</i></p>

Elles réapprennent.

`bro.tu_peux_toucher()` · ailleurs : `unfreeze()` · anglais : `touch_again` · [chap. 12](/fr/livre/12-apprendre-encore-un-peu)

<p class="entry" id="type-property"><b>type</b> <i>propriété</i></p>

La sorte de nombres : `float32`, sauf si on demande autre chose.

`x.type` · ailleurs : `dtype` · anglais : `dtype` · [chap. 1](/fr/livre/01-nombres)

## U

<p class="entry" id="un-nombre-kind-of-answer"><b>un_nombre</b> <i>sorte de réponse</i></p>

Un nombre, comme un prix.

`sb.un_nombre()` · ailleurs : `regression` · anglais : `a_number` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="un-parmi-kind-of-answer"><b>un_parmi</b> <i>sorte de réponse</i></p>

Une réponse parmi plusieurs choix, avec des noms ou juste un nombre : `sb.un_parmi(10)`.

`sb.un_parmi("cat", "dog")` · ailleurs : `classification` · anglais : `one_of` · [chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="uns-function"><b>uns</b> <i>fonction</i></p>

Un tableau rempli de 1.

`sb.uns(3, 4)` · ailleurs : `ones` · anglais : `ones` · [chap. 1](/fr/livre/01-nombres)

## V

<p class="entry" id="valeur-numbers-method"><b>valeur</b> <i>méthode des nombres</i></p>

Le seul nombre du tableau, en nombre Python.

`x.valeur()` · ailleurs : `item()` · anglais : `item` · [chap. 1](/fr/livre/01-nombres)

<p class="entry" id="vers-dossier-function"><b>vers_dossier</b> <i>fonction</i></p>

Écrit les images en fichiers PNG, un dossier par réponse.

`sb.vers_dossier(donnees, "some_digits/")` · ailleurs : `save_images()` · anglais : `to_folder` · [chap. 8](/fr/livre/08-voir-des-choses)

<p class="entry" id="vetements-built-in-data"><b>vetements</b> <i>données fournies</i></p>

70 000 petites images de vêtements.

`sb.datasets.vetements()` · ailleurs : `FashionMNIST` · anglais : `clothes` · [chap. 5](/fr/livre/05-donnees)

<p class="entry" id="vocabulary-property"><b>vocabulary</b> <i>propriété</i></p>

Tous les mots, dans l'ordre de leurs numéros. `""` complète les phrases courtes, `"?"` remplace les mots inconnus.

`donnees.vocabulary` · ailleurs : `vocab` · [chap. 10](/fr/livre/10-faire-attention)

<p class="entry" id="voila-des-trucs-brain-method"><b>voila_des_trucs</b> <i>méthode d'un cerveau</i></p>

Les données dont le cerveau apprend.

`bro.voila_des_trucs(apprendre)` · ailleurs : `fit(data)` · anglais : `here_is_stuff` · [chap. 5](/fr/livre/05-donnees)

## W

<p class="entry" id="wrongjudgeerror-error"><b>WrongJudgeError</b> <i>erreur</i></p>

Le juge ne va pas avec les réponses. `squared_error can't judge a brain that answers one of 3 choices.`

[chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="wrongshapeerror-error"><b>WrongShapeError</b> <i>erreur</i></p>

Ce qui entre n'a pas la forme attendue. `brain "flowers" looks at 4 columns, but got examples of shape (3,).`

[chap. 4](/fr/livre/04-construire-un-cerveau)

<p class="entry" id="wrongthingerror-error"><b>WrongThingError</b> <i>erreur</i></p>

La mauvaise sorte de chose, comme une fonction au lieu d'une couche. `thinks_with() needs layers, got <function squash01>.`

[chap. 4](/fr/livre/04-construire-un-cerveau)

## Z

<p class="entry" id="zeros-function"><b>zeros</b> <i>fonction</i></p>

Un tableau rempli de 0. `sb.uns` le remplit de 1.

`sb.zeros(3, 4)` · ailleurs : `zeros` · [chap. 1](/fr/livre/01-nombres)

## De PyTorch à smolbrain

| Ailleurs | Dans smolbrain |
|---|---|
| .T | [`transposer`](#transposer-numbers-method) |
| Adam | [`PasMalins`](#pasmalins-class) |
| attention_map() | [`qui_regarde_qui`](#qui-regarde-qui-brain-method) |
| autoencoder | [`lui_meme`](#lui-meme-kind-of-answer) |
| autoencodeur, VAE | [`lui_meme`](#lui-meme-kind-of-answer), [`milieu_flou`](#milieu-flou-layer) |
| backward() | [`trouver_les_coupables`](#trouver-les-coupables-numbers-method) |
| batch size | [`se_tromper_moins`](#se-tromper-moins-brain-method) |
| binary classification | [`oui_ou_non`](#oui-ou-non-kind-of-answer) |
| binary_cross_entropy | [`surprise_oui_non`](#surprise-oui-non-judge) |
| California Housing | [`maisons`](#maisons-built-in-data) |
| chat() | [`discuter`](#discuter-language-model-method) |
| chat(messages) | [`discuter_avec`](#discuter-avec-language-model-method) |
| classification | [`un_parmi`](#un-parmi-kind-of-answer) |
| clip_gradients() | [`se_calmer`](#se-calmer-brain-method) |
| confusion_matrix() | [`ou_ca_coince`](#ou-ca-coince-brain-method) |
| context_length | [`se_souvenir_jusqu_a`](#se-souvenir-jusqu-a-language-model-method) |
| Conv2d | [`chercheur_de_motifs`](#chercheur-de-motifs-layer) |
| count_tokens() | [`compter_les_morceaux`](#compter-les-morceaux-language-model-method) |
| cross_entropy | [`surprise`](#surprise-judge) |
| data | [`data`](#data-property) |
| Data (PyG) | [`depuis_un_graphe`](#depuis-un-graphe-function) |
| Dataset | [`Donnees`](#donnees-class) |
| dataset[i] | [`exemple`](#exemple-data-method) |
| Dense | [`neurones`](#neurones-layer) |
| detokenize() | [`recoller`](#recoller-language-model-method) |
| diffusion | [`moins_de_bruit`](#moins-de-bruit-kind-of-answer), [`rever`](#rever-brain-method) |
| diffusion (DDPM) | [`moins_de_bruit`](#moins-de-bruit-kind-of-answer) |
| dropout() | [`oublier_expres`](#oublier-expres-brain-method) |
| dtype | [`type`](#type-property) |
| early_stopping() | [`arreter_quand_ca_saoule`](#arreter-quand-ca-saoule-brain-method) |
| Embedding | [`mots_en_nombres`](#mots-en-nombres-layer) |
| epoch | [`se_tromper_moins`](#se-tromper-moins-brain-method) |
| estimate_memory() | [`budget`](#budget-brain-method) |
| evaluate() | [`prouve_le`](#prouve-le-brain-method) |
| exp() | [`exp`](#exp-numbers-method) |
| explain() | [`pourquoi`](#pourquoi-brain-method) |
| FashionMNIST | [`vetements`](#vetements-built-in-data) |
| feature_maps() | [`ce_qu_il_voit`](#ce-qu-il-voit-brain-method) |
| fine-tuning | [`apprendre_encore_un_peu`](#apprendre-encore-un-peu-language-model-method), [`touche_pas`](#touche-pas-brain-method) |
| finetune() | [`apprendre_encore_un_peu`](#apprendre-encore-un-peu-language-model-method) |
| fit() | [`se_tromper_moins`](#se-tromper-moins-brain-method) |
| fit(data) | [`voila_des_trucs`](#voila-des-trucs-brain-method) |
| Flatten | [`aplatir`](#aplatir-numbers-method) |
| flatten() | [`aplatir`](#aplatir-numbers-method) |
| forward() | [`reflechir`](#reflechir-layer-method) |
| freeze() | [`touche_pas`](#touche-pas-brain-method) |
| from_pretrained() | [`invoquer`](#invoquer-function) |
| GAN | [`faussaire_et_detective`](#faussaire-et-detective-function) |
| GCNConv | [`demander_aux_voisins`](#demander-aux-voisins-layer) |
| gelu | [`ignorer_negatifs_en_douceur`](#ignorer-negatifs-en-douceur-activation) |
| generate() | [`inventer_des_trucs`](#inventer-des-trucs-language-model-method) |
| GlobalAveragePooling1D | [`ecraser`](#ecraser-layer) |
| GNN, GCN | [`depuis_un_graphe`](#depuis-un-graphe-function), [`demander_aux_voisins`](#demander-aux-voisins-layer) |
| GPT | [`Bavard`](#bavard-class) |
| grad | [`blame`](#blame-property) |
| gradient | [`blame`](#blame-property), [`trouver_les_coupables`](#trouver-les-coupables-numbers-method) |
| gradient_accumulation() | [`faire_semblant_de_grosses_bouchees`](#faire-semblant-de-grosses-bouchees-brain-method) |
| GRU | [`retient_l_ordre`](#retient-l-ordre-layer) |
| head() | [`jeter_un_oeil`](#jeter-un-oeil-function) |
| history | [`historique`](#historique-property) |
| ImageFolder | [`depuis_dossier`](#depuis-dossier-function) |
| input() | [`regarde`](#regarde-brain-method), [`colonnes`](#colonnes-function), [`image`](#image-function), [`phrases`](#phrases-function) |
| Iris | [`fleurs`](#fleurs-built-in-data) |
| item() | [`valeur`](#valeur-numbers-method) |
| language modeling | [`mot_suivant`](#mot-suivant-kind-of-answer) |
| LayerNorm | [`garder_stable`](#garder-stable-layer) |
| layers | [`reflechit_avec`](#reflechit-avec-brain-method), [`couches`](#couches-property) |
| learning rate | [`se_tromper_moins`](#se-tromper-moins-brain-method), [`apprend_comme`](#apprend-comme-brain-method) |
| Linear | [`neurones`](#neurones-layer) |
| LLM, GPT | [`Bavard`](#bavard-class), [`invoquer`](#invoquer-function) |
| load() | [`ouvrir`](#ouvrir-function) |
| load_state_dict() | [`se_souvenir`](#se-souvenir-layer-method) |
| load_weights() | [`ouvrir_nombres`](#ouvrir-nombres-function) |
| log() | [`log`](#log-numbers-method) |
| LoRA | [`apprendre_encore_un_peu`](#apprendre-encore-un-peu-language-model-method) |
| loss() | [`a_quel_point_faux`](#a-quel-point-faux-brain-method) |
| loss= | [`juge_par`](#juge-par-brain-method) |
| lr_scheduler | [`ralentir_avec_le_temps`](#ralentir-avec-le-temps-brain-method) |
| max() | [`max`](#max-numbers-method) |
| MaxPool2d | [`retrecir`](#retrecir-layer) |
| mean() | [`moyenne`](#moyenne-numbers-method) |
| merge_lora() | [`fusionner_ce_qu_il_a_appris`](#fusionner-ce-qu-il-a-appris-language-model-method) |
| MNIST | [`chiffres`](#chiffres-built-in-data) |
| Model | [`Cerveau`](#cerveau-class) |
| mse | [`erreur_au_carre`](#erreur-au-carre-judge) |
| multi-label | [`plusieurs_parmi`](#plusieurs-parmi-kind-of-answer) |
| MultiHeadAttention | [`faire_attention`](#faire-attention-layer) |
| nn.Module | [`Couche`](#couche-class) |
| no_grad() | [`sans_blame`](#sans-blame-function) |
| Normalization | [`rendre_equitable`](#rendre-equitable-layer) |
| numel() | [`taille`](#taille-property) |
| ones | [`uns`](#uns-function) |
| optimizer= | [`apprend_comme`](#apprend-comme-brain-method) |
| output() | [`repond`](#repond-brain-method) |
| overfitting | [`oublier_expres`](#oublier-expres-brain-method), [`MemorizedItWarning`](#memorizeditwarning-warning) |
| parameters() | [`ce_qui_apprend`](#ce-qui-apprend-layer-method) |
| perceptron multicouche (MLP) | [`neurones`](#neurones-layer) |
| plot_history() | [`montrer_les_progres`](#montrer-les-progres-brain-method) |
| PositionalEmbedding | [`numero_de_place`](#numero-de-place-layer) |
| predict() | [`deviner`](#deviner-brain-method) |
| predict_proba() | [`a_quel_point_sur`](#a-quel-point-sur-brain-method) |
| QLoRA | [`apprendre_encore_un_peu`](#apprendre-encore-un-peu-language-model-method) |
| quantization | [`serrer`](#serrer-brain-method), [`tenir_dans`](#tenir-dans-brain-method) |
| quantize() | [`serrer`](#serrer-brain-method) |
| randn | [`hasard`](#hasard-function) |
| RandomAugment | [`chambouler`](#chambouler-layer) |
| read_csv() | [`depuis_csv`](#depuis-csv-function) |
| reconstruct() | [`copies_de`](#copies-de-brain-method) |
| regression | [`un_nombre`](#un-nombre-kind-of-answer) |
| relu | [`ignorer_negatifs`](#ignorer-negatifs-activation) |
| Reparameterize (VAE) | [`milieu_flou`](#milieu-flou-layer) |
| réseau convolutif (CNN) | [`chercheur_de_motifs`](#chercheur-de-motifs-layer), [`retrecir`](#retrecir-layer) |
| reshape() | [`reformer`](#reformer-numbers-method) |
| Residual | [`raccourci`](#raccourci-layer) |
| RMSNorm | [`garder_stable`](#garder-stable-layer) |
| RNN | [`retient_l_ordre`](#retient-l-ordre-layer) |
| RNN, GRU | [`retient_l_ordre`](#retient-l-ordre-layer) |
| saliency_map() | [`ce_qu_il_regarde`](#ce-qu-il-regarde-brain-method) |
| sample() | [`rever`](#rever-brain-method) |
| save() | [`garder`](#garder-brain-method) |
| save_images() | [`vers_dossier`](#vers-dossier-function) |
| save_weights() | [`garder_nombres`](#garder-nombres-function) |
| seed() | [`meme_chance`](#meme-chance-function) |
| set_backend() | [`tourner_sur`](#tourner-sur-function) |
| SGD | [`PasSimples`](#passimples-class) |
| shape | [`forme`](#forme-property) |
| shuffle() | [`melanger`](#melanger-function) |
| sigmoid | [`ecraser01`](#ecraser01-activation) |
| silu | [`swish`](#swish-activation) |
| size() | [`peser`](#peser-brain-method) |
| softmax | [`en_pourcentages`](#en-pourcentages-activation) |
| state_dict() | [`ce_qu_il_sait`](#ce-qu-il-sait-layer-method) |
| Subset | [`prendre`](#prendre-data-method) |
| sum() | [`somme`](#somme-numbers-method) |
| summary() | [`montre_l_interieur`](#montre-l-interieur-brain-method) |
| system prompt | [`joue_le_role`](#joue-le-role-language-model-method) |
| system_info() | [`ce_que_je_peux_me_payer`](#ce-que-je-peux-me-payer-function) |
| tanh | [`ecraser_des_deux_cotes`](#ecraser-des-deux-cotes-activation) |
| tanh() | [`tanh`](#tanh-numbers-method) |
| température | [`inventer_des_trucs`](#inventer-des-trucs-language-model-method) |
| tenseur | [`nombres`](#nombres-function) |
| tensor | [`nombres`](#nombres-function) |
| TensorDataset | [`depuis_listes`](#depuis-listes-function) |
| TextDataset | [`depuis_texte`](#depuis-texte-function) |
| TextVectorization | [`depuis_phrases`](#depuis-phrases-function) |
| TinyShakespeare | [`shakespeare`](#shakespeare-built-in-data) |
| tokenize() | [`decouper`](#decouper-language-model-method) |
| tokenizer, BPE | [`fabriquer_un_decoupeur`](#fabriquer-un-decoupeur-function), [`decouper`](#decouper-language-model-method) |
| tolist() | [`en_listes`](#en-listes-numbers-method) |
| top_errors() | [`pires_reponses`](#pires-reponses-brain-method) |
| torch.stack | [`empiler`](#empiler-function) |
| train() | [`se_tromper_moins`](#se-tromper-moins-brain-method) |
| train_test_split() | [`diviser`](#diviser-function) |
| train_tokenizer() | [`fabriquer_un_decoupeur`](#fabriquer-un-decoupeur-function) |
| transformer | [`bloc_de_reflexion`](#bloc-de-reflexion-layer), [`faire_attention`](#faire-attention-layer) |
| TransformerBlock | [`bloc_de_reflexion`](#bloc-de-reflexion-layer) |
| transpose() | [`transposer`](#transposer-numbers-method) |
| unfold() | [`fenetres`](#fenetres-numbers-method) |
| unfreeze() | [`tu_peux_toucher`](#tu-peux-toucher-brain-method) |
| Upsample | [`agrandir`](#agrandir-layer) |
| vocab | [`vocabulary`](#vocabulary-property) |
| y | [`bonnes_reponses`](#bonnes-reponses-data-method) |
| zero_grad() | [`oublier_blame`](#oublier-blame-numbers-method) |
| zeros | [`zeros`](#zeros-function) |
