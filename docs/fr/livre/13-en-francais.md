# 13. En français

**Noms sérieux :** internationalisation (une API en français).

Depuis le début de ce livre, le code est en anglais : `be_wrong_less`, `thinks_with`, `make_stuff_up`. smolbrain a pourtant deux dictionnaires, et dans le français, `be_wrong_less` s'appelle `se_tromper_moins` et un cerveau est un `Cerveau`. Jusqu'ici, c'était un plan. Dans ce chapitre, il devient vrai : toute la bibliothèque, dans ta langue, sans l'écrire deux fois.

C'est aussi un chapitre sur une astuce utile bien au-delà du français : comment donner à une bibliothèque un deuxième jeu de noms, pour que les deux fassent toujours exactement la même chose. Et à la fin, notre barde du chapitre 11 a un cousin français, qui a appris avec Molière.

**Tu vas apprendre :**

- comment utiliser smolbrain en français, et le mélanger avec l'anglais ;
- comment marche une **couche de traduction** : une table de noms, et quelques petites machines ;
- comment les erreurs et les alertes prennent des noms français, et pourquoi leurs phrases pas (encore) ;
- comment un cerveau apprend à écrire du Molière, accents compris.

## Le même cerveau, en français

Une seule ligne change : l'import.

```python
import smolbrain.fr as sb

sb.meme_chance(0)
apprendre, plus_tard = sb.diviser(sb.datasets.fleurs(), garder_pour_plus_tard=0.2)

bro = sb.Cerveau("fleurs")
bro.reflechit_avec(sb.rendre_equitable(), sb.neurones(8))
bro.voila_des_trucs(apprendre)
bro.se_tromper_moins(fois=100, silencieux=True)
bro.prouve_le(plus_tard)
print(bro.deviner([5.1, 3.5, 1.4, 0.2]))
```

```
right 27 times out of 30: 90.0%
(always answering versicolor would be right 43.3% of the time)
setosa
```

Les fleurs du chapitre 5. `meme_chance` est `same_luck`, `diviser` est `split`, `reflechit_avec` est `thinks_with`, `se_tromper_moins(fois=100)` est `be_wrong_less(times=100)`. Pas seulement les noms des fonctions : leurs **réglages** aussi (`fois`, `silencieux`, `garder_pour_plus_tard`). Et `bro` reste `bro` : c'est un prénom, pas un mot.

Il n'y a pas d'accents dans les noms : `reflechit_avec`, pas `réfléchit_avec`. Python accepte les accents, mais sur la plupart des claviers, c'est pénible à taper.

Ce qu'il affiche est toujours en anglais. On y revient plus bas.

## Mélanger

Le français et l'anglais sont la même bibliothèque, donc ils se mélangent :

```python
import smolbrain

print(type(bro).__name__, isinstance(bro, smolbrain.Brain))
bro.be_wrong_less(times=10, quiet=True)
bro.prove_it(plus_tard)
bro.garder("fleurs")
encore = smolbrain.open("fleurs")
print(type(encore).__name__, isinstance(encore, sb.Cerveau))
encore.prouve_le(plus_tard)
```

```
Cerveau True
right 27 times out of 30: 90.0%
(always answering versicolor would be right 43.3% of the time)
kept brain "fleurs" in fleurs.smol: 75 numbers, 4.4 KB.
Brain True
right 27 times out of 30: 90.0%
(always answering versicolor would be right 43.3% of the time)
```

Un `Cerveau` est un `Brain`. Et un `Brain`, ouvert avec le `open` anglais, compte comme un `Cerveau`, et répond à `prouve_le`. Une collègue peut écrire la moitié anglaise d'un projet, toi la moitié française, et les cerveaux passent de l'une à l'autre. Le fichier `.smol` ne sait pas quelle langue l'a fait.

## Comment ça marche

Le plus simple serait de copier la bibliothèque et de traduire chaque ligne. Alors chaque changement devrait être fait deux fois, et un jour les deux ne seraient plus d'accord. smolbrain fait l'inverse : la couche française **ne calcule jamais rien**. Elle traduit seulement des noms, puis appelle le code anglais.

Tout part d'une table, [`fr/names.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/names.py) : le dictionnaire français, en code. Une ligne par nom :

```python
FONCTIONS = {
    "nombres": "numbers",
    "neurones": "neurons",
    "se_tromper_moins": "be_wrong_less",
    ...
}
MOTS_CLES = {
    "fois": "times",
    "silencieux": "quiet",
    ...
}
```

Puis trois petites machines s'en servent.

**1. Une enveloppe pour chaque fonction.** `sb.se_tromper_moins` est une nouvelle fonction, faite à partir de `be_wrong_less`, qui traduit les réglages qu'elle reçoit, puis appelle l'anglaise :

```python
def en_francais(function, name):
    def french(*args, **settings):
        english = settings_in_english(name, settings)   # fois=3 -> times=3
        return function(*args, **english)
    return french
```

C'est l'idée (la vraie, quelques lignes plus longue, traduit aussi les erreurs). Certaines valeurs sont des mots aussi : `sb.Bavard(taille="minuscule")` est `Blabber(size="tiny")`.

Toutes les fonctions n'ont pas d'enveloppe. Les activations et les juges sont **donnés** à d'autres fonctions (`puis=sb.ecraser01`), et gardés dans les fichiers par leur nom : `sb.ecraser01` est `squash01` lui-même, tel quel.

**2. Des méthodes françaises sur les classes anglaises.** `bro.se_tromper_moins` doit marcher sur tous les cerveaux, y compris ceux faits par du code anglais (`smolbrain.open`, `sb.invoquer`). Alors quand tu fais `import smolbrain.fr`, chaque classe anglaise reçoit ses méthodes françaises : `Brain.se_tromper_moins` appelle `self.be_wrong_less`, avec des réglages français. Python permet d'ajouter des méthodes à une classe après coup. D'habitude, c'est une mauvaise idée ; ici, c'est tout l'intérêt, et les tests vérifient qu'aucun nom français ne cache jamais un nom anglais.

**3. Des classes jumelles.** `sb.Cerveau` est une petite classe faite à partir de `Brain`, dont le seul travail est de traduire les réglages de `Cerveau(...)`. Un `isinstance` spécial fait compter chaque `Brain` comme un `Cerveau`. Pour tes propres couches, `sb.Couche` demande une méthode `reflechir(self, x)`, et l'appelle quand le cerveau demande `think`.

Tout le reste (le cerveau, l'apprentissage, les fichiers) est le même code, en anglais, quelle que soit la langue dans laquelle tu l'appelles.

## Erreurs et alertes

Les erreurs qui enseignent sont le plus dur à traduire : ce sont des phrases, environ deux cents, écrites partout dans le code. smolbrain traduit leurs **noms**, et les noms **dedans** :

```python
vide = sb.Cerveau("vide")
vide.se_tromper_moins(fois=3)
```

```
smolbrain.fr.errors.ErreurPasDeDonnees: se_tromper_moins... with what? the brain has no data.
  try: bro.voila_des_trucs(data) first, or bro.se_tromper_moins(inputs, answers)
```

L'erreur est la jumelle française de `NoDataError`, `ErreurPasDeDonnees`. Et son conseil dit `voila_des_trucs`, pas `here_is_stuff` : quand une erreur sort de la couche française, chaque nom anglais suivi de `(`, `=` ou `...` est remplacé par son jumeau français. La phrase autour reste en anglais.

`ErreurPasDeDonnees` hérite de `NoDataError`, qui hérite du `RuntimeError` de Python : `except NoDataError` et `except RuntimeError` l'attrapent aussi. Du code qui ne sait rien du français continue de marcher.

Les alertes ont droit au même traitement. Un cerveau avec deux fois plus de neurones, sur les mêmes fleurs :

```python
sb.meme_chance(0)
gros = sb.Cerveau("gros")
gros.reflechit_avec(sb.rendre_equitable(), sb.neurones(16))
gros.voila_des_trucs(apprendre)
gros.se_tromper_moins(fois=100, silencieux=True)
gros.prouve_le(plus_tard)
```

```
right 25 times out of 30: 83.3%
(always answering versicolor would be right 43.3% of the time)
fleurs.py:34: AlerteParCoeur: 96.7% right on what it learned from, 83.3% on new examples: it memorized instead of learning.
  try: more examples first. then oublier_expres(0.2), or a smaller brain
  gros.prouve_le(plus_tard)
```

`MemorizedItWarning` est devenue `AlerteParCoeur`, et son conseil dit `oublier_expres(0.2)`. Elle montre ta propre ligne, pas l'intérieur de smolbrain.

Pourquoi pas les phrases ? Parce qu'il y en a environ deux cents, dans tous les coins du code, et chacune devrait garder une traduction juste quand l'anglaise change. Il faut un autre outil pour ça : un catalogue de messages, chacun dans ses deux langues. C'est sur la [feuille de route](/project/roadmap). D'ici là, smolbrain dit honnêtement ce qu'il fait : des noms français, des phrases anglaises.

## Molière

Shakespeare a un cousin français dans `sb.datasets` (aussi en anglais : le nom est le même) :

```python
moliere = sb.datasets.moliere()
sb.jeter_un_oeil(moliere, 12)
```

```
downloading moliere: moliere-1.txt (628 KB), only the first time...
downloading moliere: moliere-2.txt (580 KB), only the first time...
downloading moliere: moliere-3.txt (653 KB), only the first time...
moliere: 1,390,146 characters, 221,424 words, 52,385 lines

  PERSONNAGES
  
    GORGIBUS, père de Lucile.
    LUCILE, fille de Gorgibus.
    VALÈRE, amant de Lucile.
    SABINE, cousine de Lucile.
    SGANARELLE, valet de Valère.
    GROS-RENÉ, valet de Gorgibus.
    UN AVOCAT.
  
  SCÈNE I.--VALÈRE, SABINE.
  
```

23 pièces, du *Médecin volant* à *Tartuffe*, en passant par *Le Misanthrope* et *Dom Juan*. Elles viennent des trois premiers tomes de ses œuvres complètes, imprimés en 1888, sur le Projet Gutenberg. Les tomes ont aussi les introductions de l'éditeur et des centaines de notes ; smolbrain ne garde que les pièces (de chaque liste de personnages à son « FIN »), et enlève les notes. L'orthographe est celle du XVIIe siècle : « auroit » pour « aurait ».

Un peu plus de texte que Shakespeare, avec plus de lettres :

```python
lettres = sb.fabriquer_un_decoupeur(moliere)
print(lettres)
print(lettres.morceaux[60:])
```

```
chopper(97 pieces, letters only)
['m', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'x', 'y', 'z', '{', '}', '«', 'º', '»', 'Ç', 'È', 'É', 'Ê', 'Ï', 'à', 'â', 'æ', 'ç', 'è', 'é', 'ê', 'ë', 'î', 'ï', 'ô', 'ù', 'û', 'œ']
```

97 morceaux au lieu de 66 : le français a besoin de `é`, `è`, `à`, `ç`, `œ`... et des guillemets `«` `»`. Les `{` `}` viennent des listes de personnages, où une accolade regroupe deux rôles joués par le même comédien.

Un `Bavard` est un `Blabber`, exactement comme le barde :

```python
sb.meme_chance(0)
apprendre, plus_tard = sb.diviser(moliere, garder_pour_plus_tard=0.1)
barde = sb.Bavard("poquelin")
barde.voila_des_trucs(apprendre)
print(barde.a_quel_point_faux(plus_tard))
barde.se_tromper_moins(fois=3, verifier_avec=plus_tard)
```

```
brain "poquelin" cuts text into 96 pieces, one per letter (from the moliere text)
5.179083704728887
round 1/3  wrong by 2.1600 (1.7695 on the check data)
round 2/3  wrong by 1.6905 (1.6647 on the check data)
round 3/3  wrong by 1.6022 (1.6357 on the check data)
```

96 morceaux cette fois : un caractère rare du texte n'apparaît que dans les derniers 10 %, gardés pour plus tard. Les trois tours ont pris 9 minutes ici, pendant que mon ordinateur faisait aussi autre chose : plus de texte que Shakespeare, et 96 scores à donner pour chaque morceau au lieu de 66.

```python
sb.meme_chance(1)
print(barde.inventer_des_trucs("SGANARELLE.\n\n"))
```

```
SGANARELLE.

Là vous m'il ren fait là?

ELuceroit mi pourmint soufin soup autre mour, il
prétoit sange, de
ce qui, sique à d'aut la misse, c'est à sortin!

  PIERLYCAS, bien à permu, rende.

SCÈNE ALÉISETTE.
```

Il a trouvé la forme des pièces : un NOM en majuscules avec un point, une ligne vide, la réplique. Des indications de jeu après une virgule (`PIERLYCAS, bien à permu`), et des scènes : `SCÈNE ALÉISETTE`. Des mots français, `c'est`, `autre`, `ce qui`, et des accents aux bons endroits : `à` tout seul, `é` dans les mots. Des fins en « -oit » (`prétoit`), comme l'orthographe de 1888. Ça ne veut rien dire, de la même façon que le barde.

Qu'est-ce qu'il attend ensuite ?

```python
print(barde.a_quel_point_sur("Que diable allait-il faire dans cette gal"))
print(barde.a_quel_point_sur("Je vous assure que vous vous tromp"))
```

```
19.3% a, 14.9% e, 14.6% i, 11.0% ., 6.3% ,
28.3% e, 13.4% a, 10.8% r, 9.1% o, 7.5% l
```

« vous vous tromp » : `e` d'abord, ce qui fait « trompez ». « dans cette gal » : la réplique célèbre finit par « galère », mais `è` n'est pas dans ses cinq premiers. L'exercice 1 explique pourquoi.

La bizarrerie marche comme au chapitre 11. Avec 0,6, et 300 morceaux :

```python
sb.meme_chance(2)
print(barde.inventer_des_trucs("TARTUFFE.\n\n", bizarrerie=0.6, max_morceaux=300))
```

```
TARTUFFE.

  J'ai ces de laisse honneur cette.

  ARISTE.

  CHutez-vous ma quelqui ne à perdui, autroit en amie.
```

Ensuite, il n'a plus écrit que des espaces jusqu'à la fin de ses 300 morceaux (pas montrés). Les vers de Molière sont décalés de deux espaces ; après quelques-unes, un cerveau prudent (bizarrerie 0,6) trouve que le morceau le plus probable après une espace est... une autre espace. C'est la boucle du chapitre 11 à bizarrerie 0, sous une autre forme.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
Aucune autre bibliothèque de deep learning n'a de couche française, mais l'astuce est courante en Python : `functools.wraps` pour faire une fonction à partir d'une autre, des arguments nommés renommés à la volée, des méthodes ajoutées à une classe de l'extérieur (*monkey patching*), et une métaclasse avec `__instancecheck__` pour qu'`isinstance` voie deux classes comme une seule. Les noms sérieux anglais (`train`, `fit`, `predict`) marchent toujours sous `smolbrain.fr` : ce sont des noms anglais, et les noms anglais marchent toujours.
:::

## Sous le capot

- [`fr/names.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/names.py) : les tables, et rien d'autre. Les tests vérifient que chaque nom français pointe vers un nom anglais qui existe, et que chaque réglage de chaque fonction a un nom français.
- [`fr/translation.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/translation.py) : les trois machines. Une alerte levée pendant l'apprentissage est gardée jusqu'à la fin de l'appel, puis relevée sous son nom français. Donc sous `smolbrain.fr`, une alerte apparaît à la fin de `se_tromper_moins`, pas au milieu.
- [`fr/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/__init__.py) : `Cerveau`, `Bavard`, `Couche`, et les noms anglais en secours (un `__getattr__` de module : `sb.Brain` marche sous `smolbrain.fr`).
- [`fr/errors.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/errors.py) : les jumelles françaises, chacune héritant de son erreur anglaise.
- [`data/datasets/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/datasets/__init__.py) : `moliere()`, et les 20 lignes qui ne gardent que les pièces.

## À toi

**1.** « Que diable allait-il faire dans cette galère ? » est la réplique la plus célèbre de Molière. Pourquoi le barde n'attend-il pas de `è` après « gal » ? Compte « galère » et « galant » dans le texte.

::: details Réponse
```python
barde = sb.ouvrir("poquelin")
print(barde.a_quel_point_sur("Que diable allait-il faire dans cette gal", nombre=10))
texte = str(sb.datasets.moliere())
for mot in ["galère", "galant", "gala", "gal"]:
    print(mot, texte.count(mot))
```

```
19.3% a, 14.9% e, 14.6% i, 11.0% ., 6.3% ,, 4.4% d, 3.9%  , 3.9% é, 3.7% o, 3.4% è
galère 1
galant 70
gala 83
gal 154
```

La réplique célèbre est dans *Les Fourberies de Scapin*, dans un tome suivant : « galère » n'apparaît qu'une fois dans ces trois-là. « galant » (un amoureux, un prétendant) apparaît 70 fois. Sur les 154 « gal », plus de la moitié continuent avec un `a` : le barde a appris exactement ça. `è` est 10e, à 3,4 %.

Un cerveau sait ce qu'il a lu, pas ce qui est célèbre. Apprendre avec le bon texte compte autant qu'apprendre bien.
:::

**2.** Que se passe-t-il si tu donnes le même réglage deux fois, une fois dans chaque langue : `barde.se_tromper_moins(fois=1, times=2)` ?

::: details Réponse
```
smolbrain.fr.errors.ErreurMauvaiseChose: se_tromper_moins() got times= twice: once in French, once in English.
  try: give it once, in either language.
```

Les deux deviennent `times=`. Plutôt que de choisir pour toi, smolbrain s'arrête. Une fonction qui ignorerait l'un des deux en silence serait le pire des bugs : tout tourne, et le cerveau apprend 1 tour au lieu de 2, ou l'inverse.
:::

**3.** Donne à `se_tromper_moins` un nom à toi : `apprendre`. Fais-le marcher sur tous les cerveaux, y compris ceux de `smolbrain.open`.

::: details Réponse
```python
sb.Cerveau.apprendre = sb.Cerveau.se_tromper_moins
print(hasattr(sb.Cerveau("x"), "apprendre"), hasattr(barde, "apprendre"))
```

```
True False
```

Sur `Cerveau`, ça marche pour les `Cerveau` seulement : `barde` est un `Blabber`, et un cerveau de `smolbrain.open` un `Brain`. Aucun des deux n'est vraiment un `Cerveau` (ils comptent comme un seul pour `isinstance`). Mets-le là où vit la méthode anglaise, et tous les cerveaux l'ont :

```python
sb.Brain.apprendre = sb.Brain.se_tromper_moins
```

C'est exactement ce que fait `smolbrain.fr` pour chaque méthode française.
:::

## En résumé

- `import smolbrain.fr as sb` : chaque nom du dictionnaire qui existe en anglais marche en français, réglages compris (`fois=3`, `taille="minuscule"`). Pas d'accents dans les noms.
- Le français et l'anglais se mélangent : mêmes objets, mêmes fichiers. Un `Brain` compte comme un `Cerveau`.
- La couche française ne calcule jamais rien : une table de noms (`fr/names.py`), des enveloppes qui traduisent les réglages, des méthodes françaises ajoutées aux classes anglaises, des classes jumelles.
- Les erreurs et les alertes sortent sous leur nom français (`ErreurPasDeDonnees`, `AlerteParCoeur`), avec les noms de leurs conseils traduits. Les phrases restent en anglais, pour l'instant.
- `sb.datasets.moliere()` : 23 pièces, 1,4 million de caractères. Un barde apprend le français, les accents et l'orthographe du XVIIe siècle, avec des lettres seulement.

**La suite :** tout ce qu'on a fait tourne avec NumPy, et le chapitre 12 a montré sa limite : un cerveau serré en 4 bits mettait 14 secondes pour une phrase. Au chapitre 14, smolbrain écrit ses premières lignes de C, pour les parties les plus lentes, et vérifie qu'elles donnent les mêmes réponses.
