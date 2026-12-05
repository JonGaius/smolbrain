# Introduction

Ce livre construit une librairie de deep learning à partir de zéro, un chapitre à la fois, en expliquant chaque ligne au passage.

À la fin, tu sauras ce qui se passe dans un réseau de neurones, pourquoi il apprend, et comment un modèle de langage écrit du texte. Pas comme de la magie : comme du code que tu as lu et lancé toi-même.

::: warning Fait pour apprendre, pas pour les projets sérieux
smolbrain est là pour comprendre comment marche le deep learning, en lisant et en lançant chaque pièce. Pour un vrai projet (un produit, de la recherche, un modèle dont d'autres dépendent), prends **PyTorch** : plus rapide, plus grand, entretenu par des milliers de personnes. Quand tu as fini le livre, [Après le livre : de smolbrain à PyTorch](/fr/livre/vers-pytorch) est le pont.
:::

## Pour qui

Toute personne qui connaît un peu Python : variables, fonctions, boucles, listes. C'est tout.

- **Pas besoin de maths.** Chaque idée est d'abord expliquée avec des mots et de petits nombres. Les maths viennent après, seulement quand elles aident.
- **Pas besoin de connaître le machine learning.** Le chapitre 1 part de simples nombres.

## Comment le lire

Chaque chapitre correspond à une partie du code de smolbrain :

1. **L'idée**, expliquée avec une image de tous les jours.
2. **Le code que tu écris** avec smolbrain.
3. **Sous le capot** : le code de smolbrain qui fait marcher tout ça, avec des liens vers les vrais fichiers.
4. **À toi** : de petits exercices, avec des réponses à déplier.

Tu peux t'arrêter après l'étape 2 et quand même utiliser smolbrain. C'est à l'étape 3 qu'on apprend vraiment.

::: info Le code est en anglais
L'API de smolbrain est en anglais (`find_who_to_blame()`, « trouver qui blâmer »). Ce livre traduit chaque nom la première fois qu'il apparaît. Une version française de l'API (`import smolbrain.fr`) arrivera au chapitre 13.
:::

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install smolbrain
```

Pour lire et modifier son code pendant que tu suis le livre, installe-le plutôt depuis GitHub :

```bash
git clone https://github.com/JonGaius/smolbrain.git
cd smolbrain
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Vérifie que ça marche :

```python
import smolbrain as sb
print(sb.__version__)
```

## Les chapitres

| # | Chapitre | État |
|---|---|---|
| 1 | [Ton cerveau n'est que des nombres](./01-nombres) | ✅ Prêt |
| 2 | [Les briques : neurones et couches](./02-neurones) | ✅ Prêt |
| 3 | [Se tromper moins : loss, optimiseurs, entraînement](./03-se-tromper-moins) | ✅ Prêt |
| 4 | [Construire un cerveau](./04-construire-un-cerveau) | ✅ Prêt |
| 5 | [Ce dont le cerveau apprend : les datasets](./05-donnees) | ✅ Prêt |
| 6 | [A-t-il vraiment appris ? Vérifier le travail d'un cerveau](./06-a-t-il-vraiment-appris) | ✅ Prêt |
| 7 | [Garder un cerveau : les fichiers `.smol`](./07-garder-un-cerveau) | ✅ Prêt |
| 8 | [Voir des choses : chercheurs de motifs et rétrécissement](./08-voir-des-choses) | ✅ Prêt |
| 9 | [Faire plus avec moins : budget et serrage](./09-faire-plus-avec-moins) | ✅ Prêt |
| 10 | [Faire attention : lire les mots dans l'ordre](./10-faire-attention) | ✅ Prêt |
| 11 | [Des cerveaux qui écrivent : un petit modèle de langage](./11-des-cerveaux-qui-ecrivent) | ✅ Prêt |
| 12 | [Apprendre encore un peu : un vrai modèle de langage, discuter, LoRA](./12-apprendre-encore-un-peu) | ✅ Prêt |
| 13 | [En français : la même bibliothèque, dans ta langue](./13-en-francais) | ✅ Prêt |
| 14 | [Plus vite : quelques lignes de C](./14-plus-vite) | ✅ Prêt |

**Chapitres bonus :** d'autres sortes de cerveaux.

| # | Chapitre | État |
|---|---|---|
| 15 | [Se recopier : autoencodeurs, et un premier rêve](./15-se-recopier) | ✅ Prêt |
| 16 | [Qui connaît qui : apprendre d'un graphe](./16-qui-connait-qui) | ✅ Prêt |
| 17 | [Inventer : un faussaire, un détective, et un nettoyeur](./17-inventer) | ✅ Prêt |

**Après le livre :** [de smolbrain à PyTorch](./vers-pytorch), pour les vrais projets. Le même cerveau dans les deux, les noms côte à côte, les pièges, et comment emmener ton cerveau.

Le plan complet est sur la [feuille de route](/project/roadmap) (en anglais).

## Tu cherches un type de réseau ?

Chacun a son chapitre, et ses noms sérieux dans le [dictionnaire](/fr/reference/dictionnaire).

| Tu cherches | Chapitre | Dans smolbrain |
|---|---|---|
| Un réseau de neurones simple (MLP, couches denses) | [2](./02-neurones), [4](./04-construire-un-cerveau) | `sb.neurones`, `sb.Cerveau` |
| Un **CNN** (convolutions, pooling) | [8](./08-voir-des-choses) | `sb.chercheur_de_motifs`, `sb.retrecir` |
| Un **RNN**, un **GRU** | [10](./10-faire-attention) | `sb.retient_l_ordre` |
| L'attention, un **transformer** | [10](./10-faire-attention) | `sb.faire_attention`, `sb.bloc_de_reflexion` |
| Un modèle de langage (**LLM**), un découpeur (tokenizer) | [11](./11-des-cerveaux-qui-ecrivent) | `sb.Bavard`, `sb.Decoupeur` |
| Un LLM pré-entraîné, discuter, **LoRA**, **QLoRA** | [12](./12-apprendre-encore-un-peu) | `sb.invoquer`, `bro.discuter`, `bro.apprendre_encore_un_peu` |
| Un **autoencodeur**, un **VAE** | [15](./15-se-recopier) | `sb.lui_meme`, `sb.milieu_flou` |
| Un réseau sur graphe (**GNN**, GCN) | [16](./16-qui-connait-qui) | `sb.depuis_un_graphe`, `sb.demander_aux_voisins` |
| Un **GAN** | [17](./17-inventer) | `sb.faussaire_et_detective` |
| Un modèle de **diffusion** | [17](./17-inventer) | `sb.moins_de_bruit`, `bro.rever` |

::: tip Chaque nom a un jumeau sérieux
smolbrain utilise des noms honnêtes et un peu drôles : `find_who_to_blame()` au lieu de `backward()`. Si tu connais déjà PyTorch, les noms sérieux marchent aussi. Les deux sont dans le [dictionnaire](/fr/reference/dictionnaire).
:::
