# Après le livre : de smolbrain à PyTorch

**Noms sérieux :** PyTorch, boucle d'entraînement, `DataLoader`, `state_dict`, `transformers` de Hugging Face.

smolbrain est fait **pour apprendre** comment marche le deep learning : chaque pièce assez petite pour être lue, chaque nom qui dit ce qu'il fait, chaque erreur qui s'explique. Il n'est pas fait pour les projets sérieux.

Pour un vrai projet (un produit, de la recherche, un modèle dont d'autres dépendent, beaucoup de données, une carte graphique à bien utiliser), prends **PyTorch**. Ce n'est pas de la modestie, c'est mesuré :

- **La vitesse.** Sur la même carte (une Tesla T4, sur Colab), le cerveau des chiffres du chapitre 8 apprend en 14 secondes avec PyTorch, 56 avec smolbrain. Avec de plus grosses bouchées : 1,1 seconde contre 3,3. Sur un processeur aussi, PyTorch va presque deux fois plus vite ([les mesures](https://github.com/JonGaius/smolbrain/tree/main/benchmarks)).
- **Tout ce qu'il y a autour.** Des milliers de modèles déjà entraînés, des librairies pour les images, le son et le texte, des outils pour apprendre sur plusieurs cartes à la fois, pour servir un modèle à des millions de personnes.
- **Les gens.** PyTorch est entretenu par des milliers de personnes et d'entreprises. smolbrain est un livre avec une librairie dedans, entretenu par une personne, encore en alpha : des noms peuvent changer.

La bonne nouvelle : tu ne perds rien en changeant. PyTorch fait exactement ce que tu as construit dans ce livre. Les noms changent, les idées non. Cette page est le pont.

## Le même cerveau, deux fois

Le cerveau des chiffres, 784 → 128 → 64 → 10, 5 tours, des bouchées de 32, des pas de 0,001. D'abord avec smolbrain :

```python
import smolbrain as sb

sb.same_luck(0)
train = sb.datasets.digits()
test = sb.datasets.digits(test_set=True)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128, 64)
bro.answers(sb.one_of(10))
bro.be_wrong_less(train, times=5, bite_size=32, step=0.001)
bro.prove_it(test)
bro.keep("digits")
```

```
brain "digits" looks at 28 x 28 images (from the digits data)
round 1/5  wrong by 0.2409
round 2/5  wrong by 0.1016
round 3/5  wrong by 0.0715
round 4/5  wrong by 0.0545
round 5/5  wrong by 0.0441
right 9,778 times out of 10,000: 97.8%
(always answering 1 would be right 11.3% of the time)
kept brain "digits" in digits.smol: 109,386 numbers, 429.2 KB.
```

Puis avec PyTorch (`pip install torch torchvision`) :

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

to_numbers = transforms.ToTensor()  # pixels from 0-255 to 0-1
train = datasets.MNIST("data", train=True, download=True, transform=to_numbers)
test = datasets.MNIST("data", train=False, download=True, transform=to_numbers)
train_bites = DataLoader(train, batch_size=32, shuffle=True)
test_bites = DataLoader(test, batch_size=1000)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10),
).to(device)
judge = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    model.train()
    total = 0.0
    for images, answers in train_bites:
        images, answers = images.to(device), answers.to(device)
        loss = judge(model(images), answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
    print(f"round {epoch + 1}/5  wrong by {total / len(train):.4f}")

model.eval()
right = 0
with torch.no_grad():
    for images, answers in test_bites:
        guesses = model(images.to(device)).argmax(dim=1)
        right += (guesses == answers.to(device)).sum().item()
print(f"{right / len(test):.2%} right")

torch.save(model.state_dict(), "digits.pt")
```

```
round 1/5  wrong by 0.2993
round 2/5  wrong by 0.1233
round 3/5  wrong by 0.0832
round 4/5  wrong by 0.0624
round 5/5  wrong by 0.0493
97.49% right
```

Même cerveau, même résultat (le hasard diffère, donc les derniers chiffres aussi). Trois fois plus de lignes : avec PyTorch, **c'est toi qui écris la boucle**. Tout ce que `be_wrong_less` faisait pour toi est là, à découvert, et tu connais déjà chaque pièce :

| Dans le code PyTorch | Ce que c'est | Où tu l'as construit |
|---|---|---|
| `DataLoader(train, batch_size=32, shuffle=True)` | des bouchées mélangées | chapitres 3 et 5 |
| `nn.Linear(784, 128), nn.ReLU()` | 128 neurones, puis `ignore_negatives` | chapitre 2 |
| `nn.CrossEntropyLoss()` | le juge, choisi pour toi par `one_of` | chapitres 3 et 4 |
| `torch.optim.Adam(..., lr=0.001)` | le pas malin, `step=0.001` | chapitre 3 |
| `model(images)` | réfléchir, le passage avant | chapitre 4 |
| `optimizer.zero_grad()` | `forget_blame()` | chapitre 1 |
| `loss.backward()` | `find_who_to_blame()` | chapitre 1 |
| `optimizer.step()` | un pas contre le blâme | chapitre 3 |
| `model.train()` / `model.eval()` | `forget_on_purpose` seulement en apprenant | chapitres 4 et 6 |
| `torch.no_grad()` | `no_blame()` : deviner ne garde pas de blâme | chapitre 1 |
| `.argmax(dim=1)` | `guess` : le plus grand score gagne | chapitre 4 |
| `.to(device)` | `sb.run_on("gpu")` | chapitre 14 |
| `torch.save(model.state_dict(), ...)` | `bro.keep(...)` | chapitre 7 |

## Le dictionnaire

Les noms que tu connais, et les leurs. La plupart étaient déjà les « noms sérieux » en haut de chaque chapitre.

| smolbrain | PyTorch |
|---|---|
| `sb.numbers(...)` (`sb.nombres`) | `torch.tensor(...)` |
| `blame_me=True` | `requires_grad=True` |
| `x.blame` | `x.grad` |
| `x.find_who_to_blame()` | `x.backward()` |
| `sb.Brain(...)` + `thinks_with(...)` | `nn.Sequential(...)`, ou ton propre `nn.Module` |
| `sb.neurons(128)` | `nn.Linear(entrées, 128)` (il veut les entrées) |
| `sb.pattern_finder(32, size=3)` | `nn.Conv2d(couleurs, 32, kernel_size=3)` |
| `sb.shrink(2)` | `nn.MaxPool2d(2)` |
| `sb.flatten()` | `nn.Flatten()` |
| `sb.word_to_numbers(64)` | `nn.Embedding(morceaux, 64)` |
| `sb.remembers_order(64)` | `nn.GRU(entrées, 64)` |
| `sb.pay_attention(heads=4)` | `nn.MultiheadAttention(taille, 4)` |
| `sb.keep_it_steady()` | `nn.LayerNorm(taille)` (`nn.RMSNorm` avec `center=False`) |
| `bro.forget_on_purpose(0.2)` | `nn.Dropout(0.2)` |
| `sb.ignore_negatives`, `sb.squash01`, `sb.into_percentages` | `nn.ReLU`, `torch.sigmoid`, `torch.softmax` |
| `bro.answers(sb.one_of(10))` | `nn.Linear(..., 10)` + `nn.CrossEntropyLoss()` |
| `bro.answers(sb.yes_or_no())` | `nn.Linear(..., 1)` + `nn.BCEWithLogitsLoss()` |
| `bro.answers(sb.a_number())` | `nn.Linear(..., 1)` + `nn.MSELoss()` |
| `bro.learns_like("adam")` | `torch.optim.Adam(model.parameters())` |
| `bro.be_wrong_less(...)` | ta boucle (ou `Trainer.fit` dans PyTorch Lightning) |
| `bro.prove_it(test)` | ta boucle, en `model.eval()` et `torch.no_grad()` |
| `sb.same_luck(0)` | `torch.manual_seed(0)` |
| `bro.keep(...)` / `sb.open(...)` | `torch.save(model.state_dict(), ...)` / `model.load_state_dict(torch.load(...))` |
| `sb.run_on("gpu")` | `model.to("cuda")`, et pareil pour chaque bouchée |
| `sb.summon("smollm2-135m")` | `AutoModelForCausalLM.from_pretrained(...)` (Hugging Face) |
| `blabber.learn_a_bit_more(...)` | LoRA avec la librairie `peft` |
| `bro.squeeze(8)` / `bro.squeeze(4)` | `torch.ao.quantization`, ou `bitsandbytes` pour les modèles de langage |

## Les pièges du changement

Ce que smolbrain faisait pour toi, et que PyTorch te laisse. Chacun a déjà piégé quelqu'un.

- **Le juge veut les scores bruts.** `nn.CrossEntropyLoss` fait `into_percentages` lui-même. Ne mets pas de softmax à la fin du modèle : il serait appliqué deux fois, et l'apprentissage ralentit.
- **Le blâme s'additionne.** Comme au chapitre 1, `backward()` ajoute au blâme déjà là. Oublie `optimizer.zero_grad()`, et chaque pas porte le blâme de tous les pas d'avant.
- **`model.train()` et `model.eval()`.** Le dropout et certaines normalisations ne font pas la même chose en apprenant et en testant. smolbrain bascule tout seul ; PyTorch bascule quand tu le dis.
- **`torch.no_grad()` pour deviner.** Sans lui, PyTorch garde tout ce qu'il faut pour blâmer, pour rien : plus de mémoire, plus de temps.
- **Les images sont dans l'autre sens.** PyTorch veut (exemples, couleurs, hauteur, largeur) ; smolbrain (exemples, hauteur, largeur, cartes). `x.permute(0, 3, 1, 2)` passe de l'un à l'autre.
- **Les tables aussi.** `nn.Linear` range ses poids en (neurones, entrées) ; smolbrain en (entrées, neurones). Retourne-les pour déménager un cerveau (section suivante).
- **Un seul endroit pour tout.** Le modèle et chaque bouchée doivent être sur le même appareil : `.to(device)` sur les deux, sinon PyTorch s'arrête. La règle de smolbrain était la même (chapitre 14), tu la disais juste une fois.
- **Pas de pas choisi pour toi.** PyTorch n'a pas de learning rate par défaut : `lr=0.001` pour Adam est un bon début.

## Emmener ton cerveau

Un cerveau appris avec smolbrain peut déménager dans PyTorch : ses nombres ne sont que des tables. Ici, le `digits.smol` d'au-dessus (`pip install smolbrain torch torchvision`) :

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import smolbrain as sb

bro = sb.open("digits.smol")
learned = [layer for layer in bro.layers if hasattr(layer, "weights")] + [bro.answer_layer]

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
linears = [m for m in model if isinstance(m, nn.Linear)]
with torch.no_grad():
    for linear, layer in zip(linears, learned):
        # smolbrain keeps (inputs, neurons), PyTorch (neurons, inputs): flip it
        linear.weight.copy_(torch.tensor(layer.weights.tolist()).T)
        linear.bias.copy_(torch.tensor(layer.biases.tolist()))

test = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
right = 0
with torch.no_grad():
    for images, answers in DataLoader(test, batch_size=1000):
        right += (model(images).argmax(dim=1) == answers).sum().item()
print(f"{right / len(test):.2%} right")
torch.save(model.state_dict(), "digits.pt")
```

```
97.78% right
```

9 778 sur 10 000 : exactement ce que disait smolbrain. Mêmes nombres, mêmes réponses, une autre librairie.

## Les modèles de langage : Hugging Face

Pour les modèles de langage, on utilise en général PyTorch à travers `transformers`, de Hugging Face (`pip install transformers`). `sb.summon("smollm2-135m")` télécharge exactement les fichiers qu'il utilise :

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
chopper = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

pieces = chopper("Once upon a time, in a small village,", return_tensors="pt")
out = model.generate(**pieces, max_new_tokens=40, do_sample=False)
print(chopper.decode(out[0], skip_special_tokens=True))
```

```
Once upon a time, in a small village, there lived a wise old man named Thorne. Thorne was a master of the arcane arts, and he had spent his life studying the ancient lore of the universe. He was known for his
```

`bro.make_stuff_up("Once upon a time, in a small village,", weirdness=0, max_pieces=40)` écrit exactement les mêmes 40 morceaux. Pas par hasard : smolbrain calcule ce que calcule `transformers`. Les scores de chaque morceau diffèrent de moins de 0,0001 ([les mesures](https://github.com/JonGaius/smolbrain/tree/main/benchmarks)).

Le reste aussi a son équivalent : `weirdness` est la `temperature` (avec `do_sample=True`), le découpeur est le tokenizer, `learn_a_bit_more` est LoRA avec la librairie `peft`, `squeeze(4)` est le chargement en 4 bits avec `bitsandbytes` (sur une carte NVIDIA).

## Et ensuite

- **PyTorch, [Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)** (en anglais). Tenseurs, données, modèles, la boucle, sauvegarder : le même ordre que ce livre, avec les vrais noms.
- **Hugging Face, [le cours sur les LLM](https://huggingface.co/learn/llm-course/fr)**. Tokenizers, `transformers`, apprendre encore un peu à un modèle, le partager.
- **[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)**, si `be_wrong_less` te manque : `Trainer.fit` écrit la boucle pour toi, sur autant de cartes que tu veux.

Et garde ce livre ouvert à côté. Quand quelque chose dans PyTorch ressemble à de la magie, ça n'en est pas : retrouve le chapitre où tu l'as construit.

## Récap

- smolbrain sert à apprendre. Pour un projet sérieux, prends PyTorch : plus rapide, plus grand, entretenu par beaucoup.
- Tu ne perds rien : PyTorch fait ce que tu as construit. Les noms changent, et **la boucle, c'est toi qui l'écris** : `zero_grad`, `backward`, `step`.
- Attention aux pièges : des scores bruts pour le juge, `zero_grad`, `train`/`eval`, `no_grad`, les images et les tables dans l'autre sens, un seul appareil pour tout.
- Un cerveau smolbrain déménage dans PyTorch en copiant ses tables (retournées), et garde exactement son score.
- Pour les modèles de langage, `transformers` de Hugging Face : mêmes fichiers, mêmes nombres, mêmes mots.
