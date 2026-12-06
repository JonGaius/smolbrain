# 13. In French

**Serious names:** internationalization (a French API).

smolbrain has two dictionaries: one in English, and one in French, where `be_wrong_less` is `se_tromper_moins` and a brain is a `Cerveau`. Until now, the French one was a plan. In this chapter it becomes real: the whole library, in another language, without writing it twice.

It's also a chapter about a trick that's useful far beyond French: how to give a library a second set of names, so that both always do exactly the same thing. And at the end, our bard from chapter 11 gets a French cousin, who learned from Molière.

**You will learn:**

- how to use smolbrain in French, and mix it with English;
- how a **translation layer** works: one table of names, and a few small machines;
- how errors and warnings get French names, and why their sentences don't (yet);
- how a brain learns to write Molière, accents included.

## The same brain, in French

One line changes: the import.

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

The flowers of chapter 5. `meme_chance` is `same_luck`, `diviser` is `split`, `reflechit_avec` is `thinks_with`, `se_tromper_moins(fois=100)` is `be_wrong_less(times=100)`. Not only the names of functions: their **settings** too (`fois`, `silencieux`, `garder_pour_plus_tard`). And `bro` stays `bro`: it's a name, not a word.

There are no accents in the names: `reflechit_avec`, not `réfléchit_avec`. Python accepts accents, but most keyboards make them a chore to type.

What it prints is still in English: the score is a result, written the same way in both languages. Errors and warnings, though, speak French. We'll come back to that.

## Mixing

French and English are the same library, so they mix:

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

A `Cerveau` is a `Brain`. And a `Brain`, opened with the English `open`, counts as a `Cerveau`, and answers to `prouve_le`. A colleague can write the English half of a project, you the French half, and the brains go from one to the other. The `.smol` file doesn't know which language made it.

## How it works

The easy way would be to copy the library and translate every line. Then every change would have to be made twice, and one day the two would disagree. smolbrain does the opposite: the French layer **never computes anything**. It only translates names, then calls the English code.

It starts with a table, [`fr/names.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/names.py): the French dictionary, as code. One line per name:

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

Then three small machines use it.

**1. A wrapper for each function.** `sb.se_tromper_moins` is a new function, made from `be_wrong_less`, that translates the settings it gets, then calls the English one:

```python
def en_francais(function, name):
    def french(*args, **settings):
        english = settings_in_english(name, settings)   # fois=3 -> times=3
        return function(*args, **english)
    return french
```

That's the idea (the real one, a few lines longer, also translates errors). Some values are words too: `sb.Bavard(taille="minuscule")` is `Blabber(size="tiny")`.

Not every function gets a wrapper. Activations and judges are **given** to other functions (`puis=sb.ecraser01`), and kept in files by their name: `sb.ecraser01` is `squash01` itself, untouched.

**2. French methods on English classes.** `bro.se_tromper_moins` must work on every brain, including those made by English code (`smolbrain.open`, `sb.invoquer`). So when you `import smolbrain.fr`, each English class gets its French methods: `Brain.se_tromper_moins` calls `self.be_wrong_less`, with French settings. Python allows adding methods to a class after it's made. It's usually a bad idea; here, it's the point, and the tests check that no French name ever hides an English one.

**3. Twin classes.** `sb.Cerveau` is a small class made from `Brain`, whose only job is to translate the settings of `Cerveau(...)`. A special `isinstance` makes every `Brain` count as a `Cerveau`. For your own layers, `sb.Couche` asks for a `reflechir(self, x)` method, and calls it when the brain asks for `think`.

Everything else (the brain, the learning, the files) is the same code, in English, whatever language you call it in.

## Errors and warnings

Errors that teach are the hardest part to translate: they're sentences, more than four hundred of them, written all over the code. Under `smolbrain.fr`, they come out in French, names included:

```python
vide = sb.Cerveau("vide")
vide.se_tromper_moins(fois=3)
```

```
smolbrain.fr.errors.ErreurPasDeDonnees: se_tromper_moins... avec quoi ? le cerveau n'a pas de données.
  essaie : bro.voila_des_trucs(data) d'abord, ou bro.se_tromper_moins(inputs, answers)
```

The error is `NoDataError`'s French twin, `ErreurPasDeDonnees`. Its sentence is French, and its advice says `voila_des_trucs`, not `here_is_stuff`. Two steps, when an error leaves the French layer: the sentences first, from a catalog (more on it below), then the names: every English name followed by `(`, `=` or `...` is replaced by its French twin.

`ErreurPasDeDonnees` inherits from `NoDataError`, which inherits from Python's `RuntimeError`: `except NoDataError` and `except RuntimeError` catch it too. Code that knows nothing about French keeps working.

Warnings get the same treatment. A brain with twice as many neurons, on the same flowers:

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
fleurs.py:34: AlerteParCoeur: 96.7% de bonnes réponses sur ce dont il a appris, 83.3% sur de nouveaux exemples : il a appris par cœur au lieu de comprendre.
  essaie : plus d'exemples d'abord. puis oublier_expres(0.2), ou un plus petit cerveau
  gros.prouve_le(plus_tard)
```

`MemorizedItWarning` became `AlerteParCoeur`, in French, and its advice says `oublier_expres(0.2)`. It points at your own line, not at smolbrain's inside. The score above it stays English: it's a result, not a message.

### The catalog

The English code writes its sentences as f-strings: `f'brain "{self.name}" looks at {self.input}'`. By the time the error reaches the French layer, it's plain text, `brain "bob" looks at 4 columns`, and the holes are gone. So the catalog ([`fr/messages.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/messages.py)) keeps each sentence as written in the code, with its French twin:

```python
'brain "{self.name}" looks at {self.input}, but got examples of shape {example}.':
    'le cerveau "{self.name}" regarde {self.input}, mais a reçu des exemples de forme {example}.',
```

Each English sentence becomes a pattern: the text as it is, and "anything" for each hole. When it matches, the French sentence is written with the same holes filled. What fills a hole is translated too, when it's words: "one of 3 choices" becomes "un choix parmi 3". A sentence the catalog doesn't know stays English, and nothing breaks.

The hard part isn't translating once: it's staying true when the English changes. A test reads smolbrain's own code (Python's `ast`, which sees the f-strings as written), lists every sentence of every error and warning, and fails if one is missing from the catalog. Change an English message and forget the French one: the tests say so, with the file and the line.

## Molière

Shakespeare has a French cousin in `sb.datasets` (also in English: the name is the same):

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

23 plays, from *Le Médecin volant* to *Tartuffe*, by way of *Le Misanthrope* and *Dom Juan*. They come from the first three volumes of his complete works, printed in 1888, on Project Gutenberg. The volumes also hold the editor's introductions and hundreds of notes; smolbrain keeps only the plays (from each list of characters to its "FIN"), and removes the notes. The spelling is the 17th century's: "auroit" for "aurait".

A bit more text than Shakespeare, with more letters:

```python
lettres = sb.fabriquer_un_decoupeur(moliere)
print(lettres)
print(lettres.morceaux[60:])
```

```
chopper(97 pieces, letters only)
['m', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'x', 'y', 'z', '{', '}', '«', 'º', '»', 'Ç', 'È', 'É', 'Ê', 'Ï', 'à', 'â', 'æ', 'ç', 'è', 'é', 'ê', 'ë', 'î', 'ï', 'ô', 'ù', 'û', 'œ']
```

97 pieces instead of 66: French needs `é`, `è`, `à`, `ç`, `œ`... and the quotes `«` `»`. The `{` `}` come from the lists of characters, where a brace groups two roles played by one actor.

A `Bavard` is a `Blabber`, exactly the same as the bard:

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

96 pieces this time: one rare character of the whole text is only in the last 10%, kept for later. Three rounds took 9 minutes here, while my computer was also busy with other work: more text than Shakespeare, and 96 scores to give for each piece instead of 66.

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

It found the shape of the plays: a NAME in capitals with a full stop, an empty line, the speech. Stage directions after a comma (`PIERLYCAS, bien à permu`), and scenes: `SCÈNE ALÉISETTE`. French words, `c'est`, `autre`, `ce qui`, and accents in the right places: `à` alone, `é` inside words. "-oit" endings (`prétoit`), like the spelling of 1888. It doesn't mean anything, in the same way as the bard.

What does it expect next?

```python
print(barde.a_quel_point_sur("Que diable allait-il faire dans cette gal"))
print(barde.a_quel_point_sur("Je vous assure que vous vous tromp"))
```

```
19.3% a, 14.9% e, 14.6% i, 11.0% ., 6.3% ,
28.3% e, 13.4% a, 10.8% r, 9.1% o, 7.5% l
```

"vous vous tromp": `e` first, which makes "trompez". "dans cette gal": the famous line ends with "galère", but `è` isn't in its first five. Exercise 1 explains why.

The weirdness works as in chapter 11. With 0.6, and 300 pieces:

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

Then it wrote nothing but spaces until its 300 pieces were used up (not shown). The verse in Molière is indented by two spaces; after a few, a careful brain (weirdness 0.6) finds that the likeliest piece after a space is... another space. It's the loop of chapter 11 at weirdness 0, in another shape.

::: tip Coming from PyTorch, Keras or Hugging Face?
No other deep learning library has a French layer, but the trick is common in Python: `functools.wraps` to build a function from another one, keyword arguments renamed on the fly, methods added to a class from outside (*monkey patching*), and a metaclass with `__instancecheck__` so that `isinstance` sees two classes as one. The English serious names (`train`, `fit`, `predict`) keep working under `smolbrain.fr`: they're English names, and English names always work.
:::

## Under the hood

- [`fr/names.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/names.py): the tables, and nothing else. The tests check that every French name points to an English one that exists, and that every setting of every function has a French name.
- [`fr/translation.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/translation.py): the three machines. A warning raised during learning is held until the call ends, then raised again under its French name. So under `smolbrain.fr`, a warning appears at the end of `se_tromper_moins`, not in the middle.
- [`fr/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/__init__.py): `Cerveau`, `Bavard`, `Couche`, and the English names as a fallback (a module-level `__getattr__`: `sb.Brain` works under `smolbrain.fr`).
- [`fr/errors.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/errors.py): the French twins, each one inheriting from its English error.
- [`fr/messages.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/fr/messages.py): the catalog, one sentence per line, and the few lines that turn it into patterns. [`tests/unit/fr/test_messages.py`](https://github.com/JonGaius/smolbrain/blob/main/tests/unit/fr/test_messages.py) reads the code to check it's complete.
- [`data/datasets/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/datasets/__init__.py): `moliere()`, and the 20 lines that keep only the plays.

## Try it

**1.** "Que diable allait-il faire dans cette galère?" is Molière's most famous line. Why doesn't the bard expect `è` after "gal"? Count "galère" and "galant" in the text.

::: details Answer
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

The famous line is in *Les Fourberies de Scapin*, in a later volume: "galère" appears only once in these three. "galant" (gallant, a suitor) appears 70 times. Of the 154 "gal", more than half go on with an `a`: the bard learned exactly that. `è` is 10th, at 3.4%.

A brain knows what it read, not what's famous. Learning from the right text matters as much as learning well.
:::

**2.** What happens if you give the same setting twice, once in each language: `barde.se_tromper_moins(fois=1, times=2)`?

::: details Answer
```
smolbrain.fr.errors.ErreurMauvaiseChose: se_tromper_moins() a reçu le même réglage deux fois : fois= et times=.
  essaie : donne-le une seule fois, dans la langue que tu veux.
```

Both become `times=`. Rather than choose for you, smolbrain stops. A function that silently ignored one of them would be the worst kind of bug: everything runs, and the brain learns 1 round instead of 2, or the other way around.
:::

**3.** Give `se_tromper_moins` a name of your own: `apprendre`. Make it work on every brain, including those from `smolbrain.open`.

::: details Answer
```python
sb.Cerveau.apprendre = sb.Cerveau.se_tromper_moins
print(hasattr(sb.Cerveau("x"), "apprendre"), hasattr(barde, "apprendre"))
```

```
True False
```

On `Cerveau`, it works for `Cerveau` only: `barde` is a `Blabber`, and a brain from `smolbrain.open` a `Brain`. Neither is really a `Cerveau` (they only count as one for `isinstance`). Put it where the English method lives, and every brain gets it:

```python
sb.Brain.apprendre = sb.Brain.se_tromper_moins
```

That's exactly what `smolbrain.fr` does for each French method.
:::

## Recap

- `import smolbrain.fr as sb`: every name of the dictionary that exists in English works in French, settings included (`fois=3`, `taille="minuscule"`). No accents in names.
- French and English mix: same objects, same files. A `Brain` counts as a `Cerveau`.
- The French layer never computes anything: a table of names (`fr/names.py`), wrappers that translate settings, French methods added to the English classes, twin classes.
- Errors and warnings come out as their French twins (`ErreurPasDeDonnees`, `AlerteParCoeur`), in French: a catalog of sentences with holes, then the names. A test reading the code keeps the catalog complete. Results (scores, answers) stay English.
- `sb.datasets.moliere()`: 23 plays, 1.4 million characters. A bard learns French, accents and 17th century spelling, from letters alone.

**Next:** everything so far runs on NumPy, and chapter 12 showed its limit: a brain squeezed to 4 bits took 14 seconds for one sentence. In chapter 14, smolbrain writes its first lines of C, for the slowest parts, and checks they give the same answers.
