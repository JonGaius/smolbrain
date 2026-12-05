# 17. Inventer

*Un chapitre bonus : d'autres sortes de cerveaux.*

**Noms sérieux :** **réseau antagoniste génératif (GAN)**, **modèle de diffusion** (DDPM), modèles génératifs.

À la fin du chapitre 15, un cerveau a rêvé des chiffres que personne n'avait dessinés. C'étaient des chiffres, mais flous : le rêveur était jugé pixel par pixel, et quand il ne savait pas si un trait passait ici ou un peu à gauche, la réponse la plus sûre était un peu des deux. Une tache grise n'est jamais très fausse.

Les images que font les cerveaux aujourd'hui ne sont pas floues. Deux idées les ont amenées là, et ce chapitre essaie les deux sur nos chiffres :

- un **faussaire** qui apprend à tromper un **détective**, qui apprend à ne pas se faire avoir. Personne ne juge le faussaire pixel par pixel : seulement « est-ce qu'il a trompé le détective ? » ;
- un **nettoyeur** qui apprend à enlever du bruit d'une image, un peu à la fois. Puis on lui donne du bruit pur, et on le laisse nettoyer.

**Tu vas apprendre :**

- comment deux cerveaux peuvent apprendre l'un contre l'autre (un **GAN**), et pourquoi c'est dur de les garder à égalité ;
- comment un cerveau apprend à enlever du bruit, puis invente en nettoyant du bruit qui n'a jamais été une image (un **modèle de diffusion**) ;
- pourquoi la deuxième idée est derrière la plupart des images générées d'aujourd'hui.

## Un faussaire et un détective

```python
import smolbrain as sb

digits = sb.datasets.digits().pick(range(10000))

sb.same_luck(0)
forger = sb.Brain("forger")
forger.thinks_with(256, 512)
detective = sb.Brain("detective")
detective.thinks_with(sb.flatten(), 256)
detective.forget_on_purpose(0.3)

duel = sb.forger_and_detective(forger, detective)
duel.be_wrong_less(digits, times=30)
```

```
round  1/30  detective wrong by 0.4554, forger wrong by 1.8517
round  3/30  detective wrong by 0.4305, forger wrong by 1.7337
round  6/30  detective wrong by 0.4325, forger wrong by 1.3072
round  9/30  detective wrong by 0.4263, forger wrong by 1.6854
round 12/30  detective wrong by 0.4701, forger wrong by 1.5142
round 15/30  detective wrong by 0.5278, forger wrong by 1.3434
round 18/30  detective wrong by 0.5185, forger wrong by 1.3559
round 21/30  detective wrong by 0.5023, forger wrong by 1.4349
round 24/30  detective wrong by 0.5142, forger wrong by 1.4096
round 27/30  detective wrong by 0.5161, forger wrong by 1.3410
round 30/30  detective wrong by 0.5190, forger wrong by 1.3056
```

Deux cerveaux ordinaires. On ne leur a donné que leurs couches de réflexion : `sb.forger_and_detective` (en français `sb.faussaire_et_detective`) leur donne le reste.

- Le **faussaire** regarde 16 nombres au hasard (`ideas=16`, en français `idees=16`), et répond une image de 28 x 28 pixels, entre 0 et 1, comme les chiffres.
- Le **détective** regarde une image et répond oui ou non, comme au chapitre 4 : est-ce un vrai chiffre ?

Puis ils jouent chacun leur tour, pour chaque bouchée de 64 vrais chiffres :

1. le faussaire dessine 64 faux. Le détective regarde les vrais et les faux, et apprend à dire « vrai » pour les premiers, « faux » pour les autres ;
2. le faussaire dessine 64 nouveaux faux, et apprend à faire dire « vrai » au détective. Son blâme repasse *à travers* le détective : le détective lui dit exactement quels pixels ont trahi un faux. Le détective n'apprend pas pendant ce tour : il ne fait qu'expliquer.

C'est tout. Personne ne montre jamais un chiffre au faussaire. Il sait seulement ce qui l'a fait prendre.

Après 30 tours (environ 10 minutes ici), ses rêves :

```python
sb.same_luck(1)
sb.peek(duel.dream(8), 8)
```

```
dreams: 8 examples of 28 x 28 images, answers one of: dream


                                          :::.
             .::*%%%-.                 . ..:%@@@@:*                 ::+%+*.:-                                  .-.
           :..%.#%#@*                .   :-#%@@@@@%               .#@@@@@%..+-*.:                     .%@%#+...:@@*.
          :%=   *==.                    . -%-- .+@-               +@@@@@@ - +-+%==                   .@@@@:-.-+#*.#
         .@@.  *%@*.                       .   .@@                 .=%%   :  =%@@                   #%*.    *%@=.   :
       .%@@=. :@@@+.:                          @@=                . .-    -:- .@%.-                .#@.    *%*%
       :@@@%@@@@@-@%#                   ..@@@#@@+:.                     @@@@**%@@@.                #.*..#*@%@+::.
        :@@@@@@+ .=%#                  +*@@@@@=**%%:                  .-@@@%+-:@@@-                .  -*#@@@+   -
         .#*:#:  . =.                   @@@@=  +@=#.  . .               :.    =@@@ .                     ...    .
          .+@# : *-.                   .#@@%  @%@@@==                        #.@@@%%+=                      : :*- :
         ==@@@=                           .=++*-  *                       :.%%@@@@@@-.              - ..-#%@%#::*
         -..                                 ..                             #%@@@@-:                  ::.:=+-.
                                                                                .
          -> dream                       -> dream                       -> dream                       -> dream



                :. .                           =%##                        @%%+ .%-                    *@@@@@#  :.
           .*@@@@@%#.                     :. *:@@@@@                    +%@@@@%%#@@*@-.              :%@@@@@@@@@@@#
      .  *%@@@@@@@@+                     +%%. -@@@#                   .**%%@@%.:-:%%--                =@%-.@   @@@@
     . -..-=%=* +@#  -.                  .    #@@@=                  .%% .#+%#.= .-:#+.              ..  :.   +*@@
      ..:  :     .+.#:                 :      @@@=                  :-@  .%%%:  .  .                     =%%. #@  .
     . :.  .:  .:+@-*..                =. -@%@@@@.                 .+:   *%@.. .#:  :                   @@@%% .*=
           := :%#%#*.                    *@@@@@@                   *:.    .   ..=%..                 .  *@:@*   @*.
     .  : .   :@%@.:                     -.#@:..                  =:#.        =**@:-             : -. .    .    @.@
       : -  :+@@.-                        -#: .                   :-#@*    .#@+@@%.:             .#@@@.    .@:%@@@@+
          .#@@@#                      @.%@@@@                     :%*%+*%@@@@@%@%%               .%#@%@@@@@@@@@@@%
           :%%-:                      .%%@::                          ...:%%%-                       +..* =@:
            .=                          .
          -> dream                       -> dream                       -> dream                       -> dream
```

Certains pourraient passer pour des chiffres : un 8, un 9, un 7, un 2 ou un 3. D'autres ne sont encore rien, et on peut discuter de chacun. Pas terrible, mais regarde les traits : ils sont nets. Pas de taches grises. Le détective se moque de savoir si les pixels sont proches *d'un* chiffre : une tache a l'air fausse, alors le faussaire a appris à ne pas en faire.

Ce genre de paire est un **réseau antagoniste génératif** (*generative adversarial network*, GAN) : le faussaire est le *générateur*, le détective le *discriminateur*. De 2014 à environ 2021, les GAN faisaient les visages, les chambres et les chats les plus convaincants.

## Qui gagne ?

Les deux nombres « wrong by » sont la surprise du chapitre 3, pour chaque cerveau. À la fin, le détective se trompe de 0,52 et le faussaire de 1,31. Combien vaudraient-ils si le faussaire avait complètement gagné, avec des faux que le détective ne peut pas distinguer des vrais chiffres ?

Alors le mieux que puisse faire le détective, c'est de dire 50 % pour chaque image. Sa surprise est la même pour les vrais et les faux : ln 2, environ **0,69**. Et le faussaire, qui le trompe une fois sur deux, aussi 0,69. Donc : 0,52 pour le détective, moins que 0,69, veut dire qu'il les distingue encore un peu mieux qu'une pièce. Et 1,31 pour le faussaire veut dire qu'il ne le trompe pas encore une fois sur deux.

Dans l'autre sens : le détective peut-il gagner complètement ? Il apprend à dire « vrai » à **90 %** pour les vrais chiffres, jamais 100 % : smolbrain le règle comme ça (`SURE = 0.9` dans `brain/duel.py`). Un détective trop sûr de lui dit 0 % pour chaque faux, et alors son blâme ne dit rien au faussaire : le faussaire ne sait pas dans quelle direction aller. Donc la surprise du détective ne peut pas descendre en dessous d'environ 0,16, son meilleur score quand il gagne à chaque fois.

On l'a vu arriver. Avec des pas 5 fois plus grands (`step=0.001`), sur 5 000 chiffres, le détective était à 0,17 après 6 tours et a fini à 0,164 ; le faussaire a fini à 10,3, et ses 8 rêves étaient exactement la même tache, 8 fois. Quand le faussaire trouve une image qui trompe un peu le détective, il peut ne dessiner plus que celle-là : rien ne lui dit de varier. Ça s'appelle l'**effondrement des modes** (*mode collapse*), et c'est pour ça que les GAN ont la réputation d'être durs à entraîner : deux cerveaux à garder à égalité, et rien pour dire si ça s'est bien passé, à part regarder les images.

## Un cerveau qui nettoie le bruit

La deuxième idée est un seul cerveau, jugé pixel par pixel comme celui du chapitre 15, mais avec une meilleure question.

Prends un chiffre et ajoute un peu de bruit : des nombres au hasard sur chaque pixel. Puis un peu plus. Après 100 étapes, il ne reste rien du chiffre : c'est du bruit pur. Le nettoyeur apprend à le défaire : il regarde un chiffre bruité, et répond le chiffre propre.

```python
sb.same_luck(0)
cleaner = sb.Brain("cleaner")
cleaner.thinks_with(sb.flatten(), 512, 512)
cleaner.answers(sb.less_noise())
cleaner.be_wrong_less(digits, times=10)
cleaner.show_me_inside()
```

```
brain "cleaner" looks at 28 x 28 images (from the digits data)
round  1/10  wrong by 0.0626
round  2/10  wrong by 0.0554
round  3/10  wrong by 0.0548
round  4/10  wrong by 0.0556
round  5/10  wrong by 0.0560
round  6/10  wrong by 0.0547
round  7/10  wrong by 0.0545
round  8/10  wrong by 0.0545
round  9/10  wrong by 0.0545
round 10/10  wrong by 0.0542
brain "cleaner": looks at 28 x 28 images, answers less noise: the clean version of what it looks at

     layer                                            gives    numbers
  1  flatten()                                        812            0
  2  neurons(512, inputs=812, then=ignore_negatives)  512      416,256
  3  neurons(512, inputs=512, then=ignore_negatives)  512      262,656
  4  copy(28 x 28)                                    28 x 28  402,192

  1,081,104 numbers to learn, 4.1 MB
  judged by squared_error, learns like smart_steps
```

`sb.less_noise()` (en français `sb.moins_de_bruit()`) est une réponse, comme `sb.itself()` : le cerveau répond l'exemple. Mais avant chaque réflexion, smolbrain ajoute du bruit à chaque exemple, une quantité au hasard parmi 100 niveaux, de presque rien à rien que du bruit. Le cerveau voit le chiffre bruité, et il est jugé sur le chiffre propre. Il apprend 10 000 chiffres, chacun avec une quantité de bruit différente à chaque tour.

Regarde la première couche : `flatten()` donne **812** nombres, pas 784. smolbrain ajoute une ligne de 28 pixels en bas de chaque chiffre bruité, tous égaux au niveau de bruit (0,5 pour le niveau 50). Le nettoyeur a besoin de savoir combien il y a de bruit : une tache grise peu bruitée doit rester une tache grise ; très bruitée, ça pourrait être n'importe quoi.

Il se trompe de 0,054 à la fin, et il n'a presque plus bougé après le tour 3. La plupart de ce qu'il voit est trop bruité pour être bien nettoyé : depuis du bruit presque pur, personne ne peut dire quel chiffre c'était. Sa meilleure réponse est alors un flou, une moyenne des chiffres qui pourraient être sous le bruit.

Alors comment un cerveau qui répond des flous invente-t-il des chiffres nets ?

## Rêver en nettoyant

```python
sb.same_luck(1)
sb.peek(cleaner.dream(4, every=25), 20)
```

```
dreams, step by step: 20 examples of 28 x 28 images, answers one of: 0 steps, 25 steps, 50 steps, 75 steps, 100 steps

*%@ @@##**+#.==#+++-#@@@%:%-   :*=@=@.=+@@-@-@%+++ %@# #@-+   @-+%*@=-@: +*#=#%#.#@@@-==%@   +*@:#@**@@+*@#%%#% =%@@:==*.
@%:=##%*+-@%=*@*:%*@@*=:@+.+   +@@%#@@+*.*@%@**+@@%@@*#%#@@   @@#:@%@@#*:*@**= .=@@%@*@@*@   *@*@*+ #:@*:*@=@:*%:*@@%@@+@
=@++##-#@ %#@ -@.+-#@*=*%#@+   +@%@+#-%@.= +@%@%==%%#%@%=@.   @@%%@:*%@=*@@%+-@:=@+ -#@@@@   @%*.@%##@@@@*=@+%@+=@@+@+*@@
@+#+@@ %:=#@#+#@%:=+-+-@@%+=   *:%%@@-@:@@#%=+--=-#+%%@#*@    #= @=%-@@@@:-@+.@@%@=@=@#%*@   %%@+%@=#+@%@@@@@@##@-+#%=@*=
*:%#.+#*-#**+%+=@=+*@@.#%*-#   @%:%- = *## @==*-+%@#@+#@@#%    @@@##@@+@@.-==*:@#@@@=%##+%   @ +@*-%@:% #+%**#:@-%++#@@@@
%@-@:*+= =.@+%+*-%@=:@@+#-@+   @@#%=-@+=+%#@:@+=*@@@@@.#%@:   @@@@@@#-*+@*%=%@%+*@@ %#.#@@   #+-@*-@##+*:@.+@**=* =@#@@@%
#@%*#%@:+@+.#@=#%@%@%=#@%@%%   @#**.@@##+.+%%%#@@:@%-#@#-%@   @@.#@%--=#+@#:#@*%#%@#=%@#%    *+#=#-+%@.%:**#*#@*@:*-@*#@.
=+=#**@%**@@@#@*@+ %:-@@%*@+   .#-@@:@:#+@+#@:*=%@@#::@*@@    +@@%*==-@*#*@#@+%*@#*@-=@@@:   #@=*:%@@:@@:-@#+@@#@.=+##+=@
%@@-+#@*@@@@@+@%@*+-#+*+=@*#   %=.%##@%:@+==*@=+@%-@@-#@%@@   %@+#@@@@# **@%:%@*#%-%@:+---   %*@@@*-+@#@++:#+=-@*-%%#%*#*
:@*%#@@@@@.%%@% @@ @@.@@%*=*   %=+-@%% %@@%#@#@*-@ =@@@@%:@   @%**=%@.@@@:@- @:*+@@@@=++@%   @#% *%@+#*@ %#-@*.@=@%-@@#:%
.@@@-+=@+@*@%%@**@=*%-@-+%+%   %%%@+% -@@:@#*@@@@%:-#*..#@.   %=@%:*-=++*::++.@@@%+*@@+@@    #@#:@@@=#@%%@@%-*#@.@ ++ +@#
-%%#@@+:.#-@@=@@-:@.:+@+@#+@   #%@ @ %=@. @--+@#**%#@:#+%#@   %*@*@@:@##*.@@@@ %@+ #=*=@@%   @@@@#*@@@-%@#+++%@@@#=@=:*%@
-:%*:%:# @ @@@:+%*+@@@-@. ::   @%%#@..*@* %%*+@*@@@@+-*@@@=   @#-=-@ @%@@# @@#@.@@#*@@-@%@   :@-.@+# #@@#%+@-@-%@:=@%#@*@
@@@+*-+#*%#@=:@@@#@+---#@@-%   #@:@@*@@++-%%@@.@@*@@@@-@*@-   @@@@%#=#+%*+@*-+=-=-:-*@:#:@   %=.@@==-@@@+:@##@-% @+=:@#@:
         -> 0 steps                     -> 0 steps                     -> 0 steps                     -> 0 steps

@+=@*+*@@#-@:@@@@=%.+%=@@@@%   @-%*%*%%+*+-% +#+=:%++@@@@*=   #+@*-*+**=@%%@@: : %@#@=@@:#   -#+%@@%%#%*=@%@@#*+=.@@@@@%.
**+=%=*-=@+-@=+#@=@@-=#@=@=@   :*-..:@@#%-=-*@@@-.@=%#*#@*@   ==+--@#--#:@@@#@+=@*#@#=@=@@    @+@#@:#=@*=-+=*-=.#@@#=:%@@
+#@@@*%#@@@@%@@@@@@@@*+#@*%*   @@#-. *@=@.=.##=%:--@@=@@ =+   ##=@@%+%@-@*@@@%*@#@@*@#:%=@   -:-@+%*#*@@%#%+@@:=- @-*@+@+
#+*%=@+@=%=:%=@@#=#=@-.@=@==   @:-@ %#+: +#@@@-@#-@*#@%#%@@   #*#:.@%@@ @%@@@@#@@.# *=*@*=   #=@*@@@@:%@%@@@#@#:@#@*==#*=
 @@#-#=@*#@#:-:%@ @*+: #*@=%   #*@@=*+++%%@%@*%-@##@++**++@   *+**@@%*+++#%@*+%@+@%@=--* =   @%@#=#@@@#%% .+@:@=@@%%#+%*@
@#%@ @@++++##=.# *@% *.@@* @   :.@*=@@##-=%=*#+%:*+@@ -=@@-   **@@@%%@@@+%+@=-@*+@.%+@ @@:   :%-:+@=@#.#+=@:-+= ++#-+=%@@
%#@@@#@@%**@+@@-@= @*@ -@= +   - @-%#=.#%++@@@+=+-@+@-#%@@=   -**+@@* %@.@@=@@=:-@---+ %@*   :#.# :@=#=*=-%+-%@@*@:*#-+*+
@@@*@=@@+@+@ %@@#-@+@@@=%#**   +#@.@++@%*:-@*-=@+*=-:-+#-@#   #%@=%*+@:*-=**-@*+#:%*@%%@@:   %@:=@@:@@@@#@+--**@%:@%@#+@
#%==:#@%#%+%@%+@%-@-*@:=*+-:   @@@*@@%@#.#@@*%## +@:@+:@  @   :@-@##%+*@@ @#@+ @*@@@.@@*:*   -*%@@##@@@+@-@@@@#@=*:#*+:=@
 =#%.@-.#.####@+@@@+=* .-*@    @++=%:-#@@##- @*@@%::#*###@*   :%@ +%=*@@.*#::% +@=% @@@@-+   #@.@:-@.-:*+@@@*@%%-- @#:@+@
*@@@@@*%@*@@@+@+@@@ @=*.@**-   @%@.=#=%%%%@=%+@*@#%-@--+:+%   #:#%-*@@@@-=@@#%%::@%@*%%+ @   +@+#@@@  *@@@:-@#+%*##*@+%+.
@++@%+@%%%=%=##@-+=#**@ #=:-   @%##@+-%@-=%%+=@@#=:*===@@@:   -**=@:+#@=@@@%%@@ @#@@=%-##:   @@#+#-@@@..@#*@.*@*@%#@@@ +%
#-#-%.*@++*@:@-@@#@@@%= +-#+   @@-++#-@ @+@@* @*@@*:*@@**%=   @#%#@@-@+.%=@%##:@=@-@=*+-#+   @# @#**@**@#@#.=#.@@:++%+@@:
+++:-#%=%@@@+-@*##@.@:%++#@:   *%=:%=@ #@%%:=@#%@ %@ .@::%+   #=@*@+#--+@%@@@=@.%:.:*@*@-%   =* @.* =+@%-*@#@+@#++@@*%@@%
        -> 25 steps                    -> 25 steps                    -> 25 steps                    -> 25 steps

@=#.# .@*@@#=+#+@*%-:+::#+=+   = ==#-= -@:%=+-.@- -= =@-# :   :#:+=-@**#*@@.@+ :@+= # -# -    -@-.@-+@ @#=+%%  **-+:#=++-
 @%#.-@*@%=:==#%#*+ =#++@@=+   . @ @-=--:+-+.+*@%*:#+#+==@@   %-==#@++*#=#=+@=@--=:*=--=+@   .@+%+*.#  *:-@= *@==+@@ .#+@
+%=@@*+%+@# =+#+:@-:%@%-%-#*   #%-*@ %@%@@+%#@=@@@*+@==@@+%    *==@-%+@+@**@%+=@@%@* #**+:   +--%% =#=:+#*:+:=+--=:.@@*@@
--*@@*%*+*+%.@+#@-:# @*#=*=%   @*+%@%:=-=*:+#%%+#.@%=@%@=:-    -@@+##@# @@@@@#%*+=@*@*# =*   #@*-**@:=+ =:@@-#=+%@+.+*#:+
:.@@@%%%=**@-*.#@-===@*@.%%*   --+@@*@+#+@#-**@-=*+*@*:@*+#   =*# #+**@@#@-#@.@*@@@@+@:---   @@+@@*#-+@-@. %==+@*=-*%*-@=
@+%+=.:#=:=%#@@+%*+-++:-::.*   #%+  @#@@*@ #*@=+@@@=%=@+%+:   +*@#@**@=#+*+@@@==@#@@ @+:+%   @@=%@*+*-@::@+%:@+=:@==.* *#
*%*-:%#+@*.@+@+%-=.+-*  @@:%   % -+@++ *@=+#@-@+#=-*#@*%%@    -=*%:##--****+=@*+-#-*#@=+ .   #@% #=@:#%*-#-%=-@%=%@=-%@:=
#-# #*++%+%@=#@@@%=-@ + @@+@   @=% @%:*+*@+@::#%@++.- +=*#:   .@% @   *@*=@@++%#+@%= +*@@+   @#@=%+-*%*%**:@++ @*++ @* @%
@-+%-#%%:@# @--@@@@ -%#@. ::   .@+=:+@*@-::@*@@@*%@@@: +=:%   -%%-#+%*@- **%*-=+ +*@@@@+*    @++% =.*@%#@.@-@@.@@ #-%--+*
**:+:#.+==@%@+@*%@.@=:@*@*%*     @==:.#+%:#-+#@%+*:+%+ .@@@   *:@@%:@-%@%=@-*:#@@@@ @+-@++   ==#+-+=###@ .%%=@#%: @@%@*@.
*+=*+#+ %*@++-@**@=+#=-+@%:%   %@*@-@:*#:@%*%=@#@#@***..: #   =-*= - +@@@=*:@=@*=+=@@%@#.+   @:*@ @ **@@@*@##%# @*::@ @:.
%%@=*-+%.@*=@=@=+%#+=.@+.+@*   %%+%++.#@ -@#-@=-*@:=* -*..-   *#%*+==@+++#@#*@@#@=*:= -+--   #@# +@+=@@.:=## #@=@@-+*-*
==+-=-  *@:=@@+===@* %@%*%%@   ##:@=+# @*@%-*-@+.@==**#+=#=   #-+#@=**#+ #@#=##%.-%:-+*@@@   #+*:*:=+.:@%:##%# @@=@@*@-
:=#  %-*+=-@+:@ #*= :%*@@+ #   *@@-@=% #*@@%*@#@#+@=%*@:%@@   +@@.@###: %+@@+.*@@@+#=:**:+   -@:@ =*@:@@#%#@:@:=* ++ +%-@
        -> 50 steps                    -> 50 steps                    -> 50 steps                    -> 50 steps

#:-+. .::= = : +..*  =:.+. =   #+:+.   @+-*=#..-*=  *-*   -   *-  :-%#=.-=-:==-.*:-   -:*    =--. - :+:#+=::+. -+=.=:.*-
+:.*  :=-*+  -:*%.+.=.=--=.%    =  + -:+.:: :- *:++-==+  -=   #-= :--..+ - -.. @-.. -== :-    -=+-+*- -=.:*-..%=#:-.+--==
=+:-:*===: =::*##+::=:- =%.#   =:+-=: *..=--.=@=-++  . *: .   . .=-++##= =:-@%-+*+%:= .* =   *+=::-. #: =:.*:+* # #: * *:
:=%.*+.+=:=*=#@@%+:: * .  -    *=@== := =: **+%%@+= -.% #::    =%=+ =#.+-@@@@%@@@#%-#.@..-   =...- : ::::=%+**@=*%@=*=+=.
-===- =.=* ==#@@@@:=+=.:+=-    *#-*.-+--+--#+%*@: :=::=***    #:+:*=:=*#+@ =%-.#*#%*=+:#:-   +=+-*::=-=+%+-=+**=@*++.-
::*-++:-:* :#@@@@@@=. - -  .    : : *--:-+:+#@@@+:#*..%  *-   : + %+.- :@%:--@%*#@#-+  -=:   * =+:=::=@++#% :.+@:%+.:.:+-
*=== *.*.. #=@%%@@+- ==+:.:*   -+=::--::#:@+@%=+=- *-+-*+-     . =.-: *:*#+*#%@%*-.%. :-.:   +=-%*:.+:%*-=-#-%-@#+**= +
: -- +++. -@:@@@@#-=+ -++-.    ::#:+-*-+--@+%=:-@=@.-+:-#-+    %+-= .-%@#+@=-@@#+@*-=-==::   +.=:**:-#*=**#@=--%-*  :+=+
  -:+.--#++@@@@@@%= :-*%:  -    =  :.=.-%@+#*+@%+:==:%+ #-+   %==*#= =.:%+*#:==* -.-:-:+=.    ===: --+* +=.=%#-#*: #: ..
- *= *: ..%+@%@@@@-=.+: #- -   . =-:=#=-#@%+%=#* +:%%+...+-   =.=+ -: *#@=::=-% @#:: +:+ #    :-  #+:-.= :-##=*  .-:*+:-=
# -...=.+:%%@#%@+= -*.+-=-#:   *- :++..=.+++%.*+@+ .:=+ +-*   +--= . #%@#=+##*@@*#*:=-=-+*   =+=: - +* .*%@= -#:- .=.++ -
 -=.= --   @@%%*+:+#-    -=     --+-:#:+.==#*@=@=: -: - :++   +=.=+.#%+%%#%#@#@@+=#: = -*    --+ - . *==@*#=%.#-@: =  = =
-#==:: *-++-*@-#- :-==-:*-#.   :... *==+#=#--. -*:*+==. ::    = ::@:-+*#.=#.%- % .+- +-++=   .+*+:.-=:++@-:---:#*+:::.-+:
--- #=..=.=+= +-=:+:::=#+% :   -=-+:*+ :+*.-: ::=. :*:=*=.#    +@-.=+#= . :**:+. -+.  =-+=   .* -.%++-:=*   -#-.-. -:+ +#
        -> 75 steps                    -> 75 steps                    -> 75 steps                    -> 75 steps



              %%@+                                                      -%@@@@@@@#.
        -:. =@@@@@#                    ....:=-::.                    .=%@@@@@@@@@@%:                         ...-%%=
         . -%@@@@@%                   -=::=#@=:-:.                   .:#%*-   +%@@*.                 =#@@@@@@@@@@@@%:
          *@@@@@@@#                  .::...--...  .                        -%@@@@:                -*@@@@@@@%#+#@@@@%
          -@@@@@@@.                   . ...   . .    .                  -@@@@@@@#-                +#@@@#--   -@@@@=
           *%@@@@@.                  .      ....     .                  .#@@@@%%%%                .%@##:    %@@@@.
          +@@@@@@.                         ...=.                        ..    .%@@.                        %@@@*
          +@@@@@#                          .::-                      .        #@@@.                       @@@%
          .@@@@@:                         ..:-.    .             .=+@@@%#:.=@@@@@+                       %@@#
          *@@@@#                          .::=-.                   *%@@@@@@@@@@*                       +%%%+
           =%#@                           .. ..                       :=++#.                         .%@@@#.
                                          .                                                          .%@@@:.
        -> 100 steps                   -> 100 steps                   -> 100 steps                   -> 100 steps
```

`bro.dream()` (en français `rever`) part du bruit pur, et le nettoie 100 fois, un niveau à la fois. `every=25` (`tous_les=25`) donne les images en chemin : chaque ligne montre les 4 mêmes rêves, après 0, 25, 50, 75 et 100 étapes.

À chaque étape, le nettoyeur devine le chiffre propre sous le bruit, une supposition floue. Mais smolbrain ne saute pas à cette supposition. Il déplace l'image **un tout petit peu** vers elle, en enlevant un niveau de bruit, et ajoute une plus petite pincée de bruit neuf. À l'étape suivante, l'image est un peu moins bruitée, donc la supposition suivante est un peu moins floue. Au début, tous les chiffres possibles le sont encore. À mesure que le bruit s'en va, il s'engage sur un seul : ici un 1, un fantôme de chiffre, un 3 et un 7.

Pendant 75 étapes, tout a encore l'air de bruit : la plus grande partie du bruit part dans les dernières étapes, parce que les premières décident des grandes formes, enfouies sous beaucoup de bruit.

Le nettoyeur invente un chiffre différent à chaque fois :

```python
sb.same_luck(2)
sb.peek(cleaner.dream(8), 8)
```

```
dreams: 8 examples of 28 x 28 images, answers one of: dream



         .+@@@@@@@@+                                                                                =##%@@@@@@@:
        +%@@@@@@@@@@+                   =.:**+=#*.                     .     .--                   #@@@@@@@@@@@#
       .:*#+.   *%@#.                 .-%@@%%%%%@*.                   ...  .=#%@=                 :%@@@#.   .%@@.
             =@@@@%                    =@@%.  =@@*                    .*=:.==#@%=                  :..      %@@*
          +@@@@@@@*.                  .#@%-:*#%@@.                   .-#%#*##%@%.                         :%@@@:
          .%@@@@%%%%                  .:##+#%@@@@                    .:#%%%#%%@%                        :@@@@%:
                 #@@:                    .:-=*@@+                       -:...@@+                     :+%@@@@*-.  ::%
                :@@@.                        *@@                            #@%                     -#@@@@#     .#@@:
     .#@@#+: :@@@@@#                         @@+                           .%@.                    .=%@@@@%+%%%%@@@@-
     .*@@@@@@@@@@%.                         #@@-                           .@%                        :@@@@@@%#@@%:+
        .--:=                              .%@@#                           .+=                             ..

          -> dream                       -> dream                       -> dream                       -> dream


                                            .=%+:
        +@@@@@@@@@@=.                      =%%@#*                     *@@@@@@@@@@:
       *@@@@@@@@@@%%.                    :#@@@@=                     %@@@@@@@@@@%%.                  .-::+**+%*.
       .::.     *%@#                    .%@@%=                       *##=     +%@%                  +=#%%%%%%#@=
             -@@@@%                     #@@*.                              .%@@@@.                  ..#%:   +@@*
           .#@@@@@#*.                  :%@=     .:--                     :#@@@@@%#.                  .-:. :=%@@:
          .. .:=::=*%.                 :##-.:.:-+*#*:                    ...=+--*#%.                  .:..-#@@@
                  #%@                  :%%#%*=::-#%%-                           #@@.                   ....-@@.
      @@#.       :%@@..                .#%%#-.:*@@@*.               @@#:       :%@@-=                      %@#
    -*@@@@@*=+%@@@@@%:                  .#@%%%%@@@=:              -*@@@@@*=-%@@@@@@+                      .@@:
     .+@@@@@@@@@@*.                        .-*%#:-                 .+@@@@@@@@@@%+                        .%@@
                                                                                                         :%@%-

          -> dream                       -> dream                       -> dream                       -> dream
```

Un 3, un 9, un 9 pâle et un 2 sur la première ligne ; un 3, un 6, un autre 3 et un 7 sur la deuxième. L'un est à peine là, et les trois 3 se ressemblent. Mais ils sont plus nets que ceux du chapitre 15, avec un seul cerveau, un seul juge, et un apprentissage qui ne fait que descendre : pas deux cerveaux à garder à égalité. Il a appris en quelques minutes ici ; le duel en a pris environ 10.

C'est un **modèle de diffusion**. Fais-le beaucoup plus gros, donne-lui des images de tout, et ajoute une entrée de plus au nettoyeur : une phrase, qui dit ce que montre l'image. Alors il nettoie le bruit vers « un chat sur un vélo », et c'est comme ça que sont faites la plupart des images générées d'aujourd'hui.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
`sb.forger_and_detective(forger, detective, ideas=16, step=0.0002)` (aussi `sb.GAN`) est la boucle de GAN classique avec l'entropie croisée binaire, Adam (`lr=0.0002`, `betas=(0.5, 0.999)`), un pas du discriminateur puis un pas du générateur par lot, la perte non saturante du générateur, et le lissage d'étiquettes d'un seul côté (les vrais à 0,9). `duel.dream(8)` c'est `G(torch.randn(8, 16))`.

`sb.less_noise(steps=100)` (aussi `sb.diffusion`) est un DDPM à 100 étapes avec des betas linéaires de 0,0001 à 0,2 (DDPM utilise 1 000 étapes jusqu'à 0,02 : même point d'arrivée, plus tôt). Deux différences : le cerveau prédit l'image propre `x0` au lieu du bruit (la même chose, écrite autrement : avec l'un des deux et l'image bruitée, on a l'autre ; pour un petit cerveau qui passe par 512 nombres, l'image propre est plus facile à deviner), et l'étape `t` est donnée comme une ligne de pixels en plus au lieu d'un plongement sinusoïdal. `bro.dream()` est l'échantillonnage ancestral de DDPM, avec la moyenne a posteriori calculée depuis `x0`.
:::

## Sous le capot

- [`brain/duel.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/duel.py) : `ForgerAndDetective`. Sa propre boucle d'apprentissage : les deux tours, le 0,9, et deux `SmartSteps`, un par cerveau. Chaque `forget_blame()` s'assure que le tour d'un cerveau ne laisse pas de blâme à l'autre.
- [`brain/outputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/outputs.py) : `LessNoise`, la réponse d'un nettoyeur. `before_thinking` choisit un niveau de bruit par exemple, et l'ajoute, avec sa ligne. `added` dit combien de bruit ajoute chaque niveau, `left` combien il reste de l'image après lui. `Drawing` est la réponse du faussaire : une image, à partir de n'importe quels nombres.
- [`brain/brain.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/brain.py) : `_dream_by_cleaning`, les 100 étapes pour sortir du bruit : à chacune, une supposition de l'image propre, une partie du chemin vers elle, et une pincée de bruit neuf.

## À toi

**1.** À la fin, le détective se trompait de 0,52 et le faussaire de 1,31. Si le faussaire avait complètement gagné, combien vaudraient les deux nombres ? Et si c'était le détective ?

::: details Réponse
Si le faussaire gagne, le détective ne distingue pas les vrais des faux et dit 50 % pour tous : surprise ln 2 ≈ 0,69 pour les deux. (Avec son objectif de 90 % pour les vrais, c'est toujours 0,69 : sa surprise vaut -(0,9 × ln 0,5 + 0,1 × ln 0,5) = ln 2.) Si le détective gagne, sa surprise vaut 0 sur les faux et, sur les vrais, la surprise de dire 90 % en visant 90 %, environ 0,33 : 0,16 en moyenne. Et la surprise du faussaire grandit sans limite. Nos 0,52 et 1,31 sont entre les deux, plus près de la victoire du faussaire.
:::

**2.** Quand le chiffre apparaît-il ? Rêve un chiffre, avec une image toutes les 10 étapes.

::: details Réponse
```python
sb.same_luck(3)
sb.peek(cleaner.dream(1, every=10), 11)
```

```
dreams, step by step: 11 examples of 28 x 28 images, answers one of: 0 steps, 10 steps, 20 steps, 30 steps, 40 steps, 50 steps, 60 steps, 70 steps, 80 steps, 90 steps, 100 steps

@@*-%#+%.@*-*%:-#=@%+@#:##@-   @#@*%@+- %@-#%.+%=@%@%@:+@*=   #@@@#@-#-*@-#: #%+@#%=@#*-%#   @#@#@@=@%%#@@:+%:%@@@.+@-@=-
*:%#@+:%*#%@=@%+@**%@+=#@@@@   @@*@#@=##+- .#*.+@+:%*::*@%@   +*:+%@*@#*+*=+@-@-%@=*+# *+#   %#+@%@@+:@+=:=@-@@@#@=**+=##
 #@#:@@#%+*#@=%+@%@-%-@%#@#%   =#-*.-@:+*@-@@@@@@+#@:#@*#%@   .%=@+#*+%+@:%=#@@@ +@+@+@@#%   =%-@:*@@=+@#=+#@+@ =-  #+*+=
+@%@@*@-=%:@@@=-*%=*=@:@:=.@   %--@@@@. @:##@#*@-:--%.#-@@+   %:.@@=@@*%:@%@# *@% +*:*-.%.   #@*.@ @@=: @@@@=@*#.#*-@@:::
@:%+##@=+=+#@%@%+%@+%@*@%@#=   @%@:@-@@*#* = @*.#@@=*.@@@@%   # =@@#@:@#-.@@+@++@*@*.@*+=%   --:@@+@@+@-.@%@@:##@%@+:=#%@
=@@*@.@%*#-*@-@=@+ %+@@*%*.@   @#@@.@##@@+.*@@@-*=#-@-*@@#*   -@@+@@@@#@++++--*@*#=-*%.@@@   :*#-@#%#@@ **##*%@@%++*+@@@*
. @:@:#@ %@%=@%=##@-@%@%+@*%   # #:@*@%-**--:*@@.%#=#*@=%.@   .*@=*+@#-:@@+%=@@@@#@@@@*@=#   *:@:@=*:%:@+@@+@@%+==@#=%+#=
#%#-=@@+++@#.@@@%@#%.@*@#%@-   #@@@*%%%@..@ +@@@-+-@+%#.=#=   #%#@=+@##+*%.:*@#-+@#@@%*@++   %##@@.@+@@@+--*@+ +@+*@@:@-:
#=+@%@:@@@==%=%%@@%@@%+%+@+%   ##@%@*@#=*@%*@#@@%+#**+@=.%%   :-@*@%@#@-.#:@@=@*##*#@@%-#@   ###%:@@*@:-#+#@:@=@=##@@#:=@
*@+-@@+**@-@=@+-=@=-:#@#+@ =   *+@%@@#=@:*@-@*@%##+*@@@#=@.   %+*==@@@%%+@**@@%@@@+@@@@+@*   @+==-* *+=:@@*@*@%%@*@%@*#%+
@@-%%@%=#+*@#*:#%@@*--*@@@@@   =%@:@%*+@@@=@ %#@-@:=%@=-*-#   %@= ---#+* %@=@@@@@+=*-%-%%#   @@+ + -@*@*%@+@-##%#*@@@-*@#
@@@-#===%:+=%@@@@-@*:@%@@##.   @##@=-+%@@@@@=@%*%+@@@*@@*@+   @@@@.%@*%-@+@=%%%@++*@+#..=+   *@#%  @@*%@@=#-:=@*:@@:@#+@%
%=%@@@++@@:#*=%@:-@%#*@@*+%%   *++@@@@+@@+#-*+@% @@*@*+@%%#   :@:@@%.+@*:%@@:%-*#**+#-@+:#   =#@%%@@%@%.-@*:+=*=%%@%*@#@#
*#=-#@+@#-@=*=.%@+@:= +%*#+@   @@@#**+@*@+%=.=@@+#:@-+@=@@*   ++*++@-#=#+*+--*@.+*@ @@.##+   =@ #=+%=-=@%*+++%-%@@@-@ @%@
         -> 0 steps                    -> 10 steps                    -> 20 steps                    -> 30 steps

#=@@#@@@%%@#@  -::%@@#%#:@ *   @%@@#=*@%-@-% =-+#++@@-#.@ =   @=@++++%@-.-@.=.:%-*%@=@:#-#   @%*::+-++*.-=. + -#==**%:. .
@%+##*%# @*%+:**@+@+@-+.@=*#   +%=@@:=#:@+-=:*@#=+:=:%=@*:@   -@: +##:.@= *=:*..@+@+%.#=+#   = . -=# :- :=+:=::*-.  .:*-:
+#-**@+=%=@@.*+@+@+@- .-:% =   .@==-@@+=+%@.#*@+@=@--:  @-:   %=- **#%*#@#*@#@@%=@=*% =@-    : .:=#:%@-%%.@*%+@+@=*= =@.
@@=.@=.+ @%@@@%#@@@-%%@@@+=:   @@=%@:.-++%@@@:=@%#*@@:@#+::   =- :@: +@-%@##:#*%#=*@:*=-::   +#==#+.*@#@#@+-+=@*-.+.:-= :
@ +-%@%@#.%:@%*@@@@@@@@ ***@   #@%**#@#=:=+@+*@@#@ #@%.#+:@   -@= ===*#.=*@**@@@@ -+-@+*:*   +@+   -*-=-@###*@%@.:+.%=--#
%@@.@@%@%@+#-:*+*@@@=:=#%++=   #@@-=@+@#@#@*:-=:=%@ @=#*@:+   *-#.*-*@.%+@*:=@=-:+.**%@#.+   = #* %+*=:+@@#@@#@@.:=-:%#::
+=# :++=*:@.@@%@*@@+@@-#*=%:   @=- +*-#*#%.@@**.%**%@:@#-.=   @+.:@ -#@==-@+*: %--#=@-+=--   # .@::+-%.++@-:=.@-=.=-:@ =-
%@:@@=@-=@+=#+.@#.+% *#- @##   :-=@@*#@+@=:@=:@@+*+:*%= =@@   +=:#+@%+*#-:@**#*:%+.-*=. :*   =+#@ :*+-@=*-#+@*#=-.#%*+.==
+ +@.@@%%#@#*@@%**+@*@*## *#   @ *%=%*@=@@%=%@@@@:#%@=#+*:*   : :-@%=@+%@@*@+#%@**#@:=*-=-    =  #-+%.:@@@=@@@@#+*%.* :::
#*%+:% -.:%-%#@#**%%#@*@=@@    @.*=** ++.%-%#@@+#-@-+%%:*@*   **%*** =-+@+=@@@-.+-*:==+-@-   -.%+.@+-.**+*@@@#*% .-@@@@*.
@@  :##@#%+@%*@@@@@%++ . **@   # =+-##@%%@@#=@@#@@-=@ - %-@   :=: -=@##%+###@=@@+-=@*  %%%   ++- -:%@#=-#@#%+@*-:=#-- *#:
+++@#:@:#@%==#:*%@@%@-.@@+@#    @:@ @**.##%*@%*#*#=@-=@+++=    .**:*+@=%%-@#-#@ * #-:= #*=   -.*@ :=@==+-#@--*=  %: -**#+
.#@@**@#%+  @==-:+@=#@=***@%   +@%@@=%@+@=:@@%--:++#%.@@@@%   -@+@+*@+%%*.*=*:*=-=-@:=+***    *.*.+++-#+:@-*:+@:= @ =+*+@
*@ @%=*@**@#@ @%. *-#@-+.@.@   @@:@-+:@+#@#@# % *.+-*-+=@-+   #%.*#.: :#@ +*@# +*%:%-*#%.-   #: ++.+  @= +:.- %*#%#+ == *
        -> 40 steps                    -> 50 steps                    -> 60 steps                    -> 70 steps

*+- .:=.-  ::...  :-==-:**     :-       .  .:. ... :- ..-.
.-: .-*  : =:*-:=- .    *- +   . ..  -:  .:.=.. : :.   : ..
  -..-::*-#. =#%=+==:=.-=-:       :.-:.:.- .-+*:=..  .:- :                  .:*
.= :+: =++==*%*+#@*. -:=+-      ...-. .-%--%#%@@@+ .  -..:.            .  #@@@@@%
+=+:=.=--*:##@@@@@%=.  =+*:#    ...  -  *+#@%@@@@% .: .:: :             :@@@@@@@@
- :- .+=*=%@%*@%#@%.- --.*:    ..:..  .  #@@%%@@@@.- . : :              @@@@@@@@@
+ :=-:  ==* :#-*%@-=:=. + =    . :: :. . =*#@%@@% - - :.:-.            .@@@@@@@@.
#.==: ++:#:+.%=%@%-:-:+:++     =..:. -:::.=-@#@%%: : :=. -              -%%@@@@@
 -.-=--- +%@@@*@@+= @:=+ --     : .:.:. :+@%@%@@:: :::-  -:             *@@@@@@
 -=+ +:- @*%=%@@@-=. .%:*:.    :-.-..  .:+@%@@@%.: .   -                -@@@@@@
+:+ .::*#::@@#@+@+--:=...:.:   :      .: .@@%@%+-:.. .. ::               %@@@@=
 -:+=:+=.:-*%@*%-.. .-. :**-      -.:....+%@@@%-. .  : - .              *@@@@@
:-==.=:-:-.-#---=-.-:#.=.:*-    . .. :. -.-##+. -.- . :: .               *@@@.
-::++.----=.+.:.:=.-.*- .=--    .... .  :. .: ...   :.  ..:
        -> 80 steps                    -> 90 steps                    -> 100 steps
```

Rien pendant 70 étapes. À 80, une forme au milieu ; à 90, c'est un 1 ; à 100, le bruit est parti. Avec ce programme de bruit, les dernières étapes enlèvent le plus de bruit, donc tout se passe à la fin. Mais les 70 premières n'ont pas servi à rien : elles ont décidé, sous le bruit, qu'il y aurait un 1 au milieu.
:::

**3.** Pourquoi le nettoyeur a-t-il besoin de connaître le niveau de bruit ? Il ne pourrait pas voir tout seul à quel point l'image est bruitée ?

::: details Réponse
En partie, si. Mais pour deviner l'image propre, il doit savoir à quel point se fier à ce qu'il voit. Avec un peu de bruit, un pixel gris est gris ; avec beaucoup, ça pourrait être n'importe quoi. Et pendant le rêve, à chaque étape, smolbrain a besoin de la supposition de l'image propre pour *ce* niveau : la ligne en plus dit au nettoyeur à quelle étape il en est. Les vrais modèles de diffusion font pareil, avec des nombres pour l'étape ajoutés à l'intérieur du cerveau plutôt qu'en ligne de pixels.
:::

## Résumé

- `sb.forger_and_detective(forger, detective)` : un faussaire transforme des nombres au hasard en images, un détective dit vrai ou faux, et ils apprennent l'un contre l'autre. Un **GAN**. Ses images sont nettes, mais deux cerveaux sont durs à garder à égalité : quand le détective gagne, le faussaire peut s'effondrer sur une seule image.
- `bro.answers(sb.less_noise())` : le cerveau apprend à retrouver l'image propre sous n'importe quelle quantité de bruit. `bro.dream()` part du bruit pur et le nettoie, un niveau à la fois. Un **modèle de diffusion** : un cerveau, un juge, et un apprentissage qui descend.
- `bro.dream(4, every=25)` montre les rêves en chemin : les grandes formes sont décidées tôt, sous le bruit ; les détails arrivent à la fin.

**C'est la fin du livre.** Tu as construit chaque pièce : des nombres qui savent qui blâmer, des neurones, un cerveau, des données, vérifier son travail, le garder, voir, économiser, l'attention, un cerveau qui écrit, un vrai modèle de langage, en français, plus vite, et maintenant des cerveaux qui se recopient, qui apprennent de leurs amis, et qui inventent. Chacun tient en quelques centaines de lignes de Python que tu peux lire. Va les lire, et fais les tiens.

**Ensuite :** pour un vrai projet, PyTorch. [Après le livre](./vers-pytorch) montre le même cerveau dans les deux, et comment emmener le tien.
