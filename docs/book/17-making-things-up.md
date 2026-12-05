# 17. Making things up

*A bonus chapter: other kinds of brains.*

**Serious names:** **generative adversarial network (GAN)**, **diffusion model** (DDPM), generative models.

At the end of chapter 15, a brain dreamed up digits nobody drew. They were digits, but blurry: the dreamer was judged pixel by pixel, and when it wasn't sure whether a stroke went here or a bit to the left, the safest answer was a bit of both. A grey smudge is never very wrong.

The pictures that brains make today aren't blurry. Two ideas got them there, and this chapter tries both on our digits:

- a **forger** that learns to fool a **detective**, who learns not to be fooled. Nobody judges the forger pixel by pixel: only "did it fool the detective?";
- a **cleaner** that learns to take noise away from pictures, a little at a time. Then you give it pure noise, and let it clean.

**You will learn:**

- how two brains can learn against each other (a **GAN**), and why it's hard to keep them balanced;
- how a brain learns to remove noise, and then invents by cleaning up noise that was never a picture (a **diffusion model**);
- why the second idea is behind most of today's generated images.

## A forger and a detective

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

Two ordinary brains. We only gave them their thinking layers: `sb.forger_and_detective` (in French `sb.faussaire_et_detective`) gives them the rest.

- The **forger** looks at 16 random numbers (`ideas=16`), and answers a picture of 28 x 28 pixels, between 0 and 1, like the digits.
- The **detective** looks at a picture and answers yes or no, as in chapter 4: is it a real digit?

Then they take turns, for each bite of 64 real digits:

1. the forger draws 64 fakes. The detective looks at the real ones and the fakes, and learns to say "real" for the first, "fake" for the others;
2. the forger draws 64 new fakes, and learns to make the detective say "real". Its blame goes back *through* the detective: the detective tells it exactly which pixels made a fake look fake. The detective doesn't learn during this step: it only explains.

That's all. Nobody ever shows the forger a digit. It only knows what got it caught.

After 30 rounds (about 10 minutes here), its dreams:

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

Some could pass for digits: an 8, a 9, a 7, a 2 or a 3. Others are nothing yet, and you can argue about each one. Not great, but look at the strokes: they're sharp. No grey smudges. The detective doesn't care how close the pixels are to *a* digit: a smudge looks fake, so the forger learned not to make them.

This kind of pair is a **generative adversarial network** (GAN): the forger is the *generator*, the detective the *discriminator*. From 2014 to about 2021, GANs made the most convincing faces, bedrooms and cats.

## Who's winning?

The two "wrong by" numbers are the surprise of chapter 3, for each brain. At the end, the detective is wrong by 0.52 and the forger by 1.31. What would they be if the forger had won completely, with fakes the detective can't tell from real digits?

Then the detective's best bet is to say 50% for every picture. Its surprise is the same for real ones and fakes: ln 2, about **0.69**. And the forger, fooling it half the time, also 0.69. So: 0.52 for the detective, lower than 0.69, means it still tells them apart a bit better than a coin. And 1.31 for the forger means it doesn't fool it half the time yet.

The other way: can the detective win completely? It learns to say "real" at **90%** for real digits, never 100%: smolbrain sets it this way (`SURE = 0.9` in `brain/duel.py`). A detective too sure of itself says 0% for every fake, and then its blame says nothing to the forger: the forger doesn't know which way to go. So the detective's surprise can't go below about 0.16, its best score when it wins every time.

We saw it happen. With steps 5 times bigger (`step=0.001`), on 5,000 digits, the detective was at 0.17 after 6 rounds and ended at 0.164; the forger ended wrong by 10.3, and its 8 dreams were the very same blob, 8 times. When the forger finds one picture that fools the detective a little, it can draw only that one: nothing tells it to vary. That's called **mode collapse**, and it's why GANs are known to be hard to train: two brains to keep balanced, and nothing to say if things went well, except looking at the pictures.

## A brain that cleans up noise

The second idea is a single brain, judged pixel by pixel like chapter 15's, but with a better question.

Take a digit and add a bit of noise: random numbers on every pixel. Then a bit more. After 100 steps, nothing is left of the digit: it's pure noise. The cleaner learns to undo it: it looks at a noisy digit, and answers the clean digit.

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

`sb.less_noise()` (in French `sb.moins_de_bruit()`) is an answer, like `sb.itself()`: the brain answers the example. But before each think, smolbrain adds noise to every example, a random amount out of 100 levels, from barely any to nothing but noise. The brain sees the noisy digit, and is judged against the clean one. It learns 10,000 digits, each one with a different amount of noise at every round.

Look at the first layer: `flatten()` gives **812** numbers, not 784. smolbrain adds one more row of 28 pixels at the bottom of each noisy digit, all equal to the noise level (0.5 for level 50). The cleaner needs to know how much noise there is: a grey blob, lightly noised, should stay a grey blob; heavily noised, it could be anything.

It's wrong by 0.054 at the end, and it barely moved after round 3. Most of what it sees is too noisy to clean well: from almost pure noise, nobody can tell which digit it was. Its best answer is then a blur, an average of the digits that could be under the noise.

So how does a brain that answers blurs invent sharp digits?

## Dreaming by cleaning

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

`bro.dream()` starts from pure noise, and cleans it 100 times, one level at a time. `every=25` gives the pictures along the way: each row is the same 4 dreams, after 0, 25, 50, 75 and 100 steps.

At each step, the cleaner guesses the clean digit under the noise, a blurry guess. But smolbrain doesn't jump to that guess. It moves the picture **a little bit** towards it, removing one level of noise, and adds a smaller pinch of fresh noise. The next step, the picture is a bit less noisy, so the next guess is a bit less blurry. At first, all the digits it could be are still possible. As the noise goes, it commits to one: here a 1, a ghost of a digit, a 3 and a 7.

For 75 steps, it all still looks like noise: most of the noise goes in the last steps, because the first ones decide the big shapes, buried under a lot of it.

The cleaner invents a different digit every time:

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

A 3, a 9, a faint 9 and a 2 on the first row; a 3, a 6, another 3 and a 7 on the second. One is barely there, and the three 3s look alike. But they're sharper than chapter 15's, with one brain, one judge, and a training that just goes down: no two brains to keep balanced. It learned in a few minutes here; the duel took about 10.

This is a **diffusion model**. Make it much bigger, give it pictures of everything, and add one more input to the cleaner: a sentence, saying what the picture is of. Then it cleans noise towards "a cat on a bike", and that's how most of today's generated images are made.

::: tip Coming from PyTorch, Keras or Hugging Face?
`sb.forger_and_detective(forger, detective, ideas=16, step=0.0002)` (also `sb.GAN`) is the classic GAN loop with binary cross-entropy, Adam (`lr=0.0002`, `betas=(0.5, 0.999)`), one discriminator step then one generator step per batch, the non-saturating generator loss, and one-sided label smoothing (real labels at 0.9). `duel.dream(8)` is `G(torch.randn(8, 16))`.

`sb.less_noise(steps=100)` (also `sb.diffusion`) is a DDPM with 100 steps and a linear schedule of betas from 0.0001 to 0.2 (DDPM uses 1,000 steps up to 0.02: same end point, sooner). Two differences: the brain predicts the clean image `x0` instead of the noise (the same thing, written differently: from either one and the noisy image, you get the other; with a small brain that goes through 512 numbers, the clean image is the easier to guess), and the step `t` is given as an extra row of pixels instead of a sinusoidal embedding. `bro.dream()` is DDPM's ancestral sampling, with the posterior mean computed from `x0`.
:::

## Under the hood

- [`brain/duel.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/duel.py): `ForgerAndDetective`. Its own training loop: the two turns, the 0.9, and two `SmartSteps`, one per brain. Each `forget_blame()` makes sure one brain's turn doesn't leave blame on the other.
- [`brain/outputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/outputs.py): `LessNoise`, the answer of a cleaner. `before_thinking` picks a level of noise per example, and adds it, with its row. `added` is how much noise each level adds, `left` how much of the picture is left after it. `Drawing` is the forger's answer: a picture, from any numbers.
- [`brain/brain.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/brain.py): `_dream_by_cleaning`, the 100 steps back from noise: at each one, a guess of the clean picture, part of the way towards it, and a pinch of fresh noise.

## Try it

**1.** At the end, the detective was wrong by 0.52 and the forger by 1.31. If the forger had completely won, what would the two numbers be? And if the detective had completely won?

::: details Answer
If the forger won, the detective can't tell real from fake and says 50% for all: surprise ln 2 ≈ 0.69 for both. (With its target of 90% for real digits, it's still 0.69: its surprise is -(0.9 × ln 0.5 + 0.1 × ln 0.5) = ln 2.) If the detective won, its surprise is 0 on fakes and, on real digits, the surprise of saying 90% when aiming at 90%, about 0.33: 0.16 on average. And the forger's surprise grows without limit. Our 0.52 and 1.31 are in between, closer to the forger winning.
:::

**2.** When does the digit appear? Dream one digit, with a picture every 10 steps.

::: details Answer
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

Nothing for 70 steps. At 80, a shape in the middle; at 90, it's a 1; at 100, the noise is gone. With this schedule, the last steps remove the most noise, so it all happens at the end. But the first 70 weren't wasted: they decided, under the noise, that there would be a 1 in the middle.
:::

**3.** Why does the cleaner need to know the noise level? Without it, couldn't it see how noisy the picture is?

::: details Answer
Partly, yes. But to guess the clean picture, it has to know how much to trust what it sees. With a little noise, a grey pixel is grey; with a lot, it could be anything. And when dreaming, at each step smolbrain needs the guess of the clean picture for *that* level: the extra row tells the cleaner which step it's at. Real diffusion models do the same, with numbers for the step added inside the brain rather than as a row of pixels.
:::

## Recap

- `sb.forger_and_detective(forger, detective)`: a forger turns random numbers into pictures, a detective says real or fake, and they learn against each other. A **GAN**. Its pictures are sharp, but two brains are hard to keep balanced: when the detective wins, the forger can collapse on a single picture.
- `bro.answers(sb.less_noise())`: the brain learns to find the clean picture under any amount of noise. `bro.dream()` starts from pure noise and cleans it, one level at a time. A **diffusion model**: one brain, one judge, and a training that goes down.
- `bro.dream(4, every=25)` shows the dreams along the way: the big shapes are decided early, under the noise; the details come at the end.

**That's the end of the book.** You built every piece: numbers that know who to blame, neurons, a brain, data, checking its work, keeping it, seeing, saving resources, attention, a brain that writes, a real language model, in French, faster, and now brains that copy, learn from friends, and invent. Every one of them is a few hundred lines of Python you can read. Go and read them, and make your own.

**Next:** for a real project, PyTorch. [After the book](./to-pytorch) shows the same brain in both, and how to take yours along.
