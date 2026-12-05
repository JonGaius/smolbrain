# 15. Copying itself

*A bonus chapter: other kinds of brains.*

**Serious names:** **autoencoder**, **variational autoencoder (VAE)**, latent space, anomaly detection, upsampling.

Every brain so far learned from examples *and their answers*: this digit is a 7, this house costs that much, after "To be or not to" comes "be". Someone had to write the answers.

In this chapter, the answer is the example itself. A brain learns to copy what it sees. That sounds useless, until you make it copy through a narrow passage: then it has to find, on its own, the few numbers that say what matters. Nobody tells it what a 7 is, and it finds out anyway. And with one small change in the middle, it starts inventing digits nobody ever drew.

**You will learn:**

- how a brain learns without answers, by copying itself (an **autoencoder**);
- what a narrow middle forces it to learn;
- how a copier spots things that don't look like the rest;
- how a **fuzzy middle** lets a brain **dream** new examples (a **VAE**);
- how to make images bigger again, with `unshrink`.

## A brain that copies

```python
import smolbrain as sb

digits = sb.datasets.digits().pick(range(10000))
later = sb.datasets.digits(test_set=True).pick(range(1000))

sb.same_luck(0)
copier = sb.Brain("copier")
copier.thinks_with(sb.flatten(), 128, 16, 128)
copier.answers(sb.itself())
copier.be_wrong_less(digits, times=10)
```

```
brain "copier" looks at 28 x 28 images (from the digits data)
round  1/10  wrong by 0.0502
round  2/10  wrong by 0.0397
round  3/10  wrong by 0.0379
round  4/10  wrong by 0.0371
round  5/10  wrong by 0.0364
round  6/10  wrong by 0.0359
round  7/10  wrong by 0.0356
round  8/10  wrong by 0.0353
round  9/10  wrong by 0.0350
round 10/10  wrong by 0.0347
```

`sb.itself()` says what the brain answers: the example itself. Its last layer gets 784 neurons, one per pixel, between 0 and 1 like the pixels, and the judge is `squared_error`: how far each pixel of the copy is from the original. The digits' answers (7, 2, 1...) are there, but the brain never looks at them.

Look at the middle: 784 pixels go in, become 128 numbers, then **16**, then 128 again, then 784. Every digit has to pass through 16 numbers. The brain can't copy the pixels one by one: it has to find 16 numbers that say enough about a digit to draw it again.

How good are its copies, on digits it has never seen?

```python
print(copier.how_wrong(later))
sb.peek(later, 4)
sb.peek(copier.copies_of(later), 4)
```

```
0.03655040264129639
digits: 1,000 examples of 28 x 28 images, answers one of 10 choices


                                         ==*@@+-
                                       *@@@@@@@@=                             -@=                        .@@@=
      -#*+:.                          -@@#.  =@@+                            :@@                       =#@@@@*=:
      %@@@@@@%@@@@%@@+                 ..   =@@@:                            #@:                      *@@@@@@@@@@
           .: ::::-@@=                     +@@%:                            -@%                     .%@@@@@+-:+@@@=
                 +@@-                    .%@@*                             :%@-                     .@@@#.     =@@@.
                +@@:                    -@@@+                              *@*                      +@@        =@@@*
               =@@:                    +@@@+                              =@%                       %@@      +@@@@%.
             .%@%:                     @@@:....   ...++++                 %@+                       %@@--%@@@@@@@*
            .@@%.                      @@@@@@@@@@@@@@@@@@=               +@@:                       =@@@@@@@@@@@+
           +@@=                         ====*@@@+==.                     %@=                         :+@@@@@@=
          =@@@:
          =@#.
            -> 7                           -> 2                           -> 1                           -> 0
copies of digits: 1,000 examples of 28 x 28 images, answers one of 10 choices


                                         .    .                                                               ..
                                     .:-+%%%%#*=.                           .-+*:                        .-#%@%#-.
        --=---:=++*-:.               .+#%@@@@%##=.                         .:*#+:                       :+%@@@@%+-
    .*##@@%%%%@@%@@@=:              .:*###+===*#=.                         .:##-                      .-+%@@#++***:
     .:---==-:...+@@-                .:----:-+##-.                         .#%*                      .-#%%#=:..-*%+.
                .%@#                  .....+#%%*-                          -@%:                     :*%@%+:  ..+%@%:
              .-%@*.                    .=*%%%%*+:                        .%@*.                    .#@@%-.   .-#@@%-
             .:#@%+.                   .-*%%%*+**==-:.                    *@%:                     *%@@+.   .-*%@@*.
             -%@@+                    .-+#%%#==+#%@%%#-:                 :#@=.                     *%@@*:.:-*%@@@*.
            :%@@=                     .:=#@@%##%%@%%#+-.                .*#+:                      :%@@@@%%%%@@#-.
           -#@@*                        .:-+*#%#*-::..                 .-**+:                       .-#@@@%%*-.
          =%%%*.                                                       .:::.
          .+**:
            -> 7                           -> 2                           -> 1                           -> 0
```

`copies_of` (also `reconstruct`) gives the brain's copy of each example, as a dataset with the same answers, to put next to the original. The 7, the 1 and the 0 are clear; the 2 is blurry, but a 2. Blurry is what a copy through 16 numbers looks like: the brain kept the shape, and let go of the details, like the exact thickness of each stroke.

That's an **autoencoder**: an *encoder* (784 → 128 → 16) squeezes, a *decoder* (16 → 128 → 784) unsqueezes. The 16 numbers in the middle are its own summary of a digit, in words it invented.

## Spotting the odd one out

The copier learned to copy digits. What does it do with something else, like the clothes of chapter 8?

```python
clothes = sb.datasets.clothes(test_set=True).pick(range(1000))
print("digits", copier.how_wrong(later))
print("clothes", copier.how_wrong(clothes))
sb.peek(copier.copies_of(clothes), 4)
```

```
digits 0.03655040264129639
clothes 0.11904782056808472
copies of clothes: 1,000 examples of 28 x 28 images, answers one of: t-shirt, trousers, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot


        .:-:....                             .....
       :*#=-:::......                  .:-=*#@@@%#=-.                     .-=*##+-:.                   ..:=+**+-..
     ..-=-::....-==-.                 .:=*#%@@@%%%%#=.                 .=*#%%%%#*=-:.               .:=*%%%%%%#*=:.
    .:++=:....:.:+%%=:                .-+*#*+-::=#%%+:.              .:=*####+=::..                .:+*#%*+===+=-.
     =#*:. ....:=#@@*-.:.             .-==-:...:=#@%+:.              .:=***=:..:..                  :=*#*---=+=-:.
     *%=.    .-=*##*=:.--            .:---:::::-+#%%=..              .:-+##**++-:.                  .:-==####+=.
     +*=-=--=+*#*-:-+-:::.           .-======--+###*-..               .:=*######+.                    .-=#%%%#+:
     :#%%%%%#%@#+--+#*==-.         .:=*#*+==--=*%%#+:.                 .=**+=+#%#-                     :+**+*##+:
     .+#@@#*%@%#+--#@%*=:         .:=*##*=-==+*%%%#=-.                .:=+-..:*%%=.                   :-++::-*%#-.
      .===-----:-:=*##+:.         .-=*#%%%######%*+-:.                .-+*+++%@@%-                   .:++=--*%%%-
        .          .:--:.          .:-+*#%%%%#+=-::.                  .:+*#%@@@#-                   ..:+#%@@@@%=.
                     .                   ......                        .::---:.                       .-=+##+=:

       -> ankle boot                   -> pullover                    -> trousers                    -> trousers
```

Three times more wrong. And look at the copies: the pullover came out looking like an 8, the first trousers like a thick 1. The copier only knows how to draw digits: whatever you show it, it draws the closest digit it can.

That's a useful trick. Teach a copier what normal looks like (normal heartbeats, normal payments, normal parts off a factory line), and it copies them well. When it suddenly copies something badly, that something isn't normal. Nobody had to collect examples of every possible problem. This is **anomaly detection**.

## Can it invent?

The middle has 16 numbers per digit. What if we picked 16 numbers ourselves, and let the decoder draw them?

```python
copier.dream()
```

```
WrongThingError: brain "copier" has no fuzzy middle to dream from. a plain middle has holes between the examples it saw: random numbers there give mush.
  try: build it with one: bro.thinks_with(..., sb.fuzzy_middle(8), ...), and bro.answers(sb.itself())
```

smolbrain refuses, and the reason is worth understanding. The copier put each digit somewhere in its 16 numbers, wherever was convenient. Nothing asked those places to be near each other, or to fill the space. Between two 7s, there may be nothing it ever learned to draw. Pick 16 numbers at random, and you're almost surely in such a hole.

## A fuzzy middle

The fix is to make the middle **fuzzy**:

```python
sb.same_luck(0)
dreamer = sb.Brain("dreamer")
dreamer.thinks_with(sb.flatten(), 256, sb.fuzzy_middle(8), 256)
dreamer.answers(sb.itself())
dreamer.be_wrong_less(digits, times=20)
```

```
brain "dreamer" looks at 28 x 28 images (from the digits data)
round  1/20  wrong by 0.0566
round  2/20  wrong by 0.0477
round  4/20  wrong by 0.0456
round  6/20  wrong by 0.0448
round  8/20  wrong by 0.0442
round 10/20  wrong by 0.0443
round 12/20  wrong by 0.0441
round 14/20  wrong by 0.0438
round 16/20  wrong by 0.0437
round 18/20  wrong by 0.0435
round 20/20  wrong by 0.0436
```

`sb.fuzzy_middle(8)` changes two things, while the brain learns.

**Each digit becomes a small cloud.** Instead of 8 numbers, the middle gives an *average* and a *spread* for each of its 8 numbers. Then it picks a random point in that cloud, and that's what goes on to the decoder. The same 7 lands at a slightly different place each time, and the decoder must draw a 7 from anywhere in its cloud. So nearby points must mean nearby drawings: no more holes inside a cloud.

**Clouds pay for wandering off.** Each cloud is compared to the usual one: average 0, spread 1. The further it is, the bigger an extra cost, added to the judge's. So all the clouds crowd around the middle, overlap, and fill the space between them. A random point, picked the usual way (around 0, spread 1), lands somewhere the decoder knows.

The two pull against each other: copying well wants each digit far from the others, in a tiny cloud; the cost wants every cloud wide and in the middle. That's why "wrong by" stops at 0.0436: it's the judge *plus* the cost. When it answers, the brain doesn't pick at random: it uses the middle of the cloud, and its copies are good:

```python
print(dreamer.how_wrong(later))
```

```
0.02947862260043621
```

Better than the copier's 0.0366 (it's also bigger, and learned longer).

## Dreams

```python
sb.same_luck(1)
sb.peek(dreamer.dream(8), 8)
```

```
dreams: 8 examples of 28 x 28 images, answers one of: dream


          ..:::::.
         .:-=#@%*-.                      ...........                     ..:==++=-:.                   :+%%@@@@%*-.
        ..:=+#%%#=:                   ...:=+**##*+-:....                .:=++*###*-.                 =%@@@@@@@@@@@@#
         .-++***#*-.                 ..:-+*##**#%#-:....                .:=+=--+#+:.                .+%@@#+=:.:=%@@%+
         .-**#*#*+:.                 ..-=++---=+#+-.                    .:-==+#%#=.                 .=*:      -@@@@#=
         :+*#*#*++-.                 .:-+++---*%%+:.                    .:-*#@@#-.                    .:-=:-#@@@@%+.
        .-**+==++#+-.                .:-+****#%@%=:..                   .:+%@%+:.                      :*%@@@@@%=.
        .=++=::=#%*=-.               ..:=+***#%@#=:.                   .:*#@@#=.                    .:-+#%@@@@*.
      .:-+*+=++#%%*=:.               ....:-=++#%*-.                 ...-+*###=:.                  -*##%%%%@%%#*-.
      .:-+*%@@@%%#+:..                ...::--=**+:.                 .:-+*++++-:.                  :%@@@%##%#%%#*:
       .::=*%%#*=:.                    ..:--=++=-:.                 .-+#%##=-.                    .+%@@%%#*#+##=-
            ....                        ..--==--...                 ..-===:.                        .=---:.
                                          .....
          -> dream                       -> dream                       -> dream                       -> dream


                                                                       ..::----:..
                                          .:=***+-:.                 .::=+*##%##*=:..                   ..-++==-:..
    .::-===+++=++=:.                   .:=%@%%%%%%#=:..              .:-=++**#%%%#=:.                ..:=%@%%#*+-::..
   .-#%%%%%@@@%%%%#-.                 .:+%@%*=-=*##+-..              .:-=======*#%*:..              ..-#%@@%#**+=-::.
   .=++=:..:.::-*%#+.                 .=#%*:.. .=%@*-..             ..::::..::-=#@*-..            ...-#%%*+==-=-=+=-.
    .::.       =#%#=..                :+#+-:..-+#%%+:              ...:::...::-+##+-...            .-*%%*-::::--=++-.
    .::::...::=*#%*=:..              .:=+==++*#***+-.              .:-==-----==*#*=::..           ..=*#+-......:=++:..
     .::--=*#%%#%###*=::.            .:=++**####*+-.              :-*%%*===++#%%#*+=-:..          .:=*=:.     :-++=:.
      ...:+******+++*=:..            .:=+++++**##=:.             .-+%@#=-==*%@@%#*+=-:.           .-++:.   ..-***=:..
         ..:::--:::--:.              ..-+*+=+*##*-..             .:+#%%%%%%@@%#+==-::.            .:+*+-::-+###*-..
          .........:-:..              .:=+*####+-:.               .:=+*##*+=:.......               .-+*##%###+-.
          ..........:-:.                .:-===-:..                                                  .:--==-:..
          .  .      ..                                                                                     .
          -> dream                       -> dream                       -> dream                       -> dream
```

Eight digits nobody drew. Some are clearly digits, like the 3 at the end of the first line, or the 0 on the second. Others are halfway between two digits, and all of them are blurry: they're what a digit looks like *on average*, around that point. Real VAEs are bigger, learn for longer, and judge with more care than pixel by pixel; their dreams are sharper. The idea is the same.

`bro.dream(count)` (also `sample`) picks `count` random points the usual way, and sends them through the layers after the fuzzy middle. That's a **variational autoencoder** (VAE).

## A map of the digits

What did the brain put in its middle? With 8 numbers, it's hard to see. With 2, we can draw a map:

```python
sb.same_luck(0)
mapper = sb.Brain("mapper")
mapper.thinks_with(sb.flatten(), 256, sb.fuzzy_middle(2), 256)
mapper.answers(sb.itself())
mapper.be_wrong_less(digits, times=20, quiet=True)

x = later.inputs
with sb.no_blame():
    for layer in mapper.layers[:3]:   # flatten, 256, the fuzzy middle
        x = layer(x)
places, labels = x.tolist(), later.right_answers()
for digit in range(10):
    mine = [p for p, label in zip(places, labels) if label == digit]
    across = sum(p[0] for p in mine) / len(mine)
    up = sum(p[1] for p in mine) / len(mine)
    print(f"{digit}: ({across:+.2f}, {up:+.2f})  {len(mine)} digits")
```

```
0: (+1.82, -0.22)  85 digits
1: (-1.70, -1.36)  126 digits
2: (-0.00, -0.33)  116 digits
3: (+0.46, -0.87)  107 digits
4: (+0.02, +1.40)  110 digits
5: (+0.32, -0.60)  87 digits
6: (+0.68, +0.54)  87 digits
7: (-0.89, +1.46)  99 digits
8: (+0.05, -0.68)  89 digits
9: (-0.22, +1.44)  94 digits
```

For each kind of digit, the average place where the brain put it. Remember: it never saw the answers. Yet the 0s are on the right, the 1s far on the bottom left. And **4, 7 and 9 are neighbors**, up top: all three are a long, mostly straight stem with something on top. 3, 5 and 8, all curves, sit together just below the middle. The brain made a map of what digits look like, and drew the borders where a person would.

That's the deepest idea of this chapter: learning without answers (**unsupervised learning**). The answers had to come from somebody. The examples alone already say a lot.

## With pattern finders: `unshrink`

Chapter 8 taught that pattern finders see images better than plain neurons. The encoder can use them easily: `pattern_finder`, `shrink`, again. But the decoder has to go the other way, from small to big. That's `unshrink`:

```python
sb.same_luck(0)
drawer = sb.Brain("drawer")
drawer.thinks_with(
    sb.pattern_finder(8, keep_size=True), sb.shrink(2),    # 28 x 28 -> 14 x 14
    sb.pattern_finder(4, keep_size=True), sb.shrink(2),    # 14 x 14 -> 7 x 7, 4 maps
    sb.unshrink(2), sb.pattern_finder(8, keep_size=True),  # 7 x 7 -> 14 x 14
    sb.unshrink(2), sb.pattern_finder(8, keep_size=True),  # 14 x 14 -> 28 x 28
)
drawer.answers(sb.itself())
drawer.be_wrong_less(digits.pick(range(2000)), times=5)
print(drawer.how_wrong(later))
print(drawer.weigh())
```

```
brain "drawer" looks at 28 x 28 images (from the digits data)
round 1/5  wrong by 0.0728
round 2/5  wrong by 0.0252
round 3/5  wrong by 0.0139
round 4/5  wrong by 0.0117
round 5/5  wrong by 0.0103
0.010113007389008999
brain "drawer": 1,261 numbers
  in memory: 4.9 KB (4 bytes per number: float32)
  on disk:   not kept yet. bro.keep("drawer.smol") keeps it
```

`unshrink(2)` (also `Upsample`) makes each pixel a 2 x 2 square, all the same: 7 x 7 becomes 14 x 14. It learns nothing. The pattern finder after it learns to turn those blocky squares back into strokes. At the end, the brain sees 28 x 28 maps, as big as the digit: `sb.itself()` notices, and its last layer works pixel by pixel, one neuron turning each pixel's 8 maps into one gray.

0.0101 with 1,261 numbers, when the copier needed 205,856 for 0.0366. Pattern finders are that good at images. But be fair to the copier: the drawer's middle is 7 x 7 x 4 = 196 numbers, not 16. A wider passage is an easier job: exercise 2 shows how much.

::: tip Coming from PyTorch, Keras or Hugging Face?
`sb.itself()` (also `sb.autoencoder()`) makes the target the input, with a last `Linear` to the input's size and a `Sigmoid` when the inputs are in [0, 1], judged by `MSELoss`. `fuzzy_middle(8)` is the middle of a VAE (`Reparameterize`): two `Linear` layers for `mu` and `logvar`, `z = mu + exp(logvar / 2) * eps` while training and `z = mu` when answering, and the KL term added to the loss. smolbrain divides the KL by the number of pixels, because its `squared_error` averages over pixels: the same balance as the usual `sum` of squared errors plus KL. `dream(n)` (also `sample`) decodes `n` points from `N(0, 1)`. `unshrink` is `nn.Upsample(scale_factor=2, mode="nearest")` (Keras: `UpSampling2D`).
:::

## Under the hood

- [`brain/outputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/outputs.py): `Itself`. It learns the shape of an example the first time the brain thinks, and decides between 0-and-1 pixels and any numbers the first time it learns. Its last layer, `Rebuild`, is neurons followed by a reshape: all at once from one line of numbers, or pixel by pixel from maps of the image's size.
- [`layers/fuzzy.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/fuzzy.py): the fuzzy middle, in a few lines. The spread is kept as the log of the variance, so any number is fine and the spread is never negative. The cost is `(variance + average² - 1 - log variance) / 2`, for each number: 0 exactly when average 0 and variance 1.
- [`layers/base.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/base.py) and [`training/trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py): `also_wrong_by(cost)` lets any layer add a cost of its own while learning, and the training loop adds it to the judge's. Your own layers can use it too.
- [`layers/pooling.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/pooling.py): `unshrink` gives each pixel two extra directions of size 1, and multiplies by a block of ones of size 2: broadcasting does the copying, and the blame of each square adds back up into its pixel.

## Try it

**1.** The copier copies clothes 3 times worse than digits. Use that to find the strangest *digits*: the 4 test digits it copies worst. What do they look like?

::: details Answer
```python
errors = [copier.how_wrong(later.pick([i])) for i in range(len(later))]
worst = sorted(range(len(later)), key=lambda i: -errors[i])[:4]
print(worst, [round(errors[i], 4) for i in worst])
sb.peek(later.pick(worst), 4)
sb.peek(copier.copies_of(later.pick(worst)), 4)
```

```
[998, 864, 514, 691] [0.101, 0.0905, 0.0877, 0.0866]
digits: 4 examples of 28 x 28 images, answers one of 10 choices


                                                                       #@:
                                           :--@@@@+                   :@@@                         .=#@@#:
          .-+%%%@###:                  =#@@@@@@@@@@@@#.              +@@@+                        -@@@@@@@@:
     -@@@@@@@@@@@@@@@.=++            .#@@@@@@@@@@@@@@@@-             +@@@      +@@@@@             #@@+   -@@#
     @@@@@@@@@#####%@@@@@           -@@@@@@%:   -*@@@@+              @@@      @@@@@@@+            #@@@#=:  *@-
     #@@@@@@@@@*@@@@@@+.            -@@@@@@@@@%%@%@#=:              +@@+    #@@@@::@@+             +@@@@@@@@@#%@@@@#
       .+@@@@@@@@@@%-                -*##@@@@@@@@%.                 +@@    +@@@: #@@@                .+*@@@@@@@@@@@#
           +@@@@@@@@@%                  -@@@@@@@@@@-                @@+    @@# @@@@@                      =@@@@@+
          #@@@@%%@@@@#                 :@@@%. =@@@@@*               +@#  :+@@@@@@@#                       =@@=%@@:
         +@@@@@@@@@@@                 =@@@#=...:@@@@%               +@@@@@@@@@@@#                          %@@@@@=
          #@@@@@#-:                    %@@@@@@@@@@@#.                 +#@@#++#@:                            #@@@@*
                                        :@@@@@+%-                                                             +=

            -> 8                           -> 8                           -> 6                           -> 8
copies of digits: 4 examples of 28 x 28 images, answers one of 10 choices


              ....::..                         ...                     ....::--:.                      .......
        ...::-==+*++=-:.               ...:-+#%%%*=:..                .:=+##%#*++-:.                 ..::--=---:.
       .:-=+**####*##*+-.             ..-+#%%%@@%%#*-.               .:=*##%#**###*=.               .:=+***++*+-:.
    ...:-=+*****+=+*#*=:.             .-+###*+--=*%#=..              :=++==-:::=*#%*:             ..:=+++*+++++-:
     ..:-=++=-:..-*%#+-:.             :-+*+-:::-+#%#-..             .-==::.   .:=#%#-..           ..:-===-:::-+*+:   .
     ..--=--::.:=#%%#=:..             :-=++====+*#%*:.             .:=-:......:-*#%#=:.            .:---::::=*##+:..
    ..-=+*+++*#%%%%*=:...            ..-=++++==*##*=.             .:***=--=+++*%#+=--:.            .-+++++*#%%%#=:....
   .:-+*####%@@@%%#=:....            .:+*++=---*%%*-.             :*@@%*++*#%%@%#*+=-:.           .:-+*%%%@@%%%%*=:::..
   .-+######%@%###*=-:...          ..:=**=--:-+%@%+-.            .-#@@@@#%@%@@@%%%*+-:.            :-=*##%@%*#%#*=:::..
   .-=*##***++=+*++-::..          ...-=*#%##*#%%@#=:.             :=*%@@@%%##***++=-:.             .::-=++=--===-:...
   ..:--------===--:...            ..:=+#@@@@%%*+-.                 ...::::::........                  ....  .::-::.
      .......:::::...                 ..:::---:.                                                              .....

            -> 8                           -> 8                           -> 6                           -> 8
```

Three 8s and a 6, all drawn with a very thick pen. The copier learned digits with ordinary strokes: a thick 8 is almost a blob, and its copy is a thinner, fainter, ordinary 8. Copied 2.4 to 2.8 times worse than the average digit, these four are the strangest ones of the 1,000. That's how people clean up a dataset: the worst copies are the unusual examples, and sometimes mistakes.
:::

**2.** The copier's middle has 16 numbers. Try 2 and 64. How wrong is it on new digits, each time?

::: details Answer
```python
for width in [2, 64]:
    sb.same_luck(0)
    other = sb.Brain("copier")
    other.thinks_with(sb.flatten(), 128, width, 128)
    other.answers(sb.itself())
    other.be_wrong_less(digits, times=10, quiet=True)
    print(width, other.how_wrong(later))
```

```
2 0.06501705199480057
64 0.016187075525522232
```

2 numbers: 0.065; 16: 0.037; 64: 0.016. The wider the middle, the better the copies, and the less the brain has to choose what matters. At 784, it could copy every pixel and learn nothing at all. A narrow middle is the whole point: it's what forces a summary. The drawer, with its middle of 196 numbers, had an easy job.
:::

**3.** Why does `fuzzy_middle` use the middle of the cloud when the brain answers, and a random point only while learning?

::: details Answer
While learning, the randomness is the point: it forces nearby points to mean nearby things. When answering, randomness would only make the copy worse, and different every time: the same digit would give a slightly different copy at each `copies_of`. The middle of the cloud is the brain's best guess. `forget_on_purpose` (chapter 6) does the same: random while learning, everything when answering.
:::

## Recap

- `bro.answers(sb.itself())`: the answer is the example. With a narrow middle, the brain must find its own summary of the data: an **autoencoder**. `bro.copies_of(data)` shows its copies.
- No answers needed: the brain learns what the data looks like by itself. A copier copies badly what it never saw: a detector of the unusual.
- `sb.fuzzy_middle(8)`: each example becomes a small cloud, and clouds pay to stay near the middle. Then random points mean something: `bro.dream(8)` invents. A **VAE**.
- With two numbers in the middle, the brain draws a map of the digits, and puts the 4s, 7s and 9s together without being told.
- `sb.unshrink(2)` makes images bigger, for decoders made of pattern finders.

**Next:** chapter 16 leaves images. Some data is a web of links: friends, web pages, molecules. A brain learns to guess who's in which club, from what each pupil likes *and* who their friends are.
