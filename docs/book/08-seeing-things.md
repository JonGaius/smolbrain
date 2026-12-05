# 8. Seeing things

**Serious names:** **convolutional neural network (CNN)**, convolution, pooling, data augmentation.

The digits brain of chapter 6 is right 95.4% of the time. Yet it has never seen a digit. `sb.flatten()` turns each image into a line of 784 numbers, and from then on, the brain has no idea that pixel 300 is right next to pixel 301, or right above pixel 328. For it, an image is a list, like a row of a table.

You can feel the problem by moving a digit a few pixels to the left. For you, it's the same digit. For the brain, it's a completely different list of numbers.

This chapter gives the brain eyes.

**You will learn:**

- why a brain that reads pixels one by one is fussy about where things are;
- how a **pattern finder** looks at small squares of an image, like an eye;
- how **shrink** makes images smaller, and keeps what matters;
- how to build a brain that sees, with 4 times fewer numbers, and that does better;
- how to **mess with** images on purpose, so the brain gets used to messy ones;
- how to learn from your own images, sorted in folders.

We start, as usual, from the digits:

```python
import smolbrain as sb

digits = sb.datasets.digits()
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)
```

## A brain that doesn't see

First, the flat brain of chapter 6, exactly as it was:

```python
flat = sb.Brain("digits")
flat.thinks_with(sb.flatten(), 128)
flat.here_is_stuff(learning)
flat.be_wrong_less(times=3)
flat.prove_it(later)
```

```
right 11,448 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

Now let's move the digits kept for later. `sb.mess_with_it` (more on it below) can make a messy copy of a dataset: here, each digit moves by up to 3 pixels, up or down, left or right, at random. Nothing else changes.

```python
sb.same_luck(0)
moved = sb.mess_with_it(shift=3, rotate=0, zoom=0).on(later)
sb.peek(moved, 4)
```

```
digits: 12,000 examples of 28 x 28 images, answers one of 10 choices


                                                                                                           :*@-
                                                                                                        .*@@@@@*@#***.
                +%@+                                                      =@#                           @@@@@@@@@@@@@-
              =@@@@=                                                     .%@.                          +@@@@@@#***#@@*
             *@@+ -                   :@@@@@@@@@@@@@@                    :@@                          .@@@@@*-    *@@*
            +@@:                      .%@%***=-- .=@@:                   +@+                         :%@@%-      -@@@.
           +@@=                                   #@@                   :@@:                         -@@@.      *@@@+
          :@@=                                  .%@@.                   :@%                          -@@@.    +%@@@+
          #@*                                  -@@%                     *@#                          -@@@@+=@@@@@#.
        .*@%.                                :@@@*                     :@@-                           :@@@@@@@@@=
        *@@.                                *@@-                       =@#                              =%@@#=.
       .@%                                -@@#                         *@=
                                        .@@@+
            -> 1                           -> 7                           -> 1                           -> 0
```

Still obviously a 1, a 7, a 1 and a 0. A little off-center, like digits written by real people, in real boxes. And the brain?

```python
flat.prove_it(moved)
```

```
right 7,831 times out of 12,000: 65.3%
(always answering 1 would be right 11.1% of the time)
MemorizedItWarning: 96.9% right on what it learned from, 65.3% on new examples: it memorized instead of learning.
  try: more examples first: for images, sb.mess_with_it() makes more. then forget_on_purpose(0.2), or a smaller brain
```

From 95.4% to 65.3%, for 3 pixels. And smolbrain says it memorized. It's right, in a way: the brain didn't learn what a 7 looks like, it learned **where** the ink of a 7 usually is. Every one of its 100,352 weights is tied to one exact pixel. Move the ink, and the weights look at the wrong place.

## A pattern, by hand

How do *you* recognize a 7? You don't check pixel 300, then pixel 301. You see a line lying at the top, and a line standing slanted under it. Lines, corners, curves: small **patterns**, wherever they are.

Let's look for one pattern by hand: a line standing up. Here is a tiny 5 x 5 image with one:

```python
standing = sb.numbers([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
])
```

And here is the pattern, a square of 3 x 3 numbers. It says: "bright in the middle column (2), dark on each side (-1)":

```python
pattern = sb.numbers([
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1],
])
```

To find it, we look at every 3 x 3 square of the image. `windows(3)` cuts them out, all at once. It wants a batch of images with their *maps* (colors) last, so we reshape the image to (1 image, 5, 5, 1 map) first:

```python
squares = standing.reshape(1, 5, 5, 1).windows(3)
squares.shape   # (1, 3, 3, 3, 3, 1)
```

1 image, 3 x 3 places where a square fits (a 3 x 3 square fits in 3 places on a line of 5), and at each place, a square of 3 x 3, with 1 map. Now, at each place, we measure how much the square looks like the pattern: multiply them, number by number, and add everything up.

```python
found = (squares.reshape(3, 3, 3, 3) * pattern).sum(axis=(2, 3))
found
```

```
numbers([[-3.,  6., -3.],
         [-3.,  6., -3.],
         [-3.,  6., -3.]])
```

A **map** of where the pattern is. Down the middle, 6: the line is exactly there. On each side, -3: the line is next to us, in the dark part of the pattern. The same pattern on a lying line:

```python
lying = standing.T
found = (lying.reshape(1, 5, 5, 1).windows(3).reshape(3, 3, 3, 3) * pattern).sum(axis=(2, 3))
```

```
numbers([[0., 0., 0.],
         [0., 0., 0.],
         [0., 0., 0.]])
```

Nothing, anywhere: each square holds as much bright on the sides as in the middle. This pattern sees standing lines, and only them.

And the line can be anywhere: the pattern slides over the whole image, so it finds the line in any column. That's exactly what the flat brain was missing.

## A pattern finder

`sb.pattern_finder` does exactly this, with two differences: it holds **many** patterns, and it **learns** them, instead of you writing them.

```python
sb.pattern_finder(32, size=3)
```

32 patterns of 3 x 3 pixels. Each one slides over the image and gives its own map. A 28 x 28 digit goes in, and 32 maps of 26 x 26 come out (a 3 x 3 square fits in 26 places on a line of 28). Like neurons, each pattern then adds a bias, and goes through an activation (`ignore_negatives` by default): only the places where the pattern was found stay.

How many numbers does it learn? Each pattern has 3 x 3 = 9 numbers, plus a bias: 10. For 32 patterns, **320**. A layer of 32 neurons on the same image would learn 784 x 32 + 32 = **25,120**. Why so few? Because a pattern is the same at every place. A neuron learns a separate weight for each pixel; a pattern learns 9 numbers, and uses them everywhere. Learning "a line standing up" once, and not once for each column, is the whole trick.

Its serious name is a **convolution** (`Conv2d` in PyTorch, `Conv2D` in Keras), and the patterns are called **filters** or **kernels**. It has a few settings:

- `size=5`: bigger patterns, of 5 x 5;
- `step=2`: slide the pattern 2 pixels at a time, for maps 2 times smaller (the serious name is *stride*);
- `keep_size=True`: add a border of zeros around the image first, so the maps have the same size as the image (*padding*).

After a first pattern finder, the next layer gets 32 maps instead of 1 image. A second pattern finder looks at all of them at once: its patterns are 3 x 3 x 32. The first layer finds lines; the second finds lines that meet, which is to say corners and curves. Layer after layer, patterns of patterns.

## Shrink

After a pattern finder, a big number means "the pattern is here". But the exact pixel rarely matters: "around here" is enough. `sb.shrink(2)` cuts each map into squares of 2 x 2 and keeps only the biggest number of each:

```python
maps = sb.numbers([
    [1, 5, 2, 0],
    [3, 4, 8, 1],
    [0, 0, 1, 1],
    [2, 0, 0, 6],
])
sb.shrink(2)(maps.reshape(1, 4, 4))
```

```
numbers([[[5., 8.],
          [2., 6.]]])
```

The map is 2 times smaller each way, so 4 times fewer numbers, and each pattern is still there, a little less precisely placed. That makes the brain less fussy about where things are, and gives the next layers less to look at. It learns nothing. If a size doesn't divide evenly, the last row and column are left out: 13 x 13 becomes 6 x 6.

Its serious name is **max pooling** (`MaxPool2d`). In chapter 2, `max` gave all its blame to the winner. It's the same here: only the biggest number of each square is blamed, since the others didn't count.

## A brain that sees

Now we put it all together. Two pattern finders, each followed by a shrink, then the usual flatten and neurons:

```python
sb.same_luck(0)
bro = sb.Brain("digits that see")
bro.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=3)
bro.show_me_inside()
```

```
brain "digits that see": looks at 28 x 28 images, answers one of 10 choices

     layer                                                        gives         numbers
  1  pattern_finder(8, size=3, inputs=1, then=ignore_negatives)   26 x 26 x 8        80
  2  shrink(2)                                                    13 x 13 x 8         0
  3  pattern_finder(16, size=3, inputs=8, then=ignore_negatives)  11 x 11 x 16    1,168
  4  shrink(2)                                                    5 x 5 x 16          0
  5  flatten()                                                    400                 0
  6  neurons(64, inputs=400, then=ignore_negatives)               64             25,664
  7  neurons(10, inputs=64, then=None)                            10                650

  27,562 numbers to learn, 107.7 KB
  judged by surprise, learns like smart_steps
```

Follow the shapes down the "gives" column. A 28 x 28 digit becomes 8 maps of 26 x 26 (layer 1), shrunk to 13 x 13 (layer 2). The second pattern finder looks at those 8 maps at once and gives 16 maps of 11 x 11, shrunk to 5 x 5 (13 doesn't divide by 2: the last row and column are left out). Then flatten: 5 x 5 x 16 = 400 numbers, much less than the 784 pixels we started from, and each one means something like "this kind of corner, around there".

Count the numbers to learn: layer 1 has 8 patterns of 3 x 3 x 1, plus 8 biases, so 80. Layer 3 has 16 patterns of 3 x 3 x 8, plus 16 biases: 1,168. In all, **27,562** numbers. The flat brain had **101,770**: almost 4 times more. Is the small brain worse?

```python
bro.prove_it(later)
bro.prove_it(moved)
```

```
right 11,705 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
right 9,970 times out of 12,000: 83.1%
(always answering 1 would be right 11.1% of the time)
MemorizedItWarning: 98.3% right on what it learned from, 83.1% on new examples: it memorized instead of learning.
  try: more examples first: for images, sb.mess_with_it() makes more. then forget_on_purpose(0.2), or a smaller brain
```

Better on both: 97.5% instead of 95.4% on the usual digits, and 83.1% instead of 65.3% on the moved ones. Fewer numbers, better answers: because its numbers are spent on patterns, not on pixels.

It is still bothered by the moved digits, though. Two shrinks forgive a pixel or two, not three. We'll fix that in a moment.

::: tip It takes longer
Fewer numbers, but more work: each pattern is measured at every place, in every image. Here, a round takes about 7 times longer than for the flat brain (under a minute on a laptop). Small numbers to keep, lots of multiplications to do: we come back to that trade in chapter 9.
:::

## What does it see?

`bro.what_it_sees(image)` shows the maps of the first pattern finder for one image. Bright means "my pattern is here":

```python
bro.what_it_sees(later.example(0))
```

```
layer 1, pattern_finder(8, size=3, inputs=1, then=ignore_negatives): 8 maps of 26 x 26. bright = its pattern is there.


                 -+=                           --                                                       .
                ..*@:                        #@#-                                                     -:
              .    =                       +%-                                                      -+.
                                          =:                                                       +#.  .
              .=                         =                                                        =%-
             .:                         -.                                                       =@.
            .-                         :                                                         @#
            =:                         :                                                        #@
           :-                         -                                                        *%
          ::                         -                                                        +%
         .-                                                                                   @+
                                                                                               .
          map 1                        map 2                        map 3                        map 4


                :%=                                                         .
              -%@%                                                        *+                            *-
             #@:                                                        @*                            %@++
            *=                                @+:                      #                            .@%
           #.                                                         #                             #*
          +-                                .                        +                             #%
         -:                                                         :                             +#
        .=                                                          -                            -*
       .+                                                          +                            :%-
       *.                               .:                        *                            .%+
       .                            +@: :                                                      ==
                                    @*-:
          map 5                        map 6                        map 7                        map 8
```

The image is a slanted 1. Some patterns light up along the whole stroke, some only along one side of it, and map 6 barely, near its bottom end. Nobody told them to look for edges and ends: they started as random numbers, and learning made them into edge finders, because edges help to tell digits apart. Every brain that sees, even the huge ones, learns patterns like these in its first layer.

To see a later layer, give its position, as in `show_me_inside`: `bro.what_it_sees(later.example(0), layer=3)`.

## Mess with it

The brain sees digits that are always centered, because that's how the dataset was made. So it never learned that a digit 3 pixels off is still the same digit. The fix is simple: show it digits that are off-center **while it learns**.

`sb.mess_with_it()` is a layer that does that. Put it first:

```python
sb.same_luck(0)
tough = sb.Brain("tough digits")
tough.thinks_with(
    sb.mess_with_it(),
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
tough.here_is_stuff(learning)
tough.be_wrong_less(times=3)
tough.prove_it(later)
tough.prove_it(moved)
```

```
right 11,695 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
right 11,453 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

While it learns, each image is moved by up to 2 pixels, turned by up to 10 degrees, and made up to 10% bigger or smaller, at random, every time it's seen. Each round, the brain sees new versions of the same 48,000 digits: more examples, for free. When it answers (`guess`, `prove_it`), the layer does nothing: real images are left alone.

| Brain | Numbers | Usual digits | Moved digits |
|---|---|---|---|
| flat (chapter 6) | 101,770 | 95.4% | 65.3% |
| sees | 27,562 | 97.5% | 83.1% |
| sees, and messed with while learning | 27,562 | 97.5% | **95.4%** |

No memorizing warning anymore: moved by 3 pixels, the tough brain is as good as the flat brain on perfect digits. It never saw a digit moved by 3 pixels (only up to 2), but turns and zooms move pixels too, and patterns forgive the rest. Its serious name is **data augmentation**.

The settings: `shift` (pixels), `rotate` (degrees), `zoom` (a share), and `flip=True` to also flip half of the images left to right. Choose them so that a messed image is still the same answer. A cat flipped is still a cat. A 7 turned by 90 degrees isn't a 7 anymore (exercise 3 tries flipping digits).

::: tip `.on()` to test, the layer to learn
`sb.mess_with_it(...).on(data)` messes with a copy of a dataset, once, and returns it: that's how we made `moved`. Inside a brain, the layer messes with every bite, while learning only. The first is for testing, the second for learning.
:::

## Your own images

Your images aren't in `sb.datasets`. They're files, in folders. smolbrain reads them if they're sorted like this, one folder per answer:

```
pets/
    cat/   1.png  2.png  3.png ...
    dog/   1.png  2.png ...
```

To try it without drawing 100 digits, we write some of ours as files first. `sb.to_folder` writes the images of a dataset as PNG files, one folder per answer:

```python
sb.to_folder(later.pick(list(range(100))), "some_digits")
```

That makes the folders `some_digits/0` to `some_digits/9`, with files like `01.png`, `34.png`... (the number is the position in the dataset). Open one with any image viewer: it's a real 28 x 28 picture. Now read them back:

```python
mine = sb.from_folder("some_digits")
sb.peek(mine, 4)
```

```
some_digits: 100 examples of 28 x 28 images, answers one of: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9


                                                                             =%@:
            :*@-                                                          +@@@@@=                    -      -++++
         .*@@@@@*@#***.                  -#@@@+...                       +@@@@@@+                   #%. +%@@@@@@@@-
         @@@@@@@@@@@@@-              .#@@@@@@@@@@@@#.                  -@@@%:.*@@%:                *@@%@@%*-.  .+@@@.
        +@@@@@@#***#@@*            .#@@@@+. .=  .=@@%:                +@@@=   .:%@@+              .@@@@+         .%@+
       .@@@@@*-    *@@*            =@@%-          .%@%               *@@*        +@@:            =@@#.            -@@
      :%@@%-      -@@@.            *@@-            %@%              +@@=          =@*            **@:             +@%
      -@@@.      *@@@+             .#@@@%=        .#@@%             +@%.          :@@.            +@+           .*@@-
      -@@@.    +%@@@+                =@@@@@@@@@@@@@@@%:             +@@%+:   :::*@@@%.            -@@@=:::::+*@@@@@-
      -@@@@+=@@@@@#.                   .-*%@@@@@@@%=.                +@@@@@@@@@@@@@#.              .%@@@@@@@@@@@#:
       :@@@@@@@@@=                                                      :+++@*++.                     -+++++=.
         =%@@#=.

            -> 0                           -> 0                           -> 0                           -> 0
```

The folder names became the answers, in alphabetical order, and the images are sorted the same way (that's why the first 4 are all zeros: `bro.be_wrong_less` shuffles anyway). Does the brain recognize them?

```python
bro.prove_it(mine)
```

```
right 98 times out of 100: 98.0%
(always answering 4 would be right 15.0% of the time)
```

A few things to know:

- **Size.** A brain needs images of one size. If yours differ, `sb.from_folder("pets", size=(64, 64))` stretches them all to 64 x 64. Without `size`, images of different sizes give an error that says so.
- **Colors.** If every image is gray, you get gray images, `(height, width)`. If one has colors, you get colors, `(height, width, 3)`: red, green, blue. `colors=1` or `colors=3` decides for you.
- **Kinds of files.** smolbrain reads PNG files by itself. For JPEG and the others, it asks Pillow, the image library of Python: `pip install pillow`. Without it, the error says so.
- **Pixels** go from 0 (dark) to 1 (bright), like `sb.datasets.digits()`.

::: tip Coming from PyTorch or Keras?
`sb.pattern_finder(32, size=3)` is `Conv2d` / `Conv2D` (also `sb.Conv2d`, `sb.Conv2D`), with `keep_size=True` for `padding="same"` and `step` for `stride`. `sb.shrink(2)` is `MaxPool2d(2)` / `MaxPooling2D(2)` (also `sb.MaxPool2d`). `sb.mess_with_it` is like Keras' `RandomTranslation`, `RandomRotation`, `RandomZoom` and `RandomFlip` in one layer (also `sb.augment`). `sb.from_folder` is torchvision's `ImageFolder`, and `bro.what_it_sees` gives the *feature maps* (also `bro.feature_maps`). One difference with PyTorch: smolbrain puts the maps (colors) **last**, `(examples, height, width, maps)`, like Keras and like image files. PyTorch puts them first.
:::

## Under the hood

- [`core/tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py): `windows()`, the only new operation. Its backward rule is the interesting part: a pixel sits in up to 9 squares of 3 x 3 at once, so it gets the blame of each of them, added up.
- [`layers/conv.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/conv.py): the pattern finder, in about 20 lines of thinking. It puts every square of every image on its own line, the patterns side by side in columns, and does a single `@`: every pattern, at every place, in every image, in one multiplication. That's how real libraries do it too (its serious name is *im2col*).
- [`layers/pooling.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/pooling.py): `shrink` is `windows(2, step=2)`, then `max`. Nothing else.
- [`layers/augment.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/augment.py): to turn an image, it doesn't move the old pixels. For each pixel of the *new* image, it computes where it comes from in the old one (undo the move, the turn, the zoom), and copies the closest pixel. That way, no pixel of the new image is left empty.
- [`data/images.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/images.py): a PNG reader in about 150 lines. A PNG file is a list of chunks; the pixels are squeezed with zlib (which comes with Python), after each line was written as a difference with its neighbors. Reading undoes both. It was checked against Pillow on every kind of PNG.
- [`backend/numpy_backend.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/numpy_backend.py): three new things a backend must do: `windows`, `add_windows` (its opposite, for the blame) and `pick_pixels` (for `mess_with_it`).

## Try it

**1.** In `show_me_inside` above, check the 1,168 numbers of layer 3 and the 25,664 numbers of layer 6 by hand. Then: if the digits were 280 x 280 instead of 28 x 28, which of the two numbers would change?

::: details Answer
Layer 3 has 16 patterns. Each one looks at 3 x 3 squares of the 8 maps coming in: 3 x 3 x 8 = 72 numbers, plus a bias, so 73. And 16 x 73 = **1,168**. Layer 6 is 64 neurons, each connected to the 400 numbers of flatten: 400 x 64 = 25,600, plus 64 biases, **25,664**.

With images 10 times bigger, layer 3 wouldn't change at all: a pattern is 3 x 3, whatever the size of the image, it just slides over more places. Layer 6 would grow a lot, because flatten would give many more numbers. That's why brains that see shrink their maps many times before the neurons.
:::

**2.** Write the pattern that finds **lying** lines, and try it on `standing` and on `lying`.

::: details Answer
Flip the standing pattern: rows become columns.

```python
lying_pattern = pattern.T
print(lying_pattern)
for image in (standing, lying):
    print((image.reshape(1, 5, 5, 1).windows(3).reshape(3, 3, 3, 3) * lying_pattern).sum(axis=(2, 3)))
```

```
numbers([[-1., -1., -1.],
         [ 2.,  2.,  2.],
         [-1., -1., -1.]])
numbers([[0., 0., 0.],
         [0., 0., 0.],
         [0., 0., 0.]])
numbers([[-3., -3., -3.],
         [ 6.,  6.,  6.],
         [-3., -3., -3.]])
```

Nothing on the standing line, and a line of 6 right where the lying line is. Two patterns, two maps: that's a pattern finder with 2 patterns.
:::

**3.** Train the tough brain again, with `sb.mess_with_it(flip=True)`. Is it better or worse on `later`? Ask `where_it_fails` why.

::: details Answer
```python
sb.same_luck(0)
flippy = sb.Brain("flipped digits")
flippy.thinks_with(
    sb.mess_with_it(flip=True),
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
flippy.here_is_stuff(learning)
flippy.be_wrong_less(times=3, quiet=True)
flippy.prove_it(later)
flippy.where_it_fails(later)
```

```
right 11,555 times out of 12,000: 96.3%
(always answering 1 would be right 11.1% of the time)
           guessed
              0     1     2     3     4     5     6     7     8     9
it was  0   1204     3     .     .     1     1     3     .     1     4
        1      .  1320     5     2     3     .     .     4     .     .
        2      1     5  1069    13     1     6    21     2     3     2
        3      .     4     3  1192     .    14     .     2     4     .
        4      1     5     1     .  1125     .     2     6     2     6
        5      1     .    25    21     .  1059     7    21     2     .
        6      2     4    22     .     4     .  1146     .     3     1
        7      4     9     7     5     8     .     2  1190     1     4
        8      6     6     3    18     7     3     9     1  1131     9
        9      7     5     1    31    15     7     .    25     8  1119

most confused:
  9 taken for 3: 31 times
  5 taken for 2: 25 times
  9 taken for 7: 25 times
```

Worse: 96.3% instead of 97.5%. Half of the 5s it learned from were flipped, and a 5 flipped left to right looks a lot like a 2: it now takes 5s for 2s. Same for 3s and 9s, whose flipped shapes don't exist in real digits. Messing with images only helps when the messed image keeps its answer. For digits, no flips. For cats, dogs, or clothes, flip away.
:::

## Recap

- A flat brain sees a list of pixels. Move the digit, and it's lost.
- `sb.pattern_finder(32, size=3)` slides 32 small patterns over the image, and gives a map of where each one is. The same few numbers are used everywhere: few numbers to learn, and a pattern found here is found there too.
- `sb.shrink(2)` keeps the biggest number of each 2 x 2 square: smaller maps, less fussy about places.
- Pattern finders then shrinks, a few times, then `flatten` and neurons: a brain that sees. Its serious name is a **convolutional network** (CNN).
- `bro.what_it_sees(image)` draws the maps.
- `sb.mess_with_it()`, first in the brain, moves, turns and zooms the images while it learns: it gets used to messy images. `.on(data)` makes a messy copy, to test.
- `sb.from_folder("pets")` loads images from folders, one per answer. `sb.to_folder(data, "pets")` writes them.

**Next:** in chapter 9, we look at the **cost** of a brain. How much memory, how much time, and how to do more with less: a memory budget, numbers that take 2 bytes instead of 4, or even 1.
