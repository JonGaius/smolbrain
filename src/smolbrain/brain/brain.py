"""``Brain``: a whole brain, described like a book.

    bro = sb.Brain("zones")
    bro.thinks_with(16)
    bro.answers("top", "left", "right")

    bro.be_wrong_less(points, zones, times=100)
    bro.guess([0.5, -0.5])    # "right"

Or with a dataset (chapter 5):

    bro.here_is_stuff(sb.datasets.flowers())
    bro.be_wrong_less(times=50)

A ``Brain`` is a layer like any other: it runs its layers in order, then a last
layer made for its kind of answer. On top of that, it picks the right judge,
checks the data it gets, and remembers how its training went.

Dictionary, sections 2 and 5.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from smolbrain import layers
from smolbrain.backend import Array, get_backend
from smolbrain.brain import checking, keeping, resources
from smolbrain.brain.inputs import LooksAt, as_looks_at, looks_at_from_data
from smolbrain.brain.keeping import Weight, bytes_per_number, size_in_words
from smolbrain.brain.outputs import (
    Answers,
    LessNoise,
    a_number,
    answers_from_data,
    in_brain_words,
    one_of,
)
from smolbrain.core import Numbers, no_blame, ones, random, zeros
from smolbrain.data import Dataset
from smolbrain.data.graph import Points
from smolbrain.data.text import to_numbers
from smolbrain.efficiency import Budget, Squeezed
from smolbrain.errors import (
    BadDataError,
    NoAnswerError,
    NoDataError,
    WrongJudgeError,
    WrongShapeError,
    WrongThingError,
)
from smolbrain.layers import (
    FuzzyMiddle,
    Layer,
    MakeItFair,
    Neurons,
    WordToNumbers,
    forget_on_purpose,
)
from smolbrain.layers.graph import linked
from smolbrain.observe import Confusion, Diary, Proof
from smolbrain.training import History
from smolbrain.training import be_wrong_less as train_layer
from smolbrain.training import how_wrong as judge_layer
from smolbrain.training.losses import Judge, find_judge
from smolbrain.training.optimizers import OptimizerMaker, find_optimizer

__all__ = ["Brain", "Model"]


class Brain(Layer):
    """A whole brain: what it looks at, how it thinks, what it answers."""

    def __init__(self, name: str = "brain") -> None:
        self.name = name
        #: The layers it thinks with, in order (the answer layer is not in here).
        self.layers: list[Layer] = []
        #: What one example looks like, from ``looks_at()``.
        self.input: LooksAt | None = None
        #: What it answers, from ``answers()``.
        self.output: Answers | None = None
        #: The last layer, made by ``answers()``.
        self.answer_layer: Neurons | None = None
        #: Every round of training so far.
        self.history = History()
        self._judge: Judge | None = None
        self._learns_like: str | OptimizerMaker = "smart_steps"
        self._slow_down = False
        self._calm_down: float | None = None
        self._patience: int | None = None
        self._bites_per_step = 1
        self._seen_shape: tuple[int, ...] | None = None
        self._stuff: Dataset | None = None
        #: Every decision it made, and why: read it with ``why()``.
        self.diary = Diary()
        #: The examples it learned from last, to compare with in ``prove_it()``.
        self._learned_from: tuple[Numbers, object, Dataset | None] | None = None
        #: The file it was last kept in, or opened from.
        self._kept_at: Path | None = None
        #: The names of the numbers ``dont_touch()`` froze.
        self._untouched: set[str] = set()

    # ------------------------------------------------------------ describing it

    def looks_at(self, what: LooksAt | int | tuple[int, ...]) -> None:
        """What one example looks like: ``sb.columns(8)``, ``sb.image(28, 28)``.

        Shortcuts: ``8`` for 8 columns, ``(28, 28)`` for 28 x 28 images.
        Leave it out, and the brain finds out from the first data it learns from.
        """
        self.input = as_looks_at(what)
        self.diary.write("looks", f"it looks at {self.input}: you said so.")

    def thinks_with(self, *layers: Layer | int) -> None:
        """Add layers, in order. Calling it again adds more after them.

        Shortcut: a number is a layer of that many neurons. ``thinks_with(16, 16)``
        is ``thinks_with(sb.neurons(16), sb.neurons(16))``.
        """
        made = [_as_layer(layer) for layer in layers]
        self.layers.extend(made)

    def forget_on_purpose(self, share: float) -> None:
        """Add a layer that forgets ``share`` of its numbers while learning (dropout)."""
        self.layers.append(forget_on_purpose(share))

    def answers(self, *what: Answers | str | list[str]) -> None:
        """What the brain answers: ``sb.one_of(10)``, ``sb.yes_or_no()``, ``sb.a_number()``...

        This adds the last layer, with the right number of neurons and activation,
        and picks the judge. Calling it again replaces the last layer.

        Shortcut: names are one choice among them. ``answers("cat", "dog")`` is
        ``answers(sb.one_of("cat", "dog"))``. Leave it out, and the brain guesses
        from the answers it learns from.
        """
        self.output = _as_answers(what)
        self.answer_layer = self.output.last_layer()
        self.diary.write("answers", f"it answers {self.output}: you said so.")

    # ------------------------------------------------------------ how it learns

    def learns_like(self, how: str | OptimizerMaker) -> None:
        """How it takes its steps: ``"smart_steps"`` (Adam, the default), ``"plain_steps"``..."""
        find_optimizer(how)  # complain now about a wrong name, not at training time
        self._learns_like = how

    def judged_by(self, judge: str | Judge) -> None:
        """Choose the judge yourself. Usually not needed: ``answers()`` picks the right one."""
        self._judge = find_judge(judge)
        if self.output is not None:
            self._fair_judge(self.output)  # complain now, not at training time

    def slow_down_over_time(self, on: bool = True) -> None:
        """Shrink the step size gently, until the last round of each training."""
        self._slow_down = on

    def calm_down(self, limit: float = 1.0) -> None:
        """Never let the blame grow bigger than ``limit`` (gradient clipping)."""
        self._calm_down = limit

    def stop_when_bored(self, patience: int = 3) -> None:
        """Stop training when the loss hasn't improved for ``patience`` rounds."""
        self._patience = patience

    def pretend_bigger_bites(self, times: int = 4) -> None:
        """Take one step every ``times`` bites, their blame added up (gradient accumulation).

        Steps as good as with bites ``times`` bigger, with the memory of one small bite.
        """
        if not isinstance(times, int) or isinstance(times, bool) or times < 1:
            raise WrongShapeError(
                f"pretend_bigger_bites() takes a number of bites per step, from 1. got {times!r}.",
                try_this="bro.pretend_bigger_bites(4): one step every 4 bites",
            )
        self._bites_per_step = times

    def dont_touch(self, *layers: Layer | list[Layer]) -> None:
        """These layers stop learning: their numbers stay as they are. None given: all.

        ``bro.dont_touch(bro.layers[:-1])``: every layer but the last one. The
        numbers of the answer layer are touched only if it is given, or if none is.
        """
        chosen = _flat_layers(layers) or [*self.layers, *_answer(self)]
        ids = {id(n) for layer in chosen for n in layer.what_it_knows().values()}
        for name, numbers in self.what_it_knows().items():
            if id(numbers) in ids and numbers.blame_me:
                numbers.blame_me = False
                self._untouched.add(name)
        self.diary.write(
            "untouched",
            f"{len(self._untouched)} groups of its numbers don't learn anymore: "
            "you said dont_touch().",
        )

    def touch_again(self) -> None:
        """Every layer frozen by ``dont_touch()`` learns again."""
        known = self.what_it_knows()
        for name in self._untouched:
            numbers = known.get(name)
            if numbers is not None and not isinstance(numbers, Squeezed):
                numbers.blame_me = True
        self._untouched = set()
        self.diary.forget("untouched")

    #: Serious aliases.
    freeze = dont_touch
    unfreeze = touch_again

    def here_is_stuff(self, data: Dataset) -> None:
        """The data to learn from. Then ``be_wrong_less()`` needs nothing else."""
        if not isinstance(data, Dataset):
            raise WrongThingError(
                f"here_is_stuff() needs a dataset, got {type(data).__name__}.",
                try_this="sb.from_lists(inputs, answers), sb.from_csv(...), "
                "or sb.datasets.flowers()",
            )
        self._stuff = data

    def be_wrong_less(
        self,
        inputs: object = None,
        answers: object = None,
        *,
        times: int = 10,
        step: float | None = None,
        carefully: bool = False,
        bite_size: int | None = None,
        check_with: Dataset | None = None,
        quiet: bool = False,
    ) -> History:
        """Learn, ``times`` rounds. See chapter 3.

        The data comes from ``here_is_stuff()``, or is given here: a dataset, or
        inputs and answers. The judge comes from ``answers()``, and the other settings
        from ``learns_like()``, ``calm_down()``, ``stop_when_bored()``...

        Without ``bite_size``, the brain learns from all the examples at once, or
        from bites of 32 when there are more than 1,000 examples.

        ``check_with``: a dataset the brain does *not* learn from. After each
        round, it is measured on it too, to see if it's memorizing (chapter 6).
        """
        if resources.is_squeezed(self) and not self._learns_despite_squeezed():
            raise WrongThingError(
                f'brain "{self.name}" is squeezed: it can answer, but not learn anymore. its '
                "weights are rounded, and rounding has no blame.",
                try_this="learn first, then squeeze. keep a copy before squeezing: "
                "bro.keep(file), then bro.squeeze()",
            )
        x, y, dataset = self._data_for(inputs, answers, "be_wrong_less")
        output = self._guess_what_is_missing(x, y, dataset, quiet)
        if output.copies_input:
            y, dataset_words = x, None  # the right answer is the example itself
        else:
            dataset_words = dataset
        self._check_nothing_is_missing(x, dataset)
        if isinstance(x, Points):
            bite_size = x.shape[0]  # a graph is learned whole: neighbors can't be cut apart
        self._note_bites(x.shape[0], bite_size)
        if bite_size is None and x.shape[0] > AUTO_BITES_ABOVE:
            bite_size = AUTO_BITE_SIZE
        check = None
        if check_with is not None:
            check_answers = (
                check_with.inputs
                if output.copies_input
                else in_brain_words(check_with.answers, check_with)
            )
            check = (check_with.inputs, output.prepare(check_answers))
        history = train_layer(
            self,
            x,
            output.prepare(in_brain_words(y, dataset_words)),
            times=times,
            judged_by=self._fair_judge(output),
            learns_like=self._learns_like,
            step=step,
            carefully=carefully,
            bite_size=bite_size,
            calm_down=self._calm_down,
            slow_down_over_time=self._slow_down,
            stop_when_bored=self._patience,
            check_with=check,
            pretend_bigger_bites=self._bites_per_step,
            quiet=quiet,
        )
        self.history.losses.extend(history.losses)
        self.history.check_losses.extend(history.check_losses)
        self.history.stopped_early = history.stopped_early
        self._learned_from = (x, y, dataset)
        self._note_training(self.history)
        return history

    def how_wrong(self, inputs: object = None, answers: object = None) -> float:
        """How wrong the brain is on some examples, without learning anything."""
        x, y, dataset = self._data_for(inputs, answers, "how_wrong")
        output = self._needs_answers()
        right = x if output.copies_input else in_brain_words(y, dataset)
        return judge_layer(
            self,
            x,
            output.prepare(right),
            judged_by=self._fair_judge(output),
        )

    def get_to_know(self, inputs: Numbers) -> None:
        """Let the layers that need it see all the training data once (``make_it_fair``)."""
        chain = [*self.layers, *([self.answer_layer] if self.answer_layer else [])]
        curious = [i for i, layer in enumerate(chain) if _wants_to_know(layer)]
        if not curious:
            return
        x = inputs
        graph = inputs.graph.mix if isinstance(inputs, Points) else None
        with no_blame(), linked(graph) if graph is not None else nullcontext():
            for layer in chain[: curious[-1] + 1]:
                layer.get_to_know(x)
                x = layer(x)
        if any(isinstance(layer, MakeItFair) for layer in chain):
            self.diary.write(
                "fair",
                f"make_it_fair learned the average and spread of each input from the "
                f"{inputs.shape[0]:,} examples it learned from, once, before learning.",
            )

    # ------------------------------------------------------------ using it

    def think(self, x: Numbers) -> Numbers:
        output = self._needs_answers()
        assert self.answer_layer is not None
        single = self._is_one_example(x)
        if single:
            x = x.reshape(1, *x.shape)
        self._check_examples(x)
        output.sees(tuple(x.shape[1:]))
        x = output.before_thinking(x)
        self._knows_its_words()
        if isinstance(x, Points):
            # Points of a graph (chapter 16): think about every point at once, so each
            # one can hear from its neighbors, then keep the rows that were asked for.
            graph, rows = x.graph, Numbers(x.rows, dtype="int64")
            with linked(graph.mix):
                everyone = self._through_layers(graph.points)
            return everyone[rows]
        x = self._through_layers(x)
        return x.reshape(*x.shape[1:]) if single else x

    def _through_layers(self, x: Numbers) -> Numbers:
        assert self.answer_layer is not None
        for layer in [*self.layers, self.answer_layer]:
            x = layer(x)
        return x

    def guess(self, x: object) -> Any:
        """The brain's answer for one example, or a list of answers for many.

        The answer is in the brain's own words: a choice (or its name) for
        ``one_of``, ``True``/``False`` for ``yes_or_no``, a number for ``a_number``.
        """
        output = self._needs_answers()
        x = self._read(x)
        single = self._is_one_example(x)
        with no_blame():
            outputs = self(x.reshape(1, *x.shape) if single else x)
        guesses = output.read(outputs)
        return guesses[0] if single else guesses

    #: Serious alias of :meth:`guess`.
    predict = guess

    def copies_of(self, data: Dataset) -> Dataset:
        """The brain's copy of each example of ``data``, with the same answers (chapter 15).

        For a brain that answers ``sb.itself()``. Returns a dataset, to ``sb.peek()`` at
        next to the original.
        """
        output = self._needs_answers()
        if not output.copies_input:
            raise WrongThingError(
                f"copies_of() is for a brain that copies itself, but this one answers {output}.",
                try_this="bro.answers(sb.itself()), or bro.guess(data) for its answers",
            )
        if not isinstance(data, Dataset):
            raise WrongThingError(
                f"copies_of() needs a dataset, got {type(data).__name__}.",
                try_this="bro.copies_of(data.pick(range(4))): the first 4 examples",
            )
        with no_blame():
            copies = self(data.inputs)
        return Dataset(
            copies,
            data.answers,
            name=f"copies of {data.name}",
            columns=data.columns,
            answer_name=data.answer_name,
            choices=data.choices,
            answers_are_numbers=data.answers_are_numbers,
        )

    #: Serious alias of :meth:`copies_of`.
    reconstruct = copies_of

    def dream(self, count: int = 8, *, every: int | None = None) -> Dataset:
        """``count`` new examples, invented: nobody showed them to the brain.

        Two kinds of brains can dream. With a ``sb.fuzzy_middle()`` (chapter 15),
        random points of its middle go through the layers after it. With
        ``sb.less_noise()`` (chapter 17), it starts from pure noise and cleans it,
        one level of noise at a time; ``every=25`` also gives the dreams every 25
        steps along the way, to watch them appear. Returns a dataset, to
        ``sb.peek()`` at.
        """
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise WrongShapeError(
                f"dream() needs how many examples to invent, at least 1. got {count!r}.",
                try_this="bro.dream(8)",
            )
        if isinstance(self.output, LessNoise):
            return self._dream_by_cleaning(self.output, count, every)
        if every is not None:
            raise WrongThingError(
                "dream(every=...) shows the steps of a brain that takes noise away, but "
                f'brain "{self.name}" dreams in one step.',
                try_this="bro.dream(8), without every=",
            )
        middle = next(
            (i for i, layer in enumerate(self.layers) if isinstance(layer, FuzzyMiddle)), None
        )
        if middle is None:
            raise WrongThingError(
                f'brain "{self.name}" has no fuzzy middle to dream from. a plain middle has '
                "holes between the examples it saw: random numbers there give mush.",
                try_this="build it with one: bro.thinks_with(..., sb.fuzzy_middle(8), ...), "
                "and bro.answers(sb.itself()). or bro.answers(sb.less_noise())",
            )
        fuzzy = self.layers[middle]
        assert isinstance(fuzzy, FuzzyMiddle)
        if fuzzy.average.weights is None or self.answer_layer is None:
            raise NoDataError(
                f'brain "{self.name}" has never learned: its dreams would be noise.',
                try_this="bro.be_wrong_less(data) first",
            )
        x = fuzzy.dream(count)
        with no_blame():
            for layer in [*self.layers[middle + 1 :], self.answer_layer]:
                x = layer(x)
        self.diary.write(
            "dream",
            f"it dreamed {count} example{'s' * (count != 1)}: random points of its fuzzy "
            f"middle ({fuzzy.size} numbers), through the layers after it.",
        )
        return Dataset(x, zeros(count), name="dreams", choices=["dream"])

    def _dream_by_cleaning(self, output: LessNoise, count: int, every: int | None) -> Dataset:
        """Start from pure noise; at each level, guess the clean image, and step towards it."""
        if output.shape is None or self.answer_layer is None or self.answer_layer.weights is None:
            raise NoDataError(
                f'brain "{self.name}" has never learned: it can\'t take noise away yet.',
                try_this="bro.be_wrong_less(data) first",
            )
        if every is not None and (
            not isinstance(every, int) or isinstance(every, bool) or every < 1
        ):
            raise WrongShapeError(
                f"every= is a number of steps, at least 1. got {every!r}.",
                try_this=f"bro.dream({count}, every={max(1, output.steps // 4)})",
            )
        backend = get_backend()
        x = random(count, *output.shape).data  # pure noise, between about -2 and 2
        kept: list[Array] = []
        names: list[str] = []
        with no_blame():
            for done, level in enumerate(reversed(range(output.steps))):
                if every is not None and done % every == 0:
                    kept.append((backend.where(x < -1, -1.0, backend.where(x > 1, 1.0, x)) + 1) / 2)
                    names.append(f"{done} steps")
                guess = self._through_layers(output.with_levels(Numbers(x), [level] * count))
                clean = guess.data * 2 - 1  # its guess of the clean image, from -1 to 1
                added, left = output.added[level], output.left[level]
                before = output.left[level - 1] if level > 0 else 1.0
                # One step back: part of the way from the noisy image to its guess.
                x = (before**0.5 * added / (1 - left)) * clean + (
                    (1 - added) ** 0.5 * (1 - before) / (1 - left)
                ) * x
                if level > 0:
                    spread = ((1 - before) / (1 - left) * added) ** 0.5
                    x = x + spread * random(count, *output.shape).data
        final = (backend.where(x < -1, -1.0, backend.where(x > 1, 1.0, x)) + 1) / 2
        kept.append(final)
        names.append(f"{output.steps} steps")
        self.diary.write(
            "dream",
            f"it dreamed {count} example{'s' * (count != 1)}: from pure noise, taking a bit "
            f"of it away {output.steps} times.",
        )
        if every is None:
            return Dataset(Numbers(final), zeros(count), name="dreams", choices=["dream"])
        steps = [i for i in range(len(kept)) for _ in range(count)]
        return Dataset(
            Numbers(backend.join(kept, 0)),
            Numbers(steps),
            name="dreams, step by step",
            choices=names,
        )

    #: Serious alias of :meth:`dream`.
    sample = dream

    # ------------------------------------------------------------ checking it

    def prove_it(self, data: Dataset, *, quiet: bool = False) -> Proof:
        """Test the brain on examples it never learned from: how often it's right.

        Prints the score, next to the score of a lazy brain that always gives the
        most common answer. Warns if the brain did much better on what it learned
        from: it memorized.
        """
        return checking.prove_it(self, data, quiet=quiet)

    def how_sure(self, x: object) -> Any:
        """How sure it is of each possible answer, for one example or many."""
        return checking.how_sure(self, x)

    def where_it_fails(self, data: Dataset, *, quiet: bool = False) -> Confusion:
        """A table of what it confuses with what (the confusion matrix)."""
        return checking.where_it_fails(self, data, quiet=quiet)

    def worst_guesses(self, data: Dataset, count: int = 5, *, quiet: bool = False) -> Dataset:
        """The examples it got most wrong: draws them, and returns them as a dataset."""
        return checking.worst_guesses(self, data, count, quiet=quiet)

    def what_it_looks_at(self, example: object, *, quiet: bool = False) -> Numbers:
        """Which parts of one example mattered most for its answer (a saliency map)."""
        return checking.what_it_looks_at(self, example, quiet=quiet)

    def what_it_sees(
        self, example: object, *, layer: int | None = None, quiet: bool = False
    ) -> Numbers:
        """The maps of a pattern finder for one image: where it found each pattern."""
        return checking.what_it_sees(self, example, layer=layer, quiet=quiet)

    def who_looks_at_whom(
        self,
        sentence: object,
        *,
        layer: int | None = None,
        head: int | None = None,
        quiet: bool = False,
    ) -> Numbers:
        """For one sentence: how much each word looked at each word, in an attention layer."""
        return checking.who_looks_at_whom(self, sentence, layer=layer, head=head, quiet=quiet)

    #: Serious alias of :meth:`who_looks_at_whom`.
    attention_map = who_looks_at_whom

    def show_progress(self, *, picture: bool = False) -> Any:
        """Draw how wrong it was, round after round. ``picture=True`` uses matplotlib."""
        return checking.show_progress(self, picture=picture)

    def why(self) -> str:
        """Every decision it made by itself, and why."""
        return checking.why(self)

    #: Serious aliases.
    evaluate = prove_it
    predict_proba = how_sure
    confusion_matrix = where_it_fails
    top_errors = worst_guesses
    saliency_map = what_it_looks_at
    feature_maps = what_it_sees
    plot_history = show_progress
    explain = why

    # ------------------------------------------------------------ keeping it

    def keep(self, file: str | Path, *, quiet: bool = False) -> Path:
        """Write the whole brain to a ``.smol`` file. ``sb.open(file)`` brings it back.

        The file holds its numbers, and the words to build it again: its layers,
        what it answers, its settings, its history and its diary. Not its data.
        """
        return keeping.keep(self, file, quiet=quiet)

    def weigh(self) -> Weight:
        """How many numbers the brain holds, and how much room they take, in memory and on disk."""
        return keeping.weigh(self)

    #: Serious aliases.
    save = keep
    size = weigh

    # ------------------------------------------------------------ what it costs

    def budget(
        self, data: Dataset | None = None, *, bite_size: int | None = None, quiet: bool = False
    ) -> Budget:
        """How much memory learning will take, before it starts (chapter 9)."""
        return resources.budget(self, data, bite_size=bite_size, quiet=quiet)

    def squeeze(self, bits: int = 8, *, quiet: bool = False) -> None:
        """Keep its weights in 16 or 8 bits: 2 or 4 times less room. It can't learn after."""
        resources.squeeze(self, bits, quiet=quiet)

    def fit_in(self, size: str | int, *, quiet: bool = False) -> int:
        """Squeeze it just enough to fit in ``size`` ("64KB", "4GB"). Returns the bits used."""
        return resources.fit_in(self, size, quiet=quiet)

    #: Serious aliases.
    estimate_memory = budget
    quantize = squeeze
    gradient_accumulation = pretend_bigger_bites

    def show_me_inside(self) -> None:
        """Print the layers, how many numbers each one learns, and the brain's size."""
        print(_inside(self))

    def __repr__(self) -> str:
        looks = f"looks at {self.input}" if self.input else "looks at ?"
        answers = f"answers {self.output}" if self.output else "answers ?"
        count = len(self.layers)
        return f'Brain("{self.name}": {looks}, {count} layer{"s" * (count != 1)}, {answers})'

    # ------------------------------------------------------------ checks

    def _learns_despite_squeezed(self) -> bool:
        """True for brains whose squeezed numbers have little changes next to them (QLoRA)."""
        return False

    def _own_recipe(self) -> dict[str, Any]:
        """What a kind of brain adds to its recipe, to be built again (``sb.Blabber``...)."""
        return {}

    def _guess_what_is_missing(
        self, inputs: Numbers, answers: object, dataset: Dataset | None, quiet: bool
    ) -> Answers:
        """Before learning: what it looks at and what it answers, if nobody said."""
        guessed: list[str] = []
        source = f"from the {dataset.name} data" if dataset else "guessed from the data"
        why = (
            f"the {dataset.name} data says so"
            if dataset
            else "guessed from the data it learned from"
        )
        if self.input is None:
            vocabulary = dataset.vocabulary if dataset is not None else None
            self.input = looks_at_from_data(tuple(inputs.shape[1:]), vocabulary)
            if self.input is not None:
                guessed.append(f"looks at {self.input}")
                self.diary.write("looks", f"it looks at {self.input}: {why}.")
        if self.output is None:
            self.output = _answers_of(dataset) if dataset else answers_from_data(answers)
            self.answer_layer = self.output.last_layer()
            guessed.append(f"answers {self.output}")
            self.diary.write("answers", f"it answers {self.output}: {why}.")
        if guessed and not quiet:
            print(f'brain "{self.name}" {" and ".join(guessed)} ({source})')
        return self.output

    def _data_for(
        self, inputs: object, answers: object, method: str
    ) -> tuple[Numbers, object, Dataset | None]:
        """The inputs and answers to use: given here, as a dataset, or from here_is_stuff()."""
        if isinstance(inputs, Dataset):
            return inputs.inputs, inputs.answers, inputs
        if inputs is None and self._stuff is not None:
            return self._stuff.inputs, self._stuff.answers, self._stuff
        if inputs is None:
            raise NoDataError(
                f"{method}... with what? the brain has no data.",
                try_this=f"bro.here_is_stuff(data) first, or bro.{method}(inputs, answers)",
            )
        if answers is None and self.output is not None and self.output.copies_input:
            return _as_numbers(inputs), inputs, None  # the answers are the examples
        if answers is None:
            raise NoDataError(
                f"{method}() got examples, but not their right answers.",
                try_this=f"bro.{method}(inputs, answers), or give a dataset",
            )
        return _as_numbers(inputs), answers, None

    def _check_nothing_is_missing(self, inputs: Numbers, dataset: Dataset | None) -> None:
        first = self.layers[0] if self.layers else None
        if isinstance(first, MakeItFair) and first.fill_missing:
            return
        backend = get_backend()
        # A missing number (NaN) makes any sum it's in missing too. So: one sum of
        # everything, without copying anything. Only if it's missing, look closer.
        with backend.quiet_overflow():
            total = backend.sum(inputs.data, None, False)
            if not backend.to_python(backend.is_missing(total)):
                return
            per_row = backend.sum(inputs.data, tuple(range(1, len(inputs.shape))), False)
        flagged = backend.to_python(backend.is_missing(per_row))
        for example, maybe in enumerate(flagged):
            row = backend.take(inputs.data, backend.array([example], "int64"))
            missing_row = backend.to_python(backend.is_missing(row))[0]
            if maybe and _any_true(missing_row):
                break
        else:
            return  # huge numbers adding up to "inf - inf": not missing values
        where = ""
        if dataset is not None and dataset.columns and len(inputs.shape) == 2:
            where = f' in "{dataset.columns[missing_row.index(True)]}"'
        raise BadDataError(
            f"example {example} (counting from 0) has a missing value{where}.",
            try_this="start with sb.make_it_fair(fill_missing=True): "
            "bro.thinks_with(sb.make_it_fair(fill_missing=True), ...)",
        )

    def _note_bites(self, count: int, bite_size: int | None) -> None:
        if bite_size is not None:
            line = f"it learns in bites of {bite_size}: you said so."
        elif count > AUTO_BITES_ABOVE:
            line = (
                f"it learns in bites of {AUTO_BITE_SIZE}: {count:,} examples are more than "
                f"{AUTO_BITES_ABOVE:,}, too many to learn from all at once."
            )
        else:
            line = f"it learns from all {count:,} examples at once: few enough."
        if self._bites_per_step > 1:
            line += (
                f" it takes one step every {self._bites_per_step} bites "
                "(pretend_bigger_bites): you said so."
            )
        self.diary.write("bites", line)

    def _note_training(self, history: History) -> None:
        if not history.losses:
            return
        early = ", then stopped: it was bored" if history.stopped_early else ""
        check = (
            f" ({history.check_losses[-1]:.4f} on the check data)" if history.check_losses else ""
        )
        self.diary.write(
            "training",
            f"it trained {history.rounds} round{'s' * (history.rounds != 1)}: wrong by "
            f"{history.first:.4f} at first, {history.last:.4f} at the end{check}{early}.",
        )

    def _needs_answers(self) -> Answers:
        if self.output is None:
            raise NoAnswerError(
                f'brain "{self.name}" knows how to look and think, but not what to answer.',
                try_this="bro.answers(sb.one_of(10)), sb.yes_or_no() or sb.a_number()",
            )
        return self.output

    def _fair_judge(self, output: Answers) -> Judge:
        judge = self._judge or output.judge
        if judge not in output.fair_judges and _is_smolbrain_judge(judge):
            fair = ", ".join(f'"{j.__name__}"' for j in output.fair_judges)
            raise WrongJudgeError(
                f"{judge.__name__} can't judge a brain that answers {output}.",
                try_this=f"judged_by({fair.split(', ')[0]}), or leave judged_by() out: "
                "the brain picks the right judge itself",
            )
        return judge

    def _knows_its_words(self) -> None:
        """A brain that reads sentences gives its word tables one row per word it knows."""
        vocabulary = self.input.vocabulary if self.input is not None else None
        if vocabulary is None:
            return
        for layer in self.layers:
            if isinstance(layer, WordToNumbers) and layer.weights is None:
                layer._build(len(vocabulary))

    def _read(self, x: object) -> Numbers:
        """Examples as numbers: a dataset, numbers, lists, or sentences in plain text."""
        if isinstance(x, Dataset):
            return x.inputs
        vocabulary = self.input.vocabulary if self.input is not None else None
        is_text = isinstance(x, str) or (
            isinstance(x, (list, tuple)) and bool(x) and all(isinstance(t, str) for t in x)
        )
        if is_text and vocabulary is not None:
            assert self.input is not None
            numbers = to_numbers(
                x,  # type: ignore[arg-type]
                vocabulary,
                self.input.shape[0],
                advice=f"shorter sentences: this brain reads {self.input.shape[0]} words at most",
                stacklevel=4,
            )
            return numbers.reshape(-1) if isinstance(x, str) else numbers
        if is_text:
            raise WrongThingError(
                f'brain "{self.name}" got text, but it doesn\'t read sentences.',
                try_this="learn from sentences first: sb.from_sentences(...) makes a dataset",
            )
        return _as_numbers(x)

    def _is_one_example(self, x: Numbers) -> bool:
        if self.input is not None:
            return x.shape == self.input.shape
        return len(x.shape) == 1

    def _check_examples(self, x: Numbers) -> None:
        example = tuple(x.shape[1:])
        if self.input is not None and len(x.shape) == len(self.input.shape):
            raise WrongShapeError(  # one example on its own, but the wrong size
                f'brain "{self.name}" looks at {self.input}, but got one example '
                f"of shape {x.shape}, instead of {self.input.shape}.",
                try_this="check the example, or change bro.looks_at()",
            )
        if self.input is not None and example != self.input.shape:
            raise WrongShapeError(
                f'brain "{self.name}" looks at {self.input}, but got examples of shape {example}.',
                try_this="check the shape of your data, or change bro.looks_at()",
            )
        self._seen_shape = example


#: Serious alias of :class:`Brain`.
Model = Brain

#: Above this many examples, the brain learns in bites of :data:`AUTO_BITE_SIZE`.
AUTO_BITES_ABOVE = 1_000
AUTO_BITE_SIZE = 32


# ---------------------------------------------------------------- helpers


def _as_numbers(data: object) -> Numbers:
    return data if isinstance(data, Numbers) else Numbers(data)


def _answers_of(dataset: Dataset) -> Answers:
    """What a brain should answer, from what the dataset says its answers are."""
    if isinstance(dataset.choices, int):
        return one_of(dataset.choices)
    if dataset.choices is not None:
        return one_of(*dataset.choices)
    if dataset.answers_are_numbers:
        columns = dataset.answers.shape[1] if len(dataset.answers.shape) == 2 else 1
        return a_number(columns)
    return answers_from_data(dataset.answers)


def _flat_layers(layers: tuple[Layer | list[Layer], ...]) -> list[Layer]:
    found: list[Layer] = []
    for item in layers:
        items = item if isinstance(item, (list, tuple)) else [item]
        for layer in items:
            if not isinstance(layer, Layer):
                raise WrongThingError(
                    f"dont_touch() takes layers, got {type(layer).__name__}.",
                    try_this="bro.dont_touch(bro.layers[:-1]): every layer but the last one",
                )
            found.append(layer)
    return found


def _answer(bro: Brain) -> list[Layer]:
    return [] if bro.answer_layer is None else [bro.answer_layer]


def _wants_to_know(layer: Layer) -> bool:
    return type(layer).get_to_know is not Layer.get_to_know


def _any_true(row: object) -> bool:
    if isinstance(row, list):
        return any(_any_true(item) for item in row)
    return bool(row)


def _as_layer(layer: object) -> Layer:
    if isinstance(layer, Layer):
        return layer
    if isinstance(layer, int) and not isinstance(layer, bool):
        return Neurons(layer)
    if isinstance(layer, type) and issubclass(layer, Layer):
        maker = re.sub(r"(?<!^)(?=[A-Z])", "_", layer.__name__).lower()  # ForgetOnPurpose
        made_with = f"sb.{maker}(...)" if hasattr(layers, maker) else f"{layer.__name__}(...)"
        hint = f"a layer is made with brackets: {made_with}"
    elif callable(layer):
        hint = "activations go inside neurons: sb.neurons(16, then=sb.squash01)"
    else:
        hint = "a number of neurons, like 16, or layers like sb.neurons(16), sb.flatten()..."
    raise WrongThingError(f"thinks_with() needs layers, got {layer!r}.", try_this=hint)


def _as_answers(what: tuple[Answers | str | list[str], ...]) -> Answers:
    if len(what) == 1 and isinstance(what[0], Answers):
        return what[0]
    if len(what) == 1 and isinstance(what[0], list):
        what = tuple(what[0])  # answers(["cat", "dog"]) works too
    names = [name for name in what if isinstance(name, str)]
    if what and len(names) == len(what):
        return one_of(*names)
    raise WrongThingError(
        f"answers() needs a kind of answer, or the names of the choices. got {what!r}.",
        try_this='bro.answers("cat", "dog"), sb.yes_or_no(), sb.some_of(5) or sb.a_number()',
    )


def _is_smolbrain_judge(judge: Judge) -> bool:
    """Our own judges are checked; a judge you wrote yourself is trusted."""
    return getattr(judge, "__module__", "") == "smolbrain.training.losses"


def _inside(brain: Brain) -> str:
    """The text printed by ``show_me_inside()``."""
    shape = brain.input.shape if brain.input else brain._seen_shape
    layers: list[Layer] = list(brain.layers)
    if brain.answer_layer is not None:
        layers.append(brain.answer_layer)

    # Push one example of zeros through, to build the layers and see what each gives.
    gives: list[str] = ["?"] * len(layers)
    brain._knows_its_words()
    if shape is not None:
        x = zeros(1, *shape)
        if brain.output is not None:
            brain.output.sees(tuple(shape))
            x = brain.output.before_thinking(x)
        # One lonely point, if it's a graph brain: its own only neighbor.
        with no_blame(), linked(ones(1, 1)):
            for i, layer in enumerate(layers):
                x = layer(x)
                gives[i] = " x ".join(str(size) for size in x.shape[1:])

    rows = [("", "layer", "gives", "numbers")]
    total, room = 0, 0
    for i, layer in enumerate(layers, start=1):
        numbers = [*layer.learnable(), *_squeezed_in(layer)]
        built = getattr(layer, "weights", True) is not None
        count = sum(n.size for n in numbers)
        total += count
        room += sum(_room(n) for n in numbers)
        rows.append((str(i), repr(layer), gives[i - 1], f"{count:,}" if built else "?"))

    widths = [max(len(row[c]) for row in rows) for c in range(4)]
    table = [
        f"  {row[0]:>{widths[0]}}  {row[1]:<{widths[1]}}  {row[2]:<{widths[2]}}  "
        f"{row[3]:>{widths[3]}}".rstrip()
        for row in rows
    ]
    squeezed = resources.is_squeezed(brain)
    looks = brain.input or "?"
    answers = brain.output or "?"
    judge = brain._judge or (brain.output.judge if brain.output else None)
    how = brain._learns_like if isinstance(brain._learns_like, str) else "your own steps"
    lines = [
        f'brain "{brain.name}": looks at {looks}, answers {answers}',
        "",
        *table,
        "",
        f"  {total:,} numbers {'squeezed' if squeezed else 'to learn'}, {size_in_words(room)}",
        f"  judged by {judge.__name__ if judge else '?'}, learns like {how}",
    ]
    return "\n".join(lines)


def _squeezed_in(layer: Layer) -> list[Numbers]:
    """The squeezed numbers of a layer: they aren't learned, but they're its weights."""
    from smolbrain.efficiency import Squeezed

    return [n for n in layer.what_it_knows().values() if isinstance(n, Squeezed)]


def _room(numbers: Numbers) -> int:
    from smolbrain.efficiency import Squeezed

    if isinstance(numbers, Squeezed):
        return numbers.nbytes
    return numbers.size * bytes_per_number(numbers.dtype)
