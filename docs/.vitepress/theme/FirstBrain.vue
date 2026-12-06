<script setup lang="ts">
// A first brain, on the home page: the program, and what it printed on a real run.
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

const { lang } = useData()

const english = {
  title: 'A first brain, in 11 lines',
  file: 'digits.py',
  code: `import smolbrain as sb

digits = sb.datasets.digits()
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=3)
bro.prove_it(later)`,
  printed: 'what it printed',
  score: 'right answers',
  more: 'This is chapters 2 to 6 of the book',
  link: '/book/',
}

const french = {
  title: 'Un premier cerveau, en 11 lignes',
  file: 'chiffres.py',
  code: `import smolbrain.fr as sb

chiffres = sb.datasets.chiffres()
sb.meme_chance(0)
apprendre, plus_tard = sb.diviser(chiffres, garder_pour_plus_tard=0.2)

bro = sb.Cerveau("chiffres")
bro.reflechit_avec(sb.aplatir(), 128)
bro.voila_des_trucs(apprendre)
bro.se_tromper_moins(fois=3)
bro.prouve_le(plus_tard)`,
  printed: 'ce que ça a affiché',
  score: 'bonnes réponses',
  more: "C'est le livre, des chapitres 2 à 6",
  link: '/fr/livre/',
}

// what the program printed (the same in both languages: smolbrain prints in English)
const output = [
  'brain "digits" looks at 28 x 28 images and answers one of 10 choices (from the digits data)',
  'round 1/3  wrong by 0.2505',
  'round 2/3  wrong by 0.1639',
  'round 3/3  wrong by 0.1463',
  'right 11,448 times out of 12,000: 95.4%',
  '(always answering 1 would be right 11.1% of the time)',
]

const words = computed(() => (lang.value.startsWith('fr') ? french : english))
const shown = computed(() =>
  lang.value.startsWith('fr') ? output.map((line) => line.replace('"digits"', '"chiffres"')) : output,
)

/** a little coloring: strings, numbers, keywords, and smolbrain's names */
function paint(line: string): { text: string; kind: string }[] {
  const pieces: { text: string; kind: string }[] = []
  const pattern = /("[^"]*")|\b(import|as)\b|\b(\d+(?:\.\d+)?)\b|(sb\.[A-Za-z_.]+|\.[a-z_]+(?=\())/g
  let last = 0
  for (const m of line.matchAll(pattern)) {
    if (m.index! > last) pieces.push({ text: line.slice(last, m.index), kind: '' })
    const kind = m[1] ? 'str' : m[2] ? 'kw' : m[3] ? 'num' : 'fn'
    pieces.push({ text: m[0], kind })
    last = m.index! + m[0].length
  }
  if (last < line.length) pieces.push({ text: line.slice(last), kind: '' })
  return pieces
}

const filled = Math.round(95.4 / 5) // one pixel for every 5%
</script>

<template>
  <section class="first-brain">
    <h2 class="heading">{{ words.title }}</h2>
    <div class="window">
      <div class="bar">
        <i /><i /><i />
        <span>{{ words.file }}</span>
      </div>
      <pre class="code"><code><template v-for="(line, n) in words.code.split('\n')" :key="n"><span v-for="(p, k) in paint(line)" :key="k" :class="p.kind">{{ p.text }}</span>
</template></code></pre>
      <div class="bar small">
        <span>{{ words.printed }}</span>
      </div>
      <pre class="output"><code><template v-for="(line, n) in shown" :key="n"><span :style="{ animationDelay: `${200 + n * 220}ms` }" :class="{ win: line.startsWith('right') }">{{ line }}</span>
</template></code></pre>
      <div class="score" :aria-label="`95.4% ${words.score}`">
        <span v-for="n in 20" :key="n" :class="{ on: n <= filled }" :style="{ animationDelay: `${1500 + n * 40}ms` }" />
        <b>95.4%</b>
        <em>{{ words.score }}</em>
      </div>
    </div>
    <p class="more">
      <a :href="withBase(words.link)">{{ words.more }} →</a>
    </p>
  </section>
</template>

<style scoped>
.first-brain {
  max-width: 1152px;
  margin: 0 auto;
  padding: 24px 24px 56px;
}

@media (min-width: 640px) {
  .first-brain {
    padding: 24px 48px 64px;
  }
}

@media (min-width: 960px) {
  .first-brain {
    padding: 24px 64px 72px;
  }
}

.heading {
  font-family: 'Pixelify Sans', var(--vp-font-family-mono);
  font-weight: 600;
  font-size: 26px;
  margin-bottom: 20px;
  color: var(--vp-c-text-1);
}

.window {
  border: 2px solid var(--vp-c-text-1);
  background: var(--vp-c-bg-alt);
  box-shadow: 8px 8px 0 #e4577a;
}

.bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 12px;
  border-bottom: 2px solid var(--vp-c-text-1);
  font-family: var(--vp-font-family-mono);
  font-size: 13px;
  color: var(--vp-c-text-2);
}

.bar i {
  width: 10px;
  height: 10px;
  background: var(--vp-c-text-3);
}

.bar i:first-child {
  background: #e4577a;
}

.bar span {
  margin-left: 8px;
}

.bar.small {
  border-top: 2px solid var(--vp-c-text-1);
}

.bar.small span {
  margin-left: 0;
}

pre {
  margin: 0;
  padding: 16px 20px;
  overflow-x: auto;
  font-family: var(--vp-font-family-mono);
  font-size: 14px;
  line-height: 1.7;
}

.code {
  color: var(--vp-c-text-1);
}

.kw {
  color: var(--vp-c-brand-1);
  font-weight: 700;
}

.str {
  color: #2f9e6e;
}

.dark .str {
  color: #7fd1a8;
}

.num {
  color: #c27c0e;
}

.dark .num {
  color: #f0b45a;
}

.fn {
  color: var(--vp-c-brand-1);
}

.output {
  color: var(--vp-c-text-2);
}

.output span {
  display: inline-block;
  animation: slide-in 0.45s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

.output .win {
  color: var(--vp-c-text-1);
  font-weight: 700;
}

.score {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 0 20px 18px;
  font-family: var(--vp-font-family-mono);
}

.score span {
  width: 14px;
  height: 14px;
  background: var(--vp-c-default-soft);
}

.score span.on {
  background: #e4577a;
  animation: fill-in 0.35s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

.score b {
  margin-left: 12px;
  color: var(--vp-c-text-1);
}

.score em {
  margin-left: 6px;
  font-style: normal;
  font-size: 13px;
  color: var(--vp-c-text-2);
}

@keyframes slide-in {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

/* the empty square turns pink */
@keyframes fill-in {
  from {
    background: var(--vp-c-default-soft);
    transform: scale(0.6);
  }
  to {
    background: #e4577a;
    transform: scale(1);
  }
}

@media (prefers-reduced-motion: reduce) {
  .output span,
  .score span.on {
    animation: none;
  }
}

.more {
  margin-top: 20px;
  font-size: 15px;
}

.more a {
  color: var(--vp-c-brand-1);
  font-weight: 600;
  text-decoration: underline;
  text-decoration-color: transparent;
  text-underline-offset: 4px;
  transition: text-decoration-color 0.25s ease;
}

.more a:hover {
  text-decoration-color: currentColor;
}
</style>
