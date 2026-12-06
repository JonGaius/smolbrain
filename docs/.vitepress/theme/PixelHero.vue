<script setup lang="ts">
// The hero's words, with the name written as the brand says: \ and ! in pink.
import { useData } from 'vitepress'

const { frontmatter } = useData()
const name = 'smo\\Bra!n'
const parts = name.split(/([\\!])/).filter(Boolean)
</script>

<template>
  <h1 class="pixel-name">
    <span v-for="(part, i) in parts" :key="i" :class="{ symbol: part === '\\' || part === '!' }">{{ part }}</span>
  </h1>
  <p class="pixel-text">{{ frontmatter.hero.text }}</p>
  <p class="pixel-tagline">{{ frontmatter.hero.tagline }}</p>
</template>

<style scoped>
.pixel-name {
  font-family: 'Pixelify Sans', var(--vp-font-family-mono);
  font-weight: 600;
  font-size: 56px;
  line-height: 1;
  letter-spacing: 0.02em;
  color: var(--vp-home-hero-name-color);
  margin-bottom: 20px;
}

.symbol {
  color: #e4577a;
}

.pixel-text {
  font-size: 34px;
  line-height: 1.15;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--vp-c-text-1);
  max-width: 560px;
}

.pixel-tagline {
  margin-top: 18px;
  font-size: 18px;
  line-height: 1.6;
  color: var(--vp-c-text-2);
  max-width: 520px;
}

@media (min-width: 640px) {
  .pixel-name {
    font-size: 80px;
  }
  .pixel-text {
    font-size: 44px;
  }
  .pixel-tagline {
    font-size: 20px;
  }
}

@media (min-width: 960px) {
  .pixel-text,
  .pixel-tagline {
    max-width: 580px;
  }
}
</style>
