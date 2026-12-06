<script setup lang="ts">
// The default layout, with the home page drawn in pixels.
import DefaultTheme from 'vitepress/theme'
import FirstBrain from './FirstBrain.vue'
import PixelBrain from './PixelBrain.vue'
import PixelHero from './PixelHero.vue'

const { Layout } = DefaultTheme
</script>

<template>
  <Layout>
    <template #home-hero-info><PixelHero /></template>
    <template #home-hero-image><PixelBrain /></template>
    <template #home-hero-after><FirstBrain /></template>
  </Layout>
</template>
