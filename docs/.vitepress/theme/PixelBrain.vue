<script setup lang="ts">
// The logo's pixels, drawn one by one, then a few of them "thinking".
import logo from '../../public/logo.svg?raw'

const pixels = [...logo.matchAll(/<rect x="(\d+)" y="(\d+)"/g)].map((m, i) => {
  const x = Number(m[1])
  const y = Number(m[2])
  return { x, y, delay: (x + y) * 6, thinks: i % 11 === 4 }
})
</script>

<template>
  <svg class="pixel-brain" viewBox="-10 -10 139 109" shape-rendering="crispEdges" role="img" aria-label="smolbrain, a pixel brain">
    <rect
      v-for="p in pixels"
      :key="`${p.x}-${p.y}`"
      :x="p.x"
      :y="p.y"
      width="9"
      height="9"
      :class="{ thinks: p.thinks }"
      :style="{ animationDelay: `${p.delay}ms, ${p.delay + 1400}ms` }"
    />
  </svg>
</template>

<style scoped>
.pixel-brain {
  width: 100%;
  max-width: 340px;
  height: auto;
}

rect {
  fill: #e4577a;
  transform-box: fill-box;
  transform-origin: center;
  animation: light-up 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

rect.thinks {
  animation:
    light-up 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) both,
    think 2.8s ease-in-out infinite alternate;
}

@keyframes light-up {
  from {
    opacity: 0;
    transform: scale(0.4);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

@keyframes think {
  0%,
  40% {
    fill: #e4577a;
  }
  100% {
    fill: #f6b3c4;
  }
}

@media (prefers-reduced-motion: reduce) {
  rect,
  rect.thinks {
    animation: none;
  }
}
</style>
