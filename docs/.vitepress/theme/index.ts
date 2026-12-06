import type { Theme } from 'vitepress'
import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import { rightPage } from './pages'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ router, siteData }) {
    // the language menu (and old links) can point at a page that only exists
    // under another name in the other language: go there instead
    router.onBeforeRouteChange = (to) => {
      const url = new URL(to, 'http://a.com')
      const base = siteData.value.base // '/smolbrain/'
      if (!url.pathname.startsWith(base)) return
      const path = '/' + url.pathname.slice(base.length).replace(/\.html$/, '')
      const right = rightPage(path)
      if (!right) return
      const there = base + right.slice(1) + url.search + url.hash
      // opened straight from a link: replace it, so "back" doesn't land on it again
      if (new URL(location.href).pathname === url.pathname) history.replaceState(history.state, '', there)
      router.go(there)
      return false
    }
  },
} satisfies Theme
