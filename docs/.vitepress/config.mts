import { defineConfig } from 'vitepress'

const repo = 'https://github.com/JonGaius/smolbrain'

export default defineConfig({
  title: 'smolbrain',
  description: 'A tiny deep learning library that reads like a book.',
  base: '/smolbrain/',
  cleanUrls: true,
  lastUpdated: true,

  // GitHub shows README.md as a folder's index; VitePress needs index.md.
  rewrites: {
    'project/adr/README.md': 'project/adr/index.md',
  },

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/smolbrain/favicon.svg' }],
    ['link', { rel: 'preconnect', href: 'https://fonts.googleapis.com' }],
    [
      'link',
      {
        rel: 'stylesheet',
        href: 'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;700&family=Pixelify+Sans:wght@600&display=swap',
      },
    ],
  ],

  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'smo\\Bra!n',
    search: { provider: 'local' },
    socialLinks: [{ icon: 'github', link: repo }],
  },

  locales: {
    root: {
      label: 'English',
      lang: 'en',
      themeConfig: {
        nav: [
          { text: 'The book', link: '/book/' },
          { text: 'Dictionary', link: '/reference/dictionary' },
          { text: 'Project', link: '/project/architecture' },
        ],
        sidebar: {
          '/book/': [
            {
              text: 'The book',
              items: [
                { text: 'Introduction', link: '/book/' },
                { text: '1. Your brain is just numbers', link: '/book/01-numbers' },
                { text: '2. Neurons and layers (MLP)', link: '/book/02-neurons' },
                { text: '3. Being wrong less', link: '/book/03-being-wrong-less' },
                { text: '4. Building a brain', link: '/book/04-building-a-brain' },
                { text: '5. What the brain learns from', link: '/book/05-data' },
                { text: '6. Did it really learn?', link: '/book/06-did-it-really-learn' },
                { text: '7. Keeping a brain around', link: '/book/07-keeping-a-brain' },
                { text: '8. Seeing things (CNN)', link: '/book/08-seeing-things' },
                { text: '9. Doing more with less', link: '/book/09-doing-more-with-less' },
                { text: '10. Paying attention (RNN, transformer)', link: '/book/10-paying-attention' },
                { text: '11. Brains that write (LLM)', link: '/book/11-brains-that-write' },
                { text: '12. Learning a bit more (LoRA)', link: '/book/12-learning-a-bit-more' },
                { text: '13. In French', link: '/book/13-in-french' },
                { text: '14. Faster', link: '/book/14-faster' },
              ],
            },
            {
              text: 'Bonus chapters',
              items: [
                { text: '15. Copying itself (autoencoder, VAE)', link: '/book/15-copying-itself' },
                { text: '16. Who knows whom (GNN)', link: '/book/16-who-knows-whom' },
                { text: '17. Making things up (GAN, diffusion)', link: '/book/17-making-things-up' },
              ],
            },
            {
              text: 'After the book',
              items: [{ text: 'From smolbrain to PyTorch', link: '/book/to-pytorch' }],
            },
            {
              text: 'Coming next',
              items: [{ text: 'Roadmap', link: '/project/roadmap' }],
            },
          ],
          '/reference/': [
            { text: 'Reference', items: [{ text: 'Dictionary', link: '/reference/dictionary' }] },
          ],
          '/project/': [
            {
              text: 'Project',
              items: [
                { text: 'Architecture', link: '/project/architecture' },
                { text: 'Roadmap', link: '/project/roadmap' },
                { text: 'Decisions (ADRs)', link: '/project/adr/' },
                { text: 'Brand', link: '/project/brand' },
              ],
            },
          ],
        },
        editLink: { pattern: `${repo}/edit/main/docs/:path`, text: 'Edit this page on GitHub' },
        footer: { message: 'MIT License', copyright: 'smolbrain' },
      },
    },
    fr: {
      label: 'Français',
      lang: 'fr',
      link: '/fr/',
      description: "Une petite librairie de deep learning qui se lit comme un livre.",
      themeConfig: {
        nav: [
          { text: 'Le livre', link: '/fr/livre/' },
          { text: 'Dictionnaire', link: '/fr/reference/dictionnaire' },
          { text: 'Projet (EN)', link: '/project/architecture' },
        ],
        sidebar: {
          '/fr/': [
            {
              text: 'Le livre',
              items: [
                { text: 'Introduction', link: '/fr/livre/' },
                { text: "1. Ton cerveau n'est que des nombres", link: '/fr/livre/01-nombres' },
                { text: '2. Neurones et couches (MLP)', link: '/fr/livre/02-neurones' },
                { text: '3. Se tromper moins', link: '/fr/livre/03-se-tromper-moins' },
                { text: '4. Construire un cerveau', link: '/fr/livre/04-construire-un-cerveau' },
                { text: '5. Ce dont le cerveau apprend', link: '/fr/livre/05-donnees' },
                { text: '6. A-t-il vraiment appris ?', link: '/fr/livre/06-a-t-il-vraiment-appris' },
                { text: '7. Garder un cerveau', link: '/fr/livre/07-garder-un-cerveau' },
                { text: '8. Voir des choses (CNN)', link: '/fr/livre/08-voir-des-choses' },
                { text: '9. Faire plus avec moins', link: '/fr/livre/09-faire-plus-avec-moins' },
                { text: '10. Faire attention (RNN, transformer)', link: '/fr/livre/10-faire-attention' },
                { text: '11. Des cerveaux qui écrivent (LLM)', link: '/fr/livre/11-des-cerveaux-qui-ecrivent' },
                { text: '12. Apprendre encore un peu (LoRA)', link: '/fr/livre/12-apprendre-encore-un-peu' },
                { text: '13. En français', link: '/fr/livre/13-en-francais' },
                { text: '14. Plus vite', link: '/fr/livre/14-plus-vite' },
              ],
            },
            {
              text: 'Chapitres bonus',
              items: [
                { text: '15. Se recopier (autoencodeur, VAE)', link: '/fr/livre/15-se-recopier' },
                { text: '16. Qui connaît qui (GNN)', link: '/fr/livre/16-qui-connait-qui' },
                { text: '17. Inventer (GAN, diffusion)', link: '/fr/livre/17-inventer' },
              ],
            },
            {
              text: 'Après le livre',
              items: [{ text: 'De smolbrain à PyTorch', link: '/fr/livre/vers-pytorch' }],
            },
            {
              text: 'Référence',
              items: [{ text: 'Dictionnaire', link: '/fr/reference/dictionnaire' }],
            },
            {
              text: 'À venir',
              items: [{ text: 'Feuille de route (EN)', link: '/project/roadmap' }],
            },
          ],
        },
        editLink: {
          pattern: `${repo}/edit/main/docs/:path`,
          text: 'Modifier cette page sur GitHub',
        },
        docFooter: { prev: 'Page précédente', next: 'Page suivante' },
        outline: { label: 'Sur cette page' },
        lastUpdated: { text: 'Mis à jour le' },
        returnToTopLabel: 'Retour en haut',
        sidebarMenuLabel: 'Menu',
        darkModeSwitchLabel: 'Thème',
        langMenuLabel: 'Langue',
        footer: { message: 'Licence MIT', copyright: 'smolbrain' },
      },
    },
  },
})
