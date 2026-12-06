/**
 * Each English page and its French twin.
 *
 * The language menu only swaps the prefix: from /book/14-faster it goes to
 * /fr/book/14-faster, but the French page is /fr/livre/14-plus-vite. This list
 * sends each such link to the right page.
 */
export const twins: [en: string, fr: string][] = [
  ['/book/', '/fr/livre/'],
  ['/book/01-numbers', '/fr/livre/01-nombres'],
  ['/book/02-neurons', '/fr/livre/02-neurones'],
  ['/book/03-being-wrong-less', '/fr/livre/03-se-tromper-moins'],
  ['/book/04-building-a-brain', '/fr/livre/04-construire-un-cerveau'],
  ['/book/05-data', '/fr/livre/05-donnees'],
  ['/book/06-did-it-really-learn', '/fr/livre/06-a-t-il-vraiment-appris'],
  ['/book/07-keeping-a-brain', '/fr/livre/07-garder-un-cerveau'],
  ['/book/08-seeing-things', '/fr/livre/08-voir-des-choses'],
  ['/book/09-doing-more-with-less', '/fr/livre/09-faire-plus-avec-moins'],
  ['/book/10-paying-attention', '/fr/livre/10-faire-attention'],
  ['/book/11-brains-that-write', '/fr/livre/11-des-cerveaux-qui-ecrivent'],
  ['/book/12-learning-a-bit-more', '/fr/livre/12-apprendre-encore-un-peu'],
  ['/book/13-in-french', '/fr/livre/13-en-francais'],
  ['/book/14-faster', '/fr/livre/14-plus-vite'],
  ['/book/15-copying-itself', '/fr/livre/15-se-recopier'],
  ['/book/16-who-knows-whom', '/fr/livre/16-qui-connait-qui'],
  ['/book/17-making-things-up', '/fr/livre/17-inventer'],
  ['/book/to-pytorch', '/fr/livre/vers-pytorch'],
  ['/reference/dictionary', '/fr/reference/dictionnaire'],
]

/** What the language menu makes of a page: English path with /fr/ in front, or French path without it. */
const swapped = new Map<string, string>()
for (const [en, fr] of twins) {
  swapped.set('/fr' + en, fr) // English page, French asked
  swapped.set(fr.slice('/fr'.length), en) // French page, English asked
}

/** The page a path should be, or null if it's fine. `path` has no base and no .html. */
export function rightPage(path: string): string | null {
  const page = path.replace(/\/index$/, '/')
  const twin = swapped.get(page) ?? swapped.get(page + '/')
  if (twin) return twin
  // the project pages are in English only
  if (page.startsWith('/fr/project/')) return page.slice('/fr'.length)
  return null
}
