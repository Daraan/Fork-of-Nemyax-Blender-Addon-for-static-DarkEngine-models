(() => {
  // shortcut: relies on the theme's checkbox-per-group markup; revisit when the site moves to Zensical
  const nav = document.querySelector('.md-nav--primary')
  if (!nav) return
  const list = nav.querySelector(':scope > .md-nav__list')
  const groups = [...list.querySelectorAll(':scope > .md-nav__item--nested')].map(item => ({
    item,
    box: item.querySelector(':scope > input.md-nav__toggle'),
    name: item.querySelector(':scope > .md-nav > .md-nav__title').textContent.trim()
  })).filter(g => g.box)
  if (!groups.length) return
  const open = ['User guide']
  const key = 'bsp-nav-open'   // prefixed: the DScript manual is on the same origin
  let saved = {}
  try { saved = JSON.parse(localStorage.getItem(key)) || {} } catch {}
  const store = () => localStorage.setItem(key, JSON.stringify(saved))
  const set = (g, on) => {
    g.box.checked = on
    g.box.indeterminate = false
    g.item.querySelector(':scope > .md-nav').setAttribute('aria-expanded', on)
  }
  const button = document.createElement('button')
  button.type = 'button'
  button.className = 'nav-all'
  const label = () => button.textContent = groups.every(g => g.box.checked) ? 'Collapse all' : 'Expand all'
  // below 76.25em the sidebar is a drawer showing one group at a time: there only the current one is "open"
  const wide = matchMedia('(min-width: 76.25em)')
  const here = g => g.item.classList.contains('md-nav__item--active')
  const apply = () => {
    for (const g of groups) set(g, here(g) || (wide.matches && (saved[g.name] ?? open.includes(g.name))))
    label()
  }
  for (const g of groups) {
    g.box.addEventListener('change', () => { if (wide.matches) { saved[g.name] = g.box.checked; store(); label() } })
  }
  button.addEventListener('click', () => {
    const on = !groups.every(g => g.box.checked)
    for (const g of groups) { set(g, on); saved[g.name] = on }
    store()
    label()
  })
  list.before(button)
  wide.addEventListener('change', apply)
  apply()
})()
