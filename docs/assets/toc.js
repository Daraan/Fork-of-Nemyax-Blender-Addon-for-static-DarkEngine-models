(() => {
  const side = document.querySelector('.md-sidebar--secondary')
  const list = side && side.querySelector('[data-md-component="toc"]')
  if (!list || !list.children.length) return
  const title = document.querySelector('.md-content article h1')
  if (title) {
    const box = document.createElement('details')
    box.className = 'page-toc'
    box.innerHTML = '<summary>On this page</summary>'
    const copy = list.cloneNode(true)
    copy.removeAttribute('data-md-component')
    copy.addEventListener('click', e => { if (e.target.closest('a')) box.open = false })
    box.append(copy)
    title.after(box)
  }
  const button = document.createElement('button')
  button.type = 'button'
  button.className = 'toc-toggle'
  list.closest('.md-nav').prepend(button)
  const wide = matchMedia('(min-width: 76.25em)')
  const show = open => {
    side.classList.toggle('folded', !open)
    button.textContent = open ? 'On this page \u25be' : '\u2630'
    button.setAttribute('aria-expanded', open)
    button.setAttribute('aria-label', 'On this page')
    button.title = open ? 'Hide contents' : 'Show contents'
  }
  // key shared with the DScript manual on purpose (same origin): one preference for both
  const apply = () => show(localStorage.getItem('toc') ? localStorage.getItem('toc') === 'open' : wide.matches)
  button.addEventListener('click', () => {
    localStorage.setItem('toc', side.classList.contains('folded') ? 'open' : 'closed')
    apply()
  })
  wide.addEventListener('change', apply)
  apply()
})()
