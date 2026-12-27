import { Suspense, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'

type Lesson = { path: string; title: string }
type Group = { title: string; lessons: Lesson[] }
type Shortcut = { path: string; title: string; top?: boolean; external?: boolean }

interface ReaderProps {
  brand: string
  groups: Group[]
  shortcuts: (current: string) => Shortcut[]
  note?: ReactNode
  children: ReactNode
}

const progressKey = 'thunder-reader:completed:v1'

// A browser with storage disabled can still keep progress during this visit.
function storedProgress(value?: string) {
  try {
    if (value != null) localStorage.setItem(progressKey, value)
    return localStorage.getItem(progressKey) || ''
  } catch (error) {
    if (!(error instanceof DOMException)) throw error
    return null
  }
}

export function Reader({ brand, groups, shortcuts, note, children }: ReaderProps) {
  const { pathname, hash, key } = useLocation()
  const path = pathname.toLowerCase().replace(/\/$/, '') || '/'
  const drawer = useRef<HTMLDialogElement>(null)
  const rail = useRef<HTMLDivElement>(null)
  const lessons = groups.flatMap(group => group.lessons)
  const index = lessons.findIndex(lesson => lesson.path === path)
  const [{ done, saved }, setProgress] = useState(() => {
    const stored = storedProgress()
    const paths = new Set(stored?.split('\n'))
    return { done: lessons.map(l => l.path).filter(p => paths.has(p)), saved: stored !== null }
  })
  const complete = done.includes(path)
  const links = shortcuts(index >= 0 ? path : lessons[0].path)

  function save(next: string[]) {
    setProgress({ done: next, saved: storedProgress(next.join('\n')) !== null })
  }

  function toggle() {
    save(complete ? done.filter(p => p !== path) : [...done, path])
  }

  useLayoutEffect(() => {
    drawer.current?.close()
    rail.current?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' })
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView()
    else window.scrollTo(0, 0)
  }, [path, hash, key])

  useEffect(() => {
    const wide = window.matchMedia('(min-width: 901px)')
    const close = () => { if (wide.matches) drawer.current?.close() }
    wide.addEventListener('change', close)
    return () => wide.removeEventListener('change', close)
  }, [])

  function contents(mobile: boolean) {
    function follow() {
      if (mobile) drawer.current?.close()
      if (!hash) window.scrollTo(0, 0)
    }
    return (
      <nav className="contents" aria-label="完整复习目录">
        <div className="spread">
          <b>复习目录</b>
          {mobile && <button onClick={() => drawer.current?.close()}>关闭 ×</button>}
        </div>
        {links.filter(link => !lessons.some(l => l.path === link.path)).map(link => link.external ? (
          <a key={link.path} href={link.path} target="_blank" rel="noreferrer">{link.title} ↗</a>
        ) : (
          <Link key={link.path} to={link.path}
            aria-current={link.path === path + hash && index < 0 ? 'page' : undefined}
            onClick={follow}>{link.title}</Link>
        ))}
        {groups.map(group => (
          <div key={group.title}>
            <h2>{group.title}</h2>
            {group.lessons.map(l => {
              const checked = done.includes(l.path)
              return (
                <NavLink key={l.path} to={l.path} onClick={follow}>
                  <span className={checked ? 'check' : ''}>
                    {checked ? '✓' : String(lessons.indexOf(l) + 1).padStart(2, '0')}
                  </span>
                  {l.title}
                </NavLink>
              )
            })}
          </div>
        ))}
        <div className="record">
          <small>{saved ? '进度保存在当前浏览器' : '当前浏览器无法保存进度，刷新后将清空'}</small>
          <button onClick={() => { if (confirm('清除雷霆大拿分的进度？')) save([]) }}>重新开始</button>
        </div>
        {note}
      </nav>
    )
  }

  return (
    <>
      <header className="bar">
        <nav className="spread">
          <button className="open-menu" aria-haspopup="dialog" onClick={() => {
            drawer.current?.showModal()
            drawer.current?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' })
          }}>目录</button>
          <Link to={lessons[0].path} className="brand" onClick={() => window.scrollTo(0, 0)}>
            {brand}<span> · 期末冲刺</span>
          </Link>
          <small className="progress">
            <progress aria-label="已完成关卡" max={lessons.length} value={done.length} />
            {done.length} / {lessons.length}
          </small>
          {links.filter(link => link.top).map(link => (
            <Link key={link.path} to={link.path} className="top-link">{link.title}</Link>
          ))}
          <button className="switch" role="switch" aria-checked="true" disabled
            aria-label="超级无敌雷霆大拿分（已锁定）" title="雷霆大拿分模式已锁定">
            <svg className="bolt" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M13.5 2 4 13.6h6.2L8.8 22 20 9.4h-6.8z" />
            </svg>
            雷霆大拿分<i />
          </button>
        </nav>
      </header>
      <dialog ref={drawer} aria-label="复习目录" onClick={event => {
        if (event.target === drawer.current) drawer.current.close()
      }}>
        {contents(true)}
      </dialog>
      <div className="reader">
        <div className="rail" ref={rail}>{contents(false)}</div>
        <article key={path}>
          <small className="eyebrow">
            {index < 0 ? '考前工具' : '雷霆大拿分 · 第 ' + (index + 1) + ' / ' + lessons.length + ' 关'}
          </small>
          <Suspense fallback={<p role="status">加载中...</p>}>
            {children}
            <footer className="spread">
              {index >= 0 ? (
                <>
                  {index > 0
                    ? <Link to={lessons[index - 1].path}>← 上一关</Link>
                    : <button className="back-top" onClick={() => window.scrollTo(0, 0)}>↑ 回到顶部</button>}
                  <button onClick={toggle}>{complete ? '撤销完成' : '标为完成'}</button>
                  <Link className="cta" to={lessons[index + 1]?.path ?? lessons[0].path} onClick={() => { if (!complete) toggle() }}>
                    {index === lessons.length - 1 ? (complete ? '回到第一关' : '完成并返回') : (complete ? '继续' : '完成并继续')} →
                  </Link>
                </>
              ) : <Link className="cta" to={lessons[0].path}>回到第一关</Link>}
            </footer>
          </Suspense>
        </article>
      </div>
    </>
  )
}

export function Table({ children }: { children?: ReactNode }) {
  const box = useRef<HTMLDivElement>(null)
  const [wide, setWide] = useState(false)
  useEffect(() => {
    const container = box.current!
    const observer = new ResizeObserver(() => setWide(container.scrollWidth > container.clientWidth + 1))
    observer.observe(container)
    observer.observe(container.firstElementChild!)
    return () => observer.disconnect()
  }, [])
  return (
    <>
      {wide && <small className="scroll-hint">← 表格较宽，可左右滑动 →</small>}
      <div className="scroll" ref={box} tabIndex={wide ? 0 : undefined}>
        <table>{children}</table>
      </div>
    </>
  )
}
