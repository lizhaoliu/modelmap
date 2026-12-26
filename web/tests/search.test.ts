import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const HIT = { id: 'Qwen/Qwen3-8B', downloads: 5, likes: 2, pipeline_tag: 'text-generation' }
const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200 })
const asked: { url: string; init?: RequestInit }[] = []
let hub: () => Promise<Response>, server: () => Promise<Response>
let api: typeof import('../src/api')

beforeEach(async () => {
  asked.length = 0
  hub = async () => ok([{ ...HIT, tags: ['x'], private: false }, { nothing: 1 }])
  server = async () => ok([{ ...HIT, id: 'from/server' }])
  vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
    asked.push({ url, init })
    return url.startsWith('https://huggingface.co/') ? hub() : server()
  })
  vi.resetModules() // whether the Hub can be reached is remembered per page load
  api = await import('../src/api')
})
afterEach(() => vi.unstubAllGlobals())
const search = (host = 'modelmap.cc', signal?: AbortSignal) => api.searchModels('qwen 3', 8, signal, host)

describe('searching from the browser', () => {
  it('asks the Hub itself, and sends nothing but the words', async () => {
    expect(await search()).toEqual([HIT])
    expect(asked).toHaveLength(1)
    expect(asked[0].url).toBe('https://huggingface.co/api/models?search=qwen%203&sort=downloads&limit=8')
    expect(asked[0].init).toMatchObject({ credentials: 'omit', referrerPolicy: 'no-referrer' })
    expect(asked[0].init!.headers).toBeUndefined()
  })
  it('lets the server search on its owner’s machine', async () => {
    for (const h of ['localhost', '127.0.0.1', '[::1]']) expect((await search(h))![0].id).toBe('from/server')
    expect(asked.every((a) => a.url.startsWith('/api/search?'))).toBe(true)
  })
  it('falls back to the server when refused, and tries the Hub again next time', async () => {
    hub = async () => new Response('', { status: 429 })
    expect((await search())![0].id).toBe('from/server')
    await search()
    expect(asked.filter((a) => a.url.startsWith('https:'))).toHaveLength(2)
  })
  it('stops trying where the Hub cannot be reached', async () => {
    hub = async () => { throw new TypeError('Failed to fetch') }
    expect((await search())![0].id).toBe('from/server')
    await search()
    expect(asked.filter((a) => a.url.startsWith('https:'))).toHaveLength(1)
  })
  it('tells no answer from no match', async () => {
    hub = async () => ok([])
    expect(await search()).toEqual([])
    hub = server = async () => new Response('', { status: 503 })
    expect(await search()).toBeNull()
  })
  it('typing on is not a failure', async () => {
    const ctl = new AbortController()
    hub = async () => { ctl.abort(); throw new DOMException('aborted', 'AbortError') }
    await expect(search('modelmap.cc', ctl.signal)).rejects.toThrow()
    hub = async () => ok([HIT])
    expect(await search()).toEqual([HIT])
  })
})
