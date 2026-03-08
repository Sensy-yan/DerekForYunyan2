import { Hono } from 'hono'
import { cors } from 'hono/cors'
import { serveStatic } from 'hono/cloudflare-workers'

const app = new Hono()

app.use('*', cors())
app.use('/static/*', serveStatic({ root: './' }))

// ── In-memory store (survives worker lifetime) ──────────────────────────────
interface Document {
  id: string
  name: string
  content: string
  category: string
  size: number
  createdAt: string
  chunks: string[]
  embeddings: number[][]
}

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: string[]
  timestamp: string
}

const documents: Map<string, Document> = new Map()
const chatHistory: Message[] = []

// ── Helpers ─────────────────────────────────────────────────────────────────
const OPENAI_API_KEY = process.env.GENSPARK_TOKEN || ''
const OPENAI_BASE_URL = 'https://www.genspark.ai/api/llm_proxy/v1'

function chunkText(text: string, size = 500, overlap = 50): string[] {
  const chunks: string[] = []
  let i = 0
  while (i < text.length) {
    chunks.push(text.slice(i, i + size))
    i += size - overlap
  }
  return chunks
}

function cosineSim(a: number[], b: number[]): number {
  let dot = 0, na = 0, nb = 0
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8)
}

async function embed(texts: string[]): Promise<number[][]> {
  const res = await fetch(`${OPENAI_BASE_URL}/embeddings`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${OPENAI_API_KEY}`,
    },
    body: JSON.stringify({ model: 'text-embedding-3-small', input: texts }),
  })
  const data = await res.json() as any
  if (!data.data) throw new Error(data.error?.message || 'Embedding failed')
  return data.data.map((d: any) => d.embedding)
}

async function chat(messages: { role: string; content: string }[], stream = false) {
  const res = await fetch(`${OPENAI_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${OPENAI_API_KEY}`,
    },
    body: JSON.stringify({ model: 'gpt-5-mini', messages, stream }),
  })
  return res
}

// ── API Routes ───────────────────────────────────────────────────────────────

// GET /api/stats
app.get('/api/stats', (c) => {
  const docs = Array.from(documents.values())
  const categories = [...new Set(docs.map(d => d.category))]
  const totalChunks = docs.reduce((s, d) => s + d.chunks.length, 0)
  return c.json({
    totalDocs: docs.length,
    totalChunks,
    categories: categories.length,
    chatCount: chatHistory.filter(m => m.role === 'user').length,
  })
})

// GET /api/documents
app.get('/api/documents', (c) => {
  const docs = Array.from(documents.values()).map(d => ({
    id: d.id,
    name: d.name,
    category: d.category,
    size: d.size,
    createdAt: d.createdAt,
    chunkCount: d.chunks.length,
    preview: d.content.slice(0, 120) + '...',
  }))
  return c.json(docs)
})

// POST /api/documents  { name, content, category }
app.post('/api/documents', async (c) => {
  try {
    const { name, content, category } = await c.req.json()
    if (!name || !content) return c.json({ error: 'name and content required' }, 400)

    const chunks = chunkText(content)
    const embeddings = await embed(chunks)

    const doc: Document = {
      id: crypto.randomUUID(),
      name,
      content,
      category: category || '通用',
      size: new TextEncoder().encode(content).length,
      createdAt: new Date().toISOString(),
      chunks,
      embeddings,
    }
    documents.set(doc.id, doc)
    return c.json({ id: doc.id, name: doc.name, chunkCount: chunks.length })
  } catch (e: any) {
    return c.json({ error: e.message }, 500)
  }
})

// DELETE /api/documents/:id
app.delete('/api/documents/:id', (c) => {
  const id = c.req.param('id')
  if (!documents.has(id)) return c.json({ error: 'Not found' }, 404)
  documents.delete(id)
  return c.json({ success: true })
})

// GET /api/chat/history
app.get('/api/chat/history', (c) => {
  return c.json(chatHistory.slice(-50))
})

// DELETE /api/chat/history
app.delete('/api/chat/history', (c) => {
  chatHistory.length = 0
  return c.json({ success: true })
})

// POST /api/chat  { question }  — SSE streaming
app.post('/api/chat', async (c) => {
  try {
    const { question } = await c.req.json()
    if (!question) return c.json({ error: 'question required' }, 400)

    // 1. Embed the question
    const [qEmb] = await embed([question])

    // 2. Retrieve top-k chunks
    const scored: { text: string; docName: string; score: number }[] = []
    for (const doc of documents.values()) {
      for (let i = 0; i < doc.chunks.length; i++) {
        scored.push({
          text: doc.chunks[i],
          docName: doc.name,
          score: cosineSim(qEmb, doc.embeddings[i]),
        })
      }
    }
    scored.sort((a, b) => b.score - a.score)
    const topK = scored.slice(0, 5)

    const context = topK.length > 0
      ? topK.map((s, i) => `[${i + 1}] 来源: ${s.docName}\n${s.text}`).join('\n\n')
      : '（知识库中暂无相关文档）'

    const sources = [...new Set(topK.map(s => s.docName))]

    // 3. Build prompt
    const systemPrompt = `你是一个专业的知识库问答助手。请根据以下检索到的知识库内容回答用户问题。
回答要简洁准确，如果知识库中没有相关内容，请诚实告知。

知识库内容：
${context}`

    const messages = [
      { role: 'system', content: systemPrompt },
      ...chatHistory.slice(-6).map(m => ({ role: m.role, content: m.content })),
      { role: 'user', content: question },
    ]

    // 4. Record user message
    chatHistory.push({
      role: 'user',
      content: question,
      timestamp: new Date().toISOString(),
    })

    // 5. Stream response
    const upstream = await chat(messages, true)
    if (!upstream.body) throw new Error('No stream body')

    let fullAnswer = ''
    const { readable, writable } = new TransformStream()
    const writer = writable.getWriter()
    const encoder = new TextEncoder()

    // Write sources header
    writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'sources', sources })}\n\n`))

    ;(async () => {
      const reader = upstream.body!.getReader()
      const dec = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        const lines = dec.decode(value).split('\n').filter(l => l.startsWith('data:'))
        for (const line of lines) {
          const payload = line.slice(5).trim()
          if (payload === '[DONE]') continue
          try {
            const parsed = JSON.parse(payload)
            const token = parsed.choices?.[0]?.delta?.content || ''
            if (token) {
              fullAnswer += token
              writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'token', token })}\n\n`))
            }
          } catch {}
        }
      }
      chatHistory.push({
        role: 'assistant',
        content: fullAnswer,
        sources,
        timestamp: new Date().toISOString(),
      })
      writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      writer.close()
    })()

    return new Response(readable, {
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
        'Access-Control-Allow-Origin': '*',
      },
    })
  } catch (e: any) {
    return c.json({ error: e.message }, 500)
  }
})

// ── Frontend ─────────────────────────────────────────────────────────────────
app.get('*', (c) => {
  return c.html(`<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>RAG 知识库问答系统</title>
<script src="https://cdn.tailwindcss.com"></script>
<link href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free@6.4.0/css/all.min.css" rel="stylesheet"/>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  :root {
    --bg: #f7f8fa;
    --sidebar-bg: #ffffff;
    --card-bg: #ffffff;
    --border: #e8eaed;
    --text-primary: #1a1d23;
    --text-secondary: #6b7280;
    --text-muted: #9ca3af;
    --accent: #2563eb;
    --accent-light: #eff6ff;
    --accent-hover: #1d4ed8;
    --green: #10b981;
    --green-light: #ecfdf5;
    --orange: #f59e0b;
    --orange-light: #fffbeb;
    --red: #ef4444;
    --red-light: #fef2f2;
    --purple: #8b5cf6;
    --purple-light: #f5f3ff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: var(--bg); color: var(--text-primary); height: 100vh; display: flex; overflow: hidden; }

  /* Sidebar */
  #sidebar { width: 260px; min-width: 260px; background: var(--sidebar-bg); border-right: 1px solid var(--border); display: flex; flex-direction: column; height: 100vh; }
  .sidebar-header { padding: 20px 16px 12px; border-bottom: 1px solid var(--border); }
  .sidebar-logo { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
  .sidebar-logo-icon { width: 32px; height: 32px; background: var(--accent); border-radius: 8px; display: flex; align-items: center; justify-content: center; color: white; font-size: 14px; }
  .sidebar-logo-text { font-size: 15px; font-weight: 700; color: var(--text-primary); }
  .sidebar-sub { font-size: 11px; color: var(--text-muted); margin-left: 42px; }
  .stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 12px 14px; }
  .stat-card { background: var(--bg); border-radius: 10px; padding: 10px 12px; }
  .stat-value { font-size: 20px; font-weight: 700; color: var(--text-primary); line-height: 1.2; }
  .stat-label { font-size: 10px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; margin-top: 2px; }
  .stat-badge { font-size: 10px; font-weight: 600; margin-top: 3px; display: inline-block; }
  .badge-green { color: var(--green); }
  .badge-orange { color: var(--orange); }
  .badge-red { color: var(--red); }
  .sidebar-section { padding: 8px 14px 4px; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); }
  .nav-item { display: flex; align-items: center; justify-content: space-between; padding: 9px 14px; margin: 1px 8px; border-radius: 8px; cursor: pointer; transition: background 0.15s; }
  .nav-item:hover { background: var(--bg); }
  .nav-item.active { background: var(--accent-light); }
  .nav-item-left { display: flex; align-items: center; gap: 10px; }
  .nav-icon { width: 28px; height: 28px; border-radius: 7px; display: flex; align-items: center; justify-content: center; font-size: 13px; }
  .nav-label { font-size: 13px; font-weight: 500; color: var(--text-primary); }
  .nav-sub { font-size: 10px; color: var(--text-muted); margin-top: 1px; }
  .nav-badge { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 20px; }
  .nb-hot { background: #fef3c7; color: #d97706; }
  .nb-alert { background: #fee2e2; color: #dc2626; }
  .nb-up { background: var(--green-light); color: var(--green); }
  .sidebar-bottom { margin-top: auto; padding: 12px 14px; border-top: 1px solid var(--border); }

  /* Main */
  #main { flex: 1; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  .main-header { padding: 20px 28px 0; }
  .main-header h1 { font-size: 22px; font-weight: 700; color: var(--text-primary); }
  .main-header p { font-size: 13px; color: var(--text-secondary); margin-top: 4px; max-width: 500px; line-height: 1.5; }

  /* Tab bar */
  .tab-bar { display: flex; gap: 4px; padding: 0 28px; margin-top: 16px; border-bottom: 1px solid var(--border); }
  .tab { padding: 9px 16px; font-size: 13px; font-weight: 500; color: var(--text-secondary); cursor: pointer; border-bottom: 2px solid transparent; transition: all 0.15s; display: flex; align-items: center; gap: 6px; }
  .tab:hover { color: var(--text-primary); }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }

  /* Content area */
  #content { flex: 1; overflow: hidden; display: flex; flex-direction: column; }

  /* Chat view */
  #chat-view { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
  #chat-view.hidden, #kb-view.hidden { display: none; }
  .quick-actions { padding: 16px 28px; }
  .generate-banner { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
  .generate-banner-left { display: flex; align-items: center; gap: 12px; }
  .generate-banner-icon { width: 36px; height: 36px; background: var(--accent-light); border-radius: 9px; display: flex; align-items: center; justify-content: center; color: var(--accent); font-size: 15px; }
  .generate-banner-title { font-size: 14px; font-weight: 600; color: var(--text-primary); }
  .generate-banner-sub { font-size: 12px; color: var(--text-secondary); margin-top: 2px; }
  .btn-primary { background: var(--accent); color: white; border: none; border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 600; cursor: pointer; transition: background 0.15s; white-space: nowrap; }
  .btn-primary:hover { background: var(--accent-hover); }
  .quick-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .quick-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; cursor: pointer; transition: all 0.15s; }
  .quick-card:hover { border-color: var(--accent); box-shadow: 0 2px 8px rgba(37,99,235,0.08); }
  .quick-card-icon { font-size: 18px; margin-bottom: 8px; }
  .quick-card-title { font-size: 13px; font-weight: 600; color: var(--text-primary); }
  .quick-card-sub { font-size: 11px; color: var(--text-secondary); margin-top: 3px; }
  .messages-area { flex: 1; overflow-y: auto; padding: 8px 28px 0; display: flex; flex-direction: column; gap: 14px; }
  .msg { display: flex; gap: 10px; }
  .msg.user { flex-direction: row-reverse; }
  .msg-avatar { width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 13px; flex-shrink: 0; margin-top: 2px; }
  .msg.assistant .msg-avatar { background: var(--accent); color: white; }
  .msg.user .msg-avatar { background: var(--purple); color: white; }
  .msg-bubble { max-width: 72%; }
  .msg.user .msg-bubble { align-items: flex-end; display: flex; flex-direction: column; }
  .msg-content { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; font-size: 13.5px; line-height: 1.6; color: var(--text-primary); }
  .msg.user .msg-content { background: var(--accent); border-color: var(--accent); color: white; border-radius: 12px 4px 12px 12px; }
  .msg.assistant .msg-content { border-radius: 4px 12px 12px 12px; }
  .msg-content p { margin-bottom: 6px; }
  .msg-content p:last-child { margin-bottom: 0; }
  .msg-content ul, .msg-content ol { padding-left: 18px; margin: 6px 0; }
  .msg-content code { background: rgba(0,0,0,0.06); padding: 1px 5px; border-radius: 4px; font-size: 12px; }
  .msg-sources { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
  .source-tag { background: var(--accent-light); color: var(--accent); font-size: 11px; padding: 2px 8px; border-radius: 20px; font-weight: 500; }
  .msg-time { font-size: 10px; color: var(--text-muted); margin-top: 5px; padding: 0 4px; }
  .msg.user .msg-time { text-align: right; }
  .typing-dots { display: flex; gap: 4px; padding: 4px 0; }
  .typing-dots span { width: 7px; height: 7px; background: var(--text-muted); border-radius: 50%; animation: bounce 1.2s infinite; }
  .typing-dots span:nth-child(2) { animation-delay: 0.2s; }
  .typing-dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%,60%,100%{transform:translateY(0)} 30%{transform:translateY(-6px)} }
  .chat-input-area { padding: 16px 28px 20px; }
  .chip-bar { display: flex; gap: 7px; margin-bottom: 10px; flex-wrap: wrap; }
  .chip { background: var(--card-bg); border: 1px solid var(--border); border-radius: 20px; padding: 5px 12px; font-size: 12px; color: var(--text-secondary); cursor: pointer; transition: all 0.15s; display: flex; align-items: center; gap: 5px; }
  .chip:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-light); }
  .input-box { background: var(--card-bg); border: 1.5px solid var(--border); border-radius: 14px; display: flex; align-items: flex-end; gap: 8px; padding: 12px 14px; transition: border-color 0.15s; }
  .input-box:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37,99,235,0.08); }
  #chat-input { flex: 1; border: none; outline: none; font-size: 13.5px; color: var(--text-primary); background: transparent; resize: none; font-family: inherit; min-height: 22px; max-height: 120px; line-height: 1.5; }
  #chat-input::placeholder { color: var(--text-muted); }
  .send-btn { width: 34px; height: 34px; background: var(--accent); border: none; border-radius: 9px; display: flex; align-items: center; justify-content: center; color: white; cursor: pointer; transition: background 0.15s; flex-shrink: 0; }
  .send-btn:hover { background: var(--accent-hover); }
  .send-btn:disabled { background: var(--border); cursor: not-allowed; }

  /* KB View */
  #kb-view { flex: 1; overflow: hidden; display: flex; flex-direction: column; }
  .kb-header { padding: 16px 28px; display: flex; align-items: center; justify-content: space-between; }
  .kb-header-left h2 { font-size: 16px; font-weight: 700; }
  .kb-header-left p { font-size: 12px; color: var(--text-secondary); margin-top: 2px; }
  .kb-toolbar { display: flex; gap: 8px; align-items: center; }
  .btn-outline { background: white; color: var(--text-primary); border: 1px solid var(--border); border-radius: 8px; padding: 7px 14px; font-size: 13px; font-weight: 500; cursor: pointer; transition: all 0.15s; display: flex; align-items: center; gap: 6px; }
  .btn-outline:hover { border-color: var(--accent); color: var(--accent); }
  .kb-content { flex: 1; overflow-y: auto; padding: 0 28px 24px; }
  .doc-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 12px; }
  .doc-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 16px; transition: all 0.15s; }
  .doc-card:hover { box-shadow: 0 4px 16px rgba(0,0,0,0.07); border-color: #d1d5db; }
  .doc-card-header { display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 10px; }
  .doc-icon { width: 38px; height: 38px; border-radius: 9px; display: flex; align-items: center; justify-content: center; font-size: 16px; flex-shrink: 0; }
  .doc-icon-blue { background: var(--accent-light); color: var(--accent); }
  .doc-icon-green { background: var(--green-light); color: var(--green); }
  .doc-icon-purple { background: var(--purple-light); color: var(--purple); }
  .doc-icon-orange { background: var(--orange-light); color: var(--orange); }
  .doc-name { font-size: 13.5px; font-weight: 600; color: var(--text-primary); margin-bottom: 3px; }
  .doc-meta { font-size: 11px; color: var(--text-muted); }
  .doc-preview { font-size: 12px; color: var(--text-secondary); line-height: 1.5; margin: 8px 0; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  .doc-footer { display: flex; align-items: center; justify-content: space-between; margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
  .doc-cat { font-size: 11px; padding: 2px 8px; border-radius: 20px; font-weight: 500; background: var(--accent-light); color: var(--accent); }
  .doc-del { width: 26px; height: 26px; border: none; background: transparent; cursor: pointer; border-radius: 6px; display: flex; align-items: center; justify-content: center; color: var(--text-muted); transition: all 0.15s; font-size: 12px; }
  .doc-del:hover { background: var(--red-light); color: var(--red); }
  .empty-state { text-align: center; padding: 60px 20px; color: var(--text-muted); }
  .empty-state-icon { font-size: 48px; margin-bottom: 12px; opacity: 0.3; }
  .empty-state p { font-size: 14px; }

  /* Modal */
  .modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.4); display: flex; align-items: center; justify-content: center; z-index: 1000; backdrop-filter: blur(2px); }
  .modal-overlay.hidden { display: none; }
  .modal { background: white; border-radius: 16px; width: 520px; max-width: 95vw; max-height: 85vh; overflow: hidden; display: flex; flex-direction: column; box-shadow: 0 20px 60px rgba(0,0,0,0.15); }
  .modal-header { padding: 20px 24px 16px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; }
  .modal-header h3 { font-size: 16px; font-weight: 700; }
  .modal-close { width: 28px; height: 28px; border: none; background: var(--bg); border-radius: 7px; cursor: pointer; display: flex; align-items: center; justify-content: center; color: var(--text-secondary); font-size: 13px; }
  .modal-body { padding: 20px 24px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px; }
  .form-group { display: flex; flex-direction: column; gap: 6px; }
  .form-label { font-size: 13px; font-weight: 600; color: var(--text-primary); }
  .form-input { border: 1.5px solid var(--border); border-radius: 9px; padding: 10px 12px; font-size: 13.5px; color: var(--text-primary); font-family: inherit; outline: none; transition: border-color 0.15s; }
  .form-input:focus { border-color: var(--accent); }
  .form-textarea { min-height: 160px; resize: vertical; }
  .form-select { background: white; cursor: pointer; }
  .modal-footer { padding: 16px 24px; border-top: 1px solid var(--border); display: flex; justify-content: flex-end; gap: 8px; }
  .btn-cancel { background: var(--bg); color: var(--text-primary); border: 1px solid var(--border); border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 500; cursor: pointer; }

  /* Upload zone */
  .upload-zone { border: 2px dashed var(--border); border-radius: 12px; padding: 28px; text-align: center; cursor: pointer; transition: all 0.15s; }
  .upload-zone:hover, .upload-zone.drag { border-color: var(--accent); background: var(--accent-light); }
  .upload-zone-icon { font-size: 28px; color: var(--text-muted); margin-bottom: 8px; }
  .upload-zone p { font-size: 13px; color: var(--text-secondary); }
  .upload-zone span { color: var(--accent); font-weight: 500; }

  /* Toast */
  #toast { position: fixed; bottom: 24px; right: 24px; background: #1a1d23; color: white; padding: 10px 18px; border-radius: 10px; font-size: 13px; z-index: 9999; transform: translateY(60px); opacity: 0; transition: all 0.3s; display: flex; align-items: center; gap: 8px; }
  #toast.show { transform: translateY(0); opacity: 1; }
  #toast.success i { color: var(--green); }
  #toast.error i { color: var(--red); }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: #c0c4cb; }

  /* Loading spinner */
  .spinner { width: 16px; height: 16px; border: 2px solid rgba(255,255,255,0.3); border-top-color: white; border-radius: 50%; animation: spin 0.8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .thinking { display: flex; align-items: center; gap: 8px; color: var(--text-muted); font-size: 13px; }
</style>
</head>
<body>

<!-- SIDEBAR -->
<div id="sidebar">
  <div class="sidebar-header">
    <div class="sidebar-logo">
      <div class="sidebar-logo-icon"><i class="fas fa-brain"></i></div>
      <span class="sidebar-logo-text">RAG 知识库</span>
    </div>
    <div class="sidebar-sub">智能问答 · 知识管理</div>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <div class="stat-value" id="stat-docs">0</div>
      <div class="stat-label">文档数量</div>
      <div class="stat-badge badge-green" id="stat-docs-badge">↑ 知识库</div>
    </div>
    <div class="stat-card">
      <div class="stat-value" id="stat-chunks">0</div>
      <div class="stat-label">知识片段</div>
      <div class="stat-badge badge-orange" id="stat-chunks-badge">→ 向量化</div>
    </div>
    <div class="stat-card">
      <div class="stat-value" id="stat-chats">0</div>
      <div class="stat-label">问答次数</div>
      <div class="stat-badge badge-green">↑ 累计</div>
    </div>
    <div class="stat-card">
      <div class="stat-value" id="stat-cats">0</div>
      <div class="stat-label">分类数量</div>
      <div class="stat-badge" style="color:var(--purple)">→ 分类</div>
    </div>
  </div>

  <div class="sidebar-section">功能导航</div>

  <div class="nav-item active" id="nav-chat" onclick="switchTab('chat')">
    <div class="nav-item-left">
      <div class="nav-icon" style="background:var(--accent-light);color:var(--accent)"><i class="fas fa-comments"></i></div>
      <div>
        <div class="nav-label">智能问答</div>
        <div class="nav-sub">基于知识库的 AI 回答</div>
      </div>
    </div>
    <div class="nav-badge nb-up" id="chat-badge">AI</div>
  </div>

  <div class="nav-item" id="nav-kb" onclick="switchTab('kb')">
    <div class="nav-item-left">
      <div class="nav-icon" style="background:var(--green-light);color:var(--green)"><i class="fas fa-database"></i></div>
      <div>
        <div class="nav-label">知识库管理</div>
        <div class="nav-sub">上传 · 管理 · 检索</div>
      </div>
    </div>
    <div class="nav-badge nb-hot">管理</div>
  </div>

  <div class="nav-item" onclick="clearHistory()">
    <div class="nav-item-left">
      <div class="nav-icon" style="background:var(--orange-light);color:var(--orange)"><i class="fas fa-broom"></i></div>
      <div>
        <div class="nav-label">清除对话</div>
        <div class="nav-sub">清空历史记录</div>
      </div>
    </div>
  </div>

  <div class="nav-item" onclick="switchTab('kb');setTimeout(()=>document.getElementById('add-doc-btn').click(),100)">
    <div class="nav-item-left">
      <div class="nav-icon" style="background:var(--purple-light);color:var(--purple)"><i class="fas fa-upload"></i></div>
      <div>
        <div class="nav-label">上传文档</div>
        <div class="nav-sub">添加知识源</div>
      </div>
    </div>
    <div class="nav-badge" style="background:var(--purple-light);color:var(--purple)">新增</div>
  </div>

  <div class="sidebar-bottom">
    <div style="font-size:11px;color:var(--text-muted);text-align:center;">RAG System · Powered by GPT</div>
  </div>
</div>

<!-- MAIN -->
<div id="main">
  <div class="main-header">
    <h1>有什么想了解的？</h1>
    <p>我已接入您的知识库 —— 文档全文向量化，实时语义检索，用自然语言直接提问。</p>
  </div>

  <div class="tab-bar">
    <div class="tab active" id="tab-chat" onclick="switchTab('chat')"><i class="fas fa-comments"></i>智能问答</div>
    <div class="tab" id="tab-kb" onclick="switchTab('kb')"><i class="fas fa-book"></i>知识库</div>
  </div>

  <div id="content">
    <!-- CHAT VIEW -->
    <div id="chat-view">
      <div class="quick-actions" id="quick-actions">
        <div class="generate-banner">
          <div class="generate-banner-left">
            <div class="generate-banner-icon"><i class="fas fa-chart-bar"></i></div>
            <div>
              <div class="generate-banner-title">生成知识库摘要报告</div>
              <div class="generate-banner-sub">一键汇总所有文档的核心要点与知识图谱</div>
            </div>
          </div>
          <button class="btn-primary" onclick="quickAsk('请为我生成一份完整的知识库内容摘要，包括各文档的主要内容和核心要点')">
            <i class="fas fa-bolt" style="margin-right:5px"></i>生成摘要
          </button>
        </div>
        <div class="quick-grid">
          <div class="quick-card" onclick="quickAsk('知识库中有哪些文档？请列出所有文档名称和简要介绍')">
            <div class="quick-card-icon">📚</div>
            <div class="quick-card-title">知识库概览</div>
            <div class="quick-card-sub">查看所有已收录的文档列表</div>
          </div>
          <div class="quick-card" onclick="quickAsk('请分析知识库中最重要的知识点，并按主题分类整理')">
            <div class="quick-card-icon">🔍</div>
            <div class="quick-card-title">核心知识点</div>
            <div class="quick-card-sub">提取并整理关键知识</div>
          </div>
          <div class="quick-card" onclick="quickAsk('知识库中有没有互相矛盾或重复的内容？请指出')">
            <div class="quick-card-icon">⚡</div>
            <div class="quick-card-title">内容分析</div>
            <div class="quick-card-sub">检测重复与矛盾内容</div>
          </div>
          <div class="quick-card" onclick="quickAsk('根据知识库内容，你能提出哪些改进或补充建议？')">
            <div class="quick-card-icon">💡</div>
            <div class="quick-card-title">优化建议</div>
            <div class="quick-card-sub">获取知识库改进建议</div>
          </div>
        </div>
      </div>

      <div class="messages-area" id="messages"></div>

      <div class="chat-input-area">
        <div class="chip-bar">
          <div class="chip" onclick="quickAsk('帮我总结一下知识库的主要内容')"><i class="fas fa-chart-pie" style="color:var(--accent)"></i>内容总结</div>
          <div class="chip" onclick="quickAsk('知识库里有什么关于技术的内容？')"><i class="fas fa-trophy" style="color:var(--orange)"></i>技术检索</div>
          <div class="chip" onclick="quickAsk('有没有关于新客户的信息？')"><i class="fas fa-user-plus" style="color:var(--green)"></i>新增内容</div>
          <div class="chip" onclick="quickAsk('请找出知识库中最常被提及的关键词')"><i class="fas fa-redo" style="color:var(--purple)"></i>高频关键词</div>
          <div class="chip" onclick="quickAsk('知识库覆盖了哪些主题领域？')"><i class="fas fa-map" style="color:var(--red)"></i>主题领域</div>
        </div>
        <div class="input-box">
          <textarea id="chat-input" placeholder="向知识库提问 —— 销售数据、客户行为、产品信息..." rows="1" onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
          <button class="send-btn" id="send-btn" onclick="sendMessage()"><i class="fas fa-arrow-up"></i></button>
        </div>
      </div>
    </div>

    <!-- KB VIEW -->
    <div id="kb-view" class="hidden">
      <div class="kb-header">
        <div class="kb-header-left">
          <h2>知识库管理</h2>
          <p>管理您的文档资料，系统自动向量化以支持语义检索</p>
        </div>
        <div class="kb-toolbar">
          <button class="btn-outline" onclick="loadDocs()"><i class="fas fa-sync-alt"></i>刷新</button>
          <button class="btn-primary" id="add-doc-btn" onclick="openModal()"><i class="fas fa-plus" style="margin-right:5px"></i>添加文档</button>
        </div>
      </div>
      <div class="kb-content">
        <div class="doc-grid" id="doc-grid"></div>
      </div>
    </div>
  </div>
</div>

<!-- ADD DOC MODAL -->
<div class="modal-overlay hidden" id="modal">
  <div class="modal">
    <div class="modal-header">
      <h3><i class="fas fa-file-plus" style="color:var(--accent);margin-right:8px"></i>添加知识文档</h3>
      <button class="modal-close" onclick="closeModal()"><i class="fas fa-times"></i></button>
    </div>
    <div class="modal-body">
      <div class="form-group">
        <label class="form-label">文档名称 <span style="color:var(--red)">*</span></label>
        <input class="form-input" id="doc-name" placeholder="例：产品手册 v2.0"/>
      </div>
      <div class="form-group">
        <label class="form-label">分类</label>
        <select class="form-input form-select" id="doc-category">
          <option>通用</option>
          <option>产品文档</option>
          <option>技术规范</option>
          <option>销售资料</option>
          <option>客服知识</option>
          <option>培训材料</option>
          <option>法律合规</option>
          <option>其他</option>
        </select>
      </div>
      <div class="form-group">
        <label class="form-label">文档内容 <span style="color:var(--red)">*</span></label>
        <textarea class="form-input form-textarea" id="doc-content" placeholder="粘贴文档内容，系统将自动进行分块和向量化处理..."></textarea>
      </div>
      <div class="upload-zone" id="upload-zone" onclick="document.getElementById('file-input').click()" ondragover="dragOver(event)" ondragleave="dragLeave(event)" ondrop="dropFile(event)">
        <div class="upload-zone-icon"><i class="fas fa-cloud-upload-alt"></i></div>
        <p>拖拽文件至此或 <span>点击选择</span></p>
        <p style="font-size:11px;margin-top:5px;color:var(--text-muted)">支持 .txt、.md 文本文件</p>
        <input type="file" id="file-input" accept=".txt,.md" style="display:none" onchange="handleFile(event)"/>
      </div>
    </div>
    <div class="modal-footer">
      <button class="btn-cancel" onclick="closeModal()">取消</button>
      <button class="btn-primary" id="save-btn" onclick="saveDoc()"><i class="fas fa-magic" style="margin-right:5px"></i>向量化并保存</button>
    </div>
  </div>
</div>

<!-- TOAST -->
<div id="toast"><i class="fas fa-check-circle"></i><span id="toast-msg"></span></div>

<script>
let currentTab = 'chat'
let isStreaming = false

// ── Tab Switching ────────────────────────────────────────────────────────────
function switchTab(tab) {
  currentTab = tab
  document.getElementById('chat-view').classList.toggle('hidden', tab !== 'chat')
  document.getElementById('kb-view').classList.toggle('hidden', tab !== 'kb')
  document.getElementById('nav-chat').classList.toggle('active', tab === 'chat')
  document.getElementById('nav-kb').classList.toggle('active', tab === 'kb')
  document.getElementById('tab-chat').classList.toggle('active', tab === 'chat')
  document.getElementById('tab-kb').classList.toggle('active', tab === 'kb')
  if (tab === 'kb') loadDocs()
}

// ── Stats ────────────────────────────────────────────────────────────────────
async function loadStats() {
  try {
    const r = await fetch('/api/stats')
    const d = await r.json()
    document.getElementById('stat-docs').textContent = d.totalDocs
    document.getElementById('stat-chunks').textContent = d.totalChunks
    document.getElementById('stat-chats').textContent = d.chatCount
    document.getElementById('stat-cats').textContent = d.categories
  } catch(e) {}
}

// ── Documents ────────────────────────────────────────────────────────────────
const iconColors = ['doc-icon-blue','doc-icon-green','doc-icon-purple','doc-icon-orange']
const iconMap = {'产品文档':'fa-box','技术规范':'fa-cog','销售资料':'fa-chart-line','客服知识':'fa-headset','培训材料':'fa-graduation-cap','法律合规':'fa-balance-scale','通用':'fa-file-alt','其他':'fa-folder'}

async function loadDocs() {
  try {
    const r = await fetch('/api/documents')
    const docs = await r.json()
    const grid = document.getElementById('doc-grid')
    if (!docs.length) {
      grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1"><div class="empty-state-icon"><i class="fas fa-database"></i></div><p>知识库为空，点击「添加文档」开始构建知识库</p></div>'
      return
    }
    grid.innerHTML = docs.map((d, i) => {
      const colorClass = iconColors[i % 4]
      const iconClass = iconMap[d.category] || 'fa-file-alt'
      const date = new Date(d.createdAt).toLocaleDateString('zh-CN')
      const size = d.size > 1024 ? (d.size/1024).toFixed(1)+'KB' : d.size+'B'
      return \`<div class="doc-card">
        <div class="doc-card-header">
          <div class="doc-icon \${colorClass}"><i class="fas \${iconClass}"></i></div>
          <button class="doc-del" onclick="deleteDoc('\${d.id}','\${d.name}')" title="删除"><i class="fas fa-trash"></i></button>
        </div>
        <div class="doc-name">\${d.name}</div>
        <div class="doc-meta">\${d.chunkCount} 个片段 · \${size} · \${date}</div>
        <div class="doc-preview">\${d.preview}</div>
        <div class="doc-footer">
          <span class="doc-cat">\${d.category}</span>
          <span style="font-size:11px;color:var(--text-muted)"># \${d.id.slice(0,8)}</span>
        </div>
      </div>\`
    }).join('')
    loadStats()
  } catch(e) { showToast('加载失败: '+e.message, 'error') }
}

async function deleteDoc(id, name) {
  if (!confirm(\`确定删除「\${name}」？\`)) return
  await fetch('/api/documents/'+id, { method:'DELETE' })
  showToast('已删除「'+name+'」', 'success')
  loadDocs()
}

// ── Modal ────────────────────────────────────────────────────────────────────
function openModal() {
  document.getElementById('modal').classList.remove('hidden')
  document.getElementById('doc-name').focus()
}
function closeModal() {
  document.getElementById('modal').classList.add('hidden')
  document.getElementById('doc-name').value = ''
  document.getElementById('doc-content').value = ''
  document.getElementById('doc-category').value = '通用'
  document.getElementById('save-btn').disabled = false
  document.getElementById('save-btn').innerHTML = '<i class="fas fa-magic" style="margin-right:5px"></i>向量化并保存'
}
document.getElementById('modal').addEventListener('click', e => { if(e.target.id==='modal') closeModal() })

async function saveDoc() {
  const name = document.getElementById('doc-name').value.trim()
  const content = document.getElementById('doc-content').value.trim()
  const category = document.getElementById('doc-category').value
  if (!name) { showToast('请输入文档名称', 'error'); return }
  if (!content) { showToast('请输入文档内容', 'error'); return }

  const btn = document.getElementById('save-btn')
  btn.disabled = true
  btn.innerHTML = '<span class="spinner"></span> 向量化中...'

  try {
    const r = await fetch('/api/documents', {
      method: 'POST',
      headers: { 'Content-Type':'application/json' },
      body: JSON.stringify({ name, content, category })
    })
    const d = await r.json()
    if (d.error) throw new Error(d.error)
    showToast(\`「\${name}」已保存，生成 \${d.chunkCount} 个知识片段\`, 'success')
    closeModal()
    loadDocs()
    loadStats()
  } catch(e) {
    showToast('保存失败: '+e.message, 'error')
    btn.disabled = false
    btn.innerHTML = '<i class="fas fa-magic" style="margin-right:5px"></i>向量化并保存'
  }
}

// File upload
function handleFile(e) {
  const file = e.target.files[0]
  if (!file) return
  const reader = new FileReader()
  reader.onload = ev => {
    document.getElementById('doc-content').value = ev.target.result
    if (!document.getElementById('doc-name').value) {
      document.getElementById('doc-name').value = file.name.replace(/\.[^.]+$/, '')
    }
  }
  reader.readAsText(file)
}
function dragOver(e) { e.preventDefault(); e.currentTarget.classList.add('drag') }
function dragLeave(e) { e.currentTarget.classList.remove('drag') }
function dropFile(e) {
  e.preventDefault(); e.currentTarget.classList.remove('drag')
  const file = e.dataTransfer.files[0]
  if (!file) return
  const fake = { target: { files: [file] } }
  handleFile(fake)
}

// ── Chat ─────────────────────────────────────────────────────────────────────
function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage() }
}
function autoResize(el) {
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 120) + 'px'
}

function quickAsk(q) {
  document.getElementById('chat-input').value = q
  autoResize(document.getElementById('chat-input'))
  sendMessage()
}

function renderMsg(msg) {
  const el = document.getElementById('messages')
  const time = new Date(msg.timestamp).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
  const isUser = msg.role === 'user'
  const div = document.createElement('div')
  div.className = 'msg ' + msg.role
  div.id = msg.id || ''

  let sourcesHtml = ''
  if (msg.sources && msg.sources.length) {
    sourcesHtml = '<div class="msg-sources">' + msg.sources.map(s => \`<span class="source-tag"><i class="fas fa-link" style="margin-right:3px"></i>\${s}</span>\`).join('') + '</div>'
  }

  const contentHtml = isUser ? msg.content : (marked.parse ? marked.parse(msg.content) : msg.content)
  div.innerHTML = \`
    <div class="msg-avatar">\${isUser ? '<i class="fas fa-user"></i>' : '<i class="fas fa-robot"></i>'}</div>
    <div class="msg-bubble">
      <div class="msg-content" id="content-\${msg.id || ''}">\${contentHtml}</div>
      \${sourcesHtml}
      <div class="msg-time">\${time}</div>
    </div>\`
  el.appendChild(div)
  el.scrollTop = el.scrollHeight
  return div
}

function addTypingIndicator() {
  const el = document.getElementById('messages')
  const div = document.createElement('div')
  div.className = 'msg assistant'
  div.id = 'typing-indicator'
  div.innerHTML = \`<div class="msg-avatar"><i class="fas fa-robot"></i></div>
    <div class="msg-bubble"><div class="msg-content"><div class="thinking"><div class="typing-dots"><span></span><span></span><span></span></div>正在检索知识库...</div></div></div>\`
  el.appendChild(div)
  el.scrollTop = el.scrollHeight
}

async function sendMessage() {
  if (isStreaming) return
  const input = document.getElementById('chat-input')
  const q = input.value.trim()
  if (!q) return

  isStreaming = true
  document.getElementById('send-btn').disabled = true
  input.value = ''
  input.style.height = 'auto'

  // Hide quick actions after first message
  document.getElementById('quick-actions').style.display = 'none'

  // User message
  renderMsg({ role:'user', content: q, timestamp: new Date().toISOString() })

  // Typing indicator
  addTypingIndicator()

  try {
    const res = await fetch('/api/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ question: q })
    })

    if (!res.ok) {
      const err = await res.json()
      throw new Error(err.error || 'Request failed')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let answer = ''
    let sources = []
    let msgEl = null
    let contentEl = null
    const msgId = 'msg-' + Date.now()

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      const text = decoder.decode(value)
      const lines = text.split('\\n').filter(l => l.startsWith('data:'))
      for (const line of lines) {
        const payload = line.slice(5).trim()
        if (!payload) continue
        try {
          const data = JSON.parse(payload)
          if (data.type === 'sources') {
            sources = data.sources
            // Remove typing indicator, create answer bubble
            const ti = document.getElementById('typing-indicator')
            if (ti) ti.remove()
            msgEl = renderMsg({ role:'assistant', content:'', sources, timestamp: new Date().toISOString(), id: msgId })
            contentEl = document.getElementById('content-'+msgId)
          } else if (data.type === 'token' && contentEl) {
            answer += data.token
            contentEl.innerHTML = marked.parse ? marked.parse(answer) : answer
            document.getElementById('messages').scrollTop = document.getElementById('messages').scrollHeight
          } else if (data.type === 'done') {
            loadStats()
          }
        } catch(e) {}
      }
    }
  } catch(e) {
    const ti = document.getElementById('typing-indicator')
    if (ti) ti.remove()
    renderMsg({ role:'assistant', content:'❌ 请求失败: '+e.message, timestamp: new Date().toISOString() })
  }

  isStreaming = false
  document.getElementById('send-btn').disabled = false
  input.focus()
}

async function clearHistory() {
  if (!confirm('确定清空所有对话记录？')) return
  await fetch('/api/chat/history', { method:'DELETE' })
  document.getElementById('messages').innerHTML = ''
  document.getElementById('quick-actions').style.display = ''
  loadStats()
  showToast('对话已清空', 'success')
}

// ── Toast ────────────────────────────────────────────────────────────────────
function showToast(msg, type='success') {
  const t = document.getElementById('toast')
  const icon = t.querySelector('i')
  icon.className = type==='success' ? 'fas fa-check-circle' : 'fas fa-exclamation-circle'
  t.className = 'show ' + type
  document.getElementById('toast-msg').textContent = msg
  clearTimeout(t._timer)
  t._timer = setTimeout(()=>t.classList.remove('show'), 3000)
}

// ── Init ─────────────────────────────────────────────────────────────────────
loadStats()
</script>
</body>
</html>`)
})

export default app
