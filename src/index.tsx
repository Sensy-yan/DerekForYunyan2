import { Hono } from 'hono'
import { cors } from 'hono/cors'

const app = new Hono()
app.use('*', cors())

// ── In-memory store ──────────────────────────────────────────────────────────
interface Document {
  id: string
  name: string
  content: string
  category: string
  size: number
  fileType: string
  createdAt: string
  chunks: string[]
  embeddings: number[][]
}

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: string[]
  timestamp: string
  type?: 'chat' | 'report'
}

const documents: Map<string, Document> = new Map()
const chatHistory: Message[] = []

// ── Config ───────────────────────────────────────────────────────────────────
const OPENAI_API_KEY = process.env.GENSPARK_TOKEN || ''
const OPENAI_BASE_URL = 'https://www.genspark.ai/api/llm_proxy/v1'

// ── Helpers ───────────────────────────────────────────────────────────────────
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
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i] }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8)
}

async function embed(texts: string[]): Promise<number[][]> {
  const res = await fetch(`${OPENAI_BASE_URL}/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
    body: JSON.stringify({ model: 'text-embedding-3-small', input: texts }),
  })
  const data = await res.json() as any
  if (!data.data) throw new Error(data.error?.message || 'Embedding failed')
  return data.data.map((d: any) => d.embedding)
}

async function chatLLM(messages: { role: string; content: string }[], stream = false) {
  return fetch(`${OPENAI_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
    body: JSON.stringify({ model: 'gpt-5-mini', messages, stream }),
  })
}

// ── API: stats ────────────────────────────────────────────────────────────────
app.get('/api/stats', (c) => {
  const docs = Array.from(documents.values())
  return c.json({
    totalDocs: docs.length,
    totalChunks: docs.reduce((s, d) => s + d.chunks.length, 0),
    categories: new Set(docs.map(d => d.category)).size,
    chatCount: chatHistory.filter(m => m.role === 'user').length,
  })
})

// ── API: documents ────────────────────────────────────────────────────────────
app.get('/api/documents', (c) => {
  return c.json(Array.from(documents.values()).map(d => ({
    id: d.id, name: d.name, category: d.category, fileType: d.fileType,
    size: d.size, createdAt: d.createdAt, chunkCount: d.chunks.length,
    preview: d.content.slice(0, 120) + '...',
  })))
})

app.post('/api/documents', async (c) => {
  try {
    const { name, content, category, fileType } = await c.req.json()
    if (!name || !content) return c.json({ error: 'name and content required' }, 400)
    const chunks = chunkText(content)
    const embeddings = await embed(chunks)
    const doc: Document = {
      id: crypto.randomUUID(), name, content,
      category: category || '通用',
      fileType: fileType || 'text',
      size: new TextEncoder().encode(content).length,
      createdAt: new Date().toISOString(),
      chunks, embeddings,
    }
    documents.set(doc.id, doc)
    return c.json({ id: doc.id, name: doc.name, chunkCount: chunks.length })
  } catch (e: any) { return c.json({ error: e.message }, 500) }
})

app.delete('/api/documents/:id', (c) => {
  const id = c.req.param('id')
  if (!documents.has(id)) return c.json({ error: 'Not found' }, 404)
  documents.delete(id)
  return c.json({ success: true })
})

// ── API: chat history ─────────────────────────────────────────────────────────
app.get('/api/chat/history', (c) => c.json(chatHistory.slice(-100)))
app.delete('/api/chat/history', (c) => { chatHistory.length = 0; return c.json({ success: true }) })

// ── API: chat (SSE streaming) ─────────────────────────────────────────────────
app.post('/api/chat', async (c) => {
  try {
    const { question } = await c.req.json()
    if (!question) return c.json({ error: 'question required' }, 400)

    const [qEmb] = await embed([question])
    const scored: { text: string; docName: string; score: number }[] = []
    for (const doc of documents.values()) {
      for (let i = 0; i < doc.chunks.length; i++) {
        scored.push({ text: doc.chunks[i], docName: doc.name, score: cosineSim(qEmb, doc.embeddings[i]) })
      }
    }
    scored.sort((a, b) => b.score - a.score)
    const topK = scored.slice(0, 5)
    const context = topK.length > 0
      ? topK.map((s, i) => `[${i+1}] 来源: ${s.docName}\n${s.text}`).join('\n\n')
      : '（知识库中暂无相关文档）'
    const sources = [...new Set(topK.map(s => s.docName))]

    const systemPrompt = `你是一个专业的知识库问答助手。请根据以下检索到的知识库内容回答用户问题。回答要简洁准确，如果知识库中没有相关内容，请诚实告知。\n\n知识库内容：\n${context}`
    const messages = [
      { role: 'system', content: systemPrompt },
      ...chatHistory.slice(-6).map(m => ({ role: m.role, content: m.content })),
      { role: 'user', content: question },
    ]
    chatHistory.push({ role: 'user', content: question, timestamp: new Date().toISOString() })

    const upstream = await chatLLM(messages, true)
    if (!upstream.body) throw new Error('No stream body')

    let fullAnswer = ''
    const { readable, writable } = new TransformStream()
    const writer = writable.getWriter()
    const encoder = new TextEncoder()
    writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'sources', sources })}\n\n`));

    (async () => {
      const reader = upstream.body!.getReader()
      const dec = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        for (const line of dec.decode(value).split('\n').filter(l => l.startsWith('data:'))) {
          const payload = line.slice(5).trim()
          if (payload === '[DONE]') continue
          try {
            const token = JSON.parse(payload).choices?.[0]?.delta?.content || ''
            if (token) { fullAnswer += token; writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'token', token })}\n\n`)) }
          } catch {}
        }
      }
      chatHistory.push({ role: 'assistant', content: fullAnswer, sources, timestamp: new Date().toISOString() })
      writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      writer.close()
    })()

    return new Response(readable, {
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' },
    })
  } catch (e: any) { return c.json({ error: e.message }, 500) }
})

// ── API: generate report (SSE) ────────────────────────────────────────────────
app.post('/api/report', async (c) => {
  try {
    const { reportType } = await c.req.json()
    const docs = Array.from(documents.values())
    if (!docs.length) return c.json({ error: '知识库为空，请先上传文档' }, 400)

    const docSummaries = docs.map(d => `【${d.name}】(${d.category})\n${d.content.slice(0, 600)}`).join('\n\n---\n\n')
    const reportPrompts: Record<string, string> = {
      summary: `请为以下知识库内容生成一份完整的综合摘要报告，包括：\n1. 知识库整体概况\n2. 各文档核心内容摘要\n3. 主要知识点归纳\n4. 内容分类与主题分布\n\n请用Markdown格式输出，结构清晰。`,
      analysis: `请对以下知识库内容进行深度分析报告，包括：\n1. 内容覆盖度分析\n2. 关键信息提取\n3. 知识关联性分析\n4. 存在的信息空白或不足\n5. 改进建议\n\n请用Markdown格式输出。`,
      extract: `请从以下知识库内容中提取关键信息报告，包括：\n1. 高频关键词（Top 20）\n2. 核心概念与定义\n3. 重要数据与事实\n4. 行动项与建议\n\n请用Markdown格式输出。`,
    }

    const prompt = reportPrompts[reportType] || reportPrompts.summary
    const systemPrompt = `你是一个专业的知识分析师，擅长从文档中提炼关键信息并生成结构化报告。\n\n知识库内容如下：\n\n${docSummaries}`
    const messages = [{ role: 'system', content: systemPrompt }, { role: 'user', content: prompt }]

    const upstream = await chatLLM(messages, true)
    if (!upstream.body) throw new Error('No stream body')

    let fullReport = ''
    const { readable, writable } = new TransformStream()
    const writer = writable.getWriter()
    const encoder = new TextEncoder()
    writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'start', reportType })}\n\n`));

    (async () => {
      const reader = upstream.body!.getReader()
      const dec = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        for (const line of dec.decode(value).split('\n').filter(l => l.startsWith('data:'))) {
          const payload = line.slice(5).trim()
          if (payload === '[DONE]') continue
          try {
            const token = JSON.parse(payload).choices?.[0]?.delta?.content || ''
            if (token) { fullReport += token; writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'token', token })}\n\n`)) }
          } catch {}
        }
      }
      chatHistory.push({ role: 'assistant', content: fullReport, timestamp: new Date().toISOString(), type: 'report' })
      writer.write(encoder.encode(`data: ${JSON.stringify({ type: 'done' })}\n\n`))
      writer.close()
    })()

    return new Response(readable, {
      headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' },
    })
  } catch (e: any) { return c.json({ error: e.message }, 500) }
})

// ── API: vision (image OCR via LLM) ──────────────────────────────────────────
app.post('/api/vision', async (c) => {
  try {
    const { image, fileName } = await c.req.json()
    const res = await fetch(`${OPENAI_BASE_URL}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
      body: JSON.stringify({
        model: 'gpt-5-mini',
        messages: [{
          role: 'user',
          content: [
            { type: 'text', text: `请详细描述并提取这张图片（文件名：${fileName}）中的所有文字内容、数据、图表信息。如果有表格请转为文字描述，如果有图表请说明其内容。输出格式为纯文本，便于后续检索。` },
            { type: 'image_url', image_url: { url: image } }
          ]
        }],
        max_tokens: 2000,
      }),
    })
    const data = await res.json() as any
    const text = data.choices?.[0]?.message?.content || `[图片文件: ${fileName}]`
    return c.json({ text })
  } catch (e: any) {
    return c.json({ text: `[图片文件解析失败: ${e.message}]` })
  }
})

// ── API: parse file (PDF / Word / Excel) ──────────────────────────────────────
app.post('/api/parse-file', async (c) => {
  try {
    const { fileName, fileType, data } = await c.req.json()
    // Convert base64 back to buffer
    const binaryStr = atob(data)
    const bytes = new Uint8Array(binaryStr.length)
    for (let i = 0; i < binaryStr.length; i++) bytes[i] = binaryStr.charCodeAt(i)

    let text = ''

    if (fileType === 'pdf') {
      // For PDF: ask LLM to describe what it can based on file name, and extract raw text heuristically
      // Since we can't run pdf-parse in CF Workers, we extract readable ASCII from the binary
      const rawText = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
      // Extract readable text sequences (length > 3)
      const readable = rawText.match(/[\x20-\x7E\u4e00-\u9fff]{4,}/g) || []
      text = readable.join(' ').slice(0, 8000)
      if (text.length < 100) {
        text = `[PDF文件: ${fileName}，内容提取有限，请尝试将PDF另存为文本格式后重新上传]`
      }
    } else if (['doc', 'docx'].includes(fileType)) {
      // Extract readable text from Word XML
      const rawText = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
      const xmlTexts = rawText.match(/<w:t[^>]*>([^<]+)<\/w:t>/g) || []
      if (xmlTexts.length > 0) {
        text = xmlTexts.map(t => t.replace(/<[^>]+>/g, '')).join(' ')
      } else {
        const readable = rawText.match(/[\x20-\x7E\u4e00-\u9fff]{4,}/g) || []
        text = readable.join(' ').slice(0, 8000)
      }
      if (!text.trim()) text = `[Word文件: ${fileName}，请尝试将内容复制后粘贴]`
    } else if (['xls', 'xlsx'].includes(fileType)) {
      // Extract readable text from Excel XML
      const rawText = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
      const cells = rawText.match(/<t>([^<]+)<\/t>/g) || []
      if (cells.length > 0) {
        text = cells.map(t => t.replace(/<[^>]+>/g, '')).join('\t')
      } else {
        const readable = rawText.match(/[\x20-\x7E\u4e00-\u9fff]{3,}/g) || []
        text = readable.filter(s => !s.startsWith('PK') && !s.includes('<?xml')).join(' ').slice(0, 8000)
      }
      if (!text.trim()) text = `[Excel文件: ${fileName}，请尝试将内容另存为CSV后上传]`
    }

    return c.json({ text: text || `[文件: ${fileName}，内容解析为空]` })
  } catch (e: any) {
    return c.json({ text: `[文件解析失败: ${e.message}]` })
  }
})

// ── API: document detail ──────────────────────────────────────────────────────
app.get('/api/documents/:id', (c) => {
  const id = c.req.param('id')
  const doc = documents.get(id)
  if (!doc) return c.json({ error: 'Not found' }, 404)
  return c.json({ id: doc.id, name: doc.name, category: doc.category, fileType: doc.fileType, size: doc.size, createdAt: doc.createdAt, chunkCount: doc.chunks.length, content: doc.content.slice(0, 3000) })
})

// ── Frontend ──────────────────────────────────────────────────────────────────
app.get('*', (c) => {
  return c.html(`<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>RAG 知识库问答系统</title>
<link href="https://cdn.jsdelivr.net/npm/@fortawesome/fontawesome-free@6.4.0/css/all.min.css" rel="stylesheet"/>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root{
  --bg:#f7f8fa;--sb:#fff;--card:#fff;--border:#e8eaed;
  --tp:#1a1d23;--ts:#6b7280;--tm:#9ca3af;
  --accent:#2563eb;--al:#eff6ff;--ah:#1d4ed8;
  --green:#10b981;--gl:#ecfdf5;
  --orange:#f59e0b;--ol:#fffbeb;
  --red:#ef4444;--rl:#fef2f2;
  --purple:#8b5cf6;--pl:#f5f3ff;
  --sb-w:260px;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,sans-serif;background:var(--bg);color:var(--tp);height:100vh;display:flex;overflow:hidden;font-size:14px}

/* ══ SIDEBAR ══ */
#sidebar{width:var(--sb-w);min-width:var(--sb-w);background:var(--sb);border-right:1px solid var(--border);display:flex;flex-direction:column;height:100vh;overflow:hidden}
.sb-head{padding:18px 16px 14px;border-bottom:1px solid var(--border);flex-shrink:0}
.sb-logo{display:flex;align-items:center;gap:10px;margin-bottom:3px}
.sb-logo-ico{width:30px;height:30px;background:var(--accent);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:13px;flex-shrink:0}
.sb-logo-txt{font-size:14px;font-weight:700}
.sb-logo-sub{font-size:10px;color:var(--tm);margin-left:40px}
/* stats strip */
.sb-stats{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:10px 12px;border-bottom:1px solid var(--border);flex-shrink:0}
.sb-stat{background:var(--bg);border-radius:8px;padding:8px 10px}
.sb-stat-v{font-size:18px;font-weight:700;line-height:1.1}
.sb-stat-l{font-size:10px;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;margin-top:1px}
.sb-stat-b{font-size:10px;font-weight:600;margin-top:2px}
/* nav */
.sb-nav{flex:1;overflow-y:auto;padding:8px 0 0}
.sb-sec{padding:6px 14px 3px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:var(--tm)}
.nav-item{display:flex;align-items:center;justify-content:space-between;padding:8px 12px;margin:1px 8px;border-radius:8px;cursor:pointer;transition:background .12s;user-select:none}
.nav-item:hover{background:var(--bg)}
.nav-item.active{background:var(--al)}
.nav-l{display:flex;align-items:center;gap:9px;min-width:0}
.nav-ico{width:26px;height:26px;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0}
.nav-txt{min-width:0}
.nav-lbl{font-size:13px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.nav-sub{font-size:10px;color:var(--tm);margin-top:1px}
.nav-bdg{font-size:10px;font-weight:700;padding:2px 7px;border-radius:20px;flex-shrink:0}
.nb-blue{background:var(--al);color:var(--accent)}
.nb-green{background:var(--gl);color:var(--green)}
.nb-orange{background:var(--ol);color:var(--orange)}
.nb-new{background:var(--accent);color:#fff}
/* history in sidebar */
.hist-list{margin:0 8px 0;border-radius:8px;overflow:hidden;background:var(--bg);border:1px solid var(--border)}
.hist-item{padding:9px 12px;cursor:pointer;border-bottom:1px solid var(--border);transition:background .12s;position:relative}
.hist-item:last-child{border-bottom:none}
.hist-item:hover{background:#f0f4ff}
.hist-item.active-sess{background:var(--al)}
.hist-item-q{font-size:12px;font-weight:500;color:var(--tp);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hist-item-meta{font-size:10px;color:var(--tm);margin-top:3px;display:flex;gap:6px;align-items:center}
.hist-item-del{position:absolute;right:8px;top:50%;transform:translateY(-50%);width:20px;height:20px;border:none;background:none;cursor:pointer;color:var(--tm);border-radius:4px;display:none;align-items:center;justify-content:center;font-size:11px}
.hist-item:hover .hist-item-del{display:flex}
.hist-item-del:hover{background:var(--rl);color:var(--red)}
.hist-expand{padding:8px 12px;font-size:11px;color:var(--accent);cursor:pointer;text-align:center;border-top:1px solid var(--border);display:flex;align-items:center;justify-content:center;gap:5px}
.hist-expand:hover{background:var(--al)}
.hist-empty{padding:16px;text-align:center;color:var(--tm);font-size:12px}
.sb-bottom{padding:10px 12px;border-top:1px solid var(--border);flex-shrink:0}

/* ══ MAIN ══ */
#main{flex:1;display:flex;flex-direction:column;height:100vh;overflow:hidden;min-width:0}

/* ══ VIEW SYSTEM ══ */
.view{flex:1;display:flex;flex-direction:column;overflow:hidden}
.view.hidden{display:none}

/* ── CHAT VIEW ── */
#view-chat{background:var(--bg)}
.chat-topbar{padding:16px 28px 0;flex-shrink:0}
.chat-topbar h1{font-size:20px;font-weight:700}
.chat-topbar p{font-size:12.5px;color:var(--ts);margin-top:3px;line-height:1.5}
.quick-zone{padding:14px 28px;flex-shrink:0}
.gen-banner{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:13px 16px;display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.gen-banner-l{display:flex;align-items:center;gap:11px}
.gen-ico{width:34px;height:34px;background:var(--al);border-radius:8px;display:flex;align-items:center;justify-content:center;color:var(--accent);font-size:14px}
.gen-title{font-size:13px;font-weight:600}
.gen-sub{font-size:11px;color:var(--ts);margin-top:2px}
.qgrid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.qcard{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px;cursor:pointer;transition:all .15s}
.qcard:hover{border-color:var(--accent);box-shadow:0 2px 8px rgba(37,99,235,.08)}
.qcard-ico{font-size:17px;margin-bottom:6px}
.qcard-t{font-size:12.5px;font-weight:600}
.qcard-s{font-size:11px;color:var(--ts);margin-top:2px}
/* messages */
.msgs{flex:1;overflow-y:auto;padding:6px 28px 0;display:flex;flex-direction:column;gap:12px}
.msg{display:flex;gap:9px}
.msg.user{flex-direction:row-reverse}
.msg-av{width:30px;height:30px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;flex-shrink:0;margin-top:2px}
.msg.assistant .msg-av{background:var(--accent);color:#fff}
.msg.user .msg-av{background:var(--purple);color:#fff}
.msg-bbl{max-width:74%}
.msg.user .msg-bbl{align-items:flex-end;display:flex;flex-direction:column}
.msg-cnt{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:11px 13px;font-size:13px;line-height:1.65;color:var(--tp)}
.msg.user .msg-cnt{background:var(--accent);border-color:var(--accent);color:#fff;border-radius:12px 4px 12px 12px}
.msg.assistant .msg-cnt{border-radius:4px 12px 12px 12px}
.msg-cnt p{margin-bottom:5px}.msg-cnt p:last-child{margin-bottom:0}
.msg-cnt ul,.msg-cnt ol{padding-left:16px;margin:5px 0}
.msg-cnt li{margin-bottom:2px}
.msg-cnt h1,.msg-cnt h2,.msg-cnt h3{font-weight:700;margin:8px 0 4px}
.msg-cnt h1{font-size:15px}.msg-cnt h2{font-size:13.5px}.msg-cnt h3{font-size:13px}
.msg-cnt code{background:rgba(0,0,0,.06);padding:1px 5px;border-radius:4px;font-size:11.5px}
.msg-cnt pre{background:rgba(0,0,0,.04);padding:10px;border-radius:8px;overflow-x:auto;margin:5px 0}
.msg-cnt blockquote{border-left:3px solid var(--border);padding-left:10px;color:var(--ts);margin:5px 0}
.msg-cnt strong{font-weight:700}
.msg-cnt table{border-collapse:collapse;width:100%;margin:6px 0;font-size:12px}
.msg-cnt th,.msg-cnt td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.msg-cnt th{background:var(--bg);font-weight:600}
.msg-srcs{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.src-tag{background:var(--al);color:var(--accent);font-size:11px;padding:2px 8px;border-radius:20px;font-weight:500}
.msg-time{font-size:10px;color:var(--tm);margin-top:4px;padding:0 3px}
.msg.user .msg-time{text-align:right}
.report-badge{background:var(--pl);color:var(--purple);font-size:11px;padding:2px 9px;border-radius:20px;font-weight:600;margin-bottom:5px;display:inline-flex;align-items:center;gap:4px}
.typing-dots{display:flex;gap:4px}
.typing-dots span{width:6px;height:6px;background:var(--tm);border-radius:50%;animation:tdot 1.2s infinite}
.typing-dots span:nth-child(2){animation-delay:.2s}
.typing-dots span:nth-child(3){animation-delay:.4s}
@keyframes tdot{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
.thinking{display:flex;align-items:center;gap:8px;color:var(--tm);font-size:12.5px}
/* report panel */
.report-panel{flex-shrink:0;padding:0 28px 6px;display:none}
.report-panel.show{display:block}
.rcards{display:flex;gap:8px;margin-bottom:10px}
.rcard{flex:1;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:11px;cursor:pointer;transition:all .15s;text-align:center}
.rcard:hover{border-color:var(--accent)}
.rcard.sel{border-color:var(--accent);background:var(--al)}
.rcard-ico{font-size:18px;margin-bottom:5px}
.rcard-t{font-size:12px;font-weight:600}
.rcard-s{font-size:11px;color:var(--ts);margin-top:2px}
.report-acts{display:flex;justify-content:flex-end;gap:8px}
/* upload progress */
.upl-prog{background:var(--al);border-radius:8px;padding:7px 12px;font-size:12px;color:var(--accent);display:flex;align-items:center;gap:8px;margin:0 28px 6px;flex-shrink:0}
.upl-prog.hidden{display:none}
/* input area */
.input-area{padding:10px 28px 18px;flex-shrink:0}
.chip-bar{display:flex;gap:6px;margin-bottom:8px;flex-wrap:wrap}
.chip{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:4px 11px;font-size:11.5px;color:var(--ts);cursor:pointer;transition:all .12s;display:flex;align-items:center;gap:4px;white-space:nowrap}
.chip:hover{border-color:var(--accent);color:var(--accent);background:var(--al)}
.input-wrap{background:var(--card);border:1.5px solid var(--border);border-radius:14px;transition:border-color .15s;overflow:hidden}
.input-wrap:focus-within{border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.07)}
.file-prev-bar{display:flex;flex-wrap:wrap;gap:5px;padding:9px 12px 0}
.file-prev-bar:empty{display:none}
.f-chip{display:flex;align-items:center;gap:5px;background:var(--bg);border:1px solid var(--border);border-radius:7px;padding:4px 8px;font-size:11.5px}
.f-chip-ico{font-size:12px}
.f-chip-nm{max-width:110px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.f-chip-sz{color:var(--tm);font-size:10px}
.f-chip-del{width:14px;height:14px;border:none;background:none;cursor:pointer;color:var(--tm);border-radius:3px;display:flex;align-items:center;justify-content:center;font-size:10px}
.f-chip-del:hover{background:var(--rl);color:var(--red)}
.f-chip.processing{opacity:.6}
.f-chip.done .f-chip-ico{color:var(--green)}
.f-chip.error{border-color:var(--rl)}
.input-row{display:flex;align-items:flex-end;gap:7px;padding:9px 11px}
#chat-input{flex:1;border:none;outline:none;font-size:13px;color:var(--tp);background:transparent;resize:none;font-family:inherit;min-height:20px;max-height:96px;line-height:1.5}
#chat-input::placeholder{color:var(--tm)}
.act-btns{display:flex;align-items:center;gap:5px;flex-shrink:0}
.ico-btn{width:30px;height:30px;border:1px solid var(--border);border-radius:7px;display:flex;align-items:center;justify-content:center;cursor:pointer;background:var(--bg);color:var(--ts);font-size:12px;transition:all .12s;position:relative;flex-shrink:0}
.ico-btn:hover{border-color:var(--accent);color:var(--accent);background:var(--al)}
.ico-btn input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.ico-btn.active-rpt{border-color:var(--accent);color:var(--accent);background:var(--al)}
.send-btn{width:32px;height:32px;background:var(--accent);border:none;border-radius:8px;display:flex;align-items:center;justify-content:center;color:#fff;cursor:pointer;transition:background .12s;flex-shrink:0}
.send-btn:hover{background:var(--ah)}
.send-btn:disabled{background:var(--border);cursor:not-allowed}

/* ── KB VIEW ── */
#view-kb{background:var(--bg)}
.kb-topbar{background:var(--card);border-bottom:1px solid var(--border);padding:0 28px;flex-shrink:0}
.kb-topbar-inner{display:flex;align-items:center;justify-content:space-between;padding:16px 0 14px}
.kb-title{font-size:18px;font-weight:700}
.kb-subtitle{font-size:12px;color:var(--ts);margin-top:2px}
.kb-actions{display:flex;gap:8px;align-items:center}
/* kb stats row */
.kb-stats-row{display:flex;gap:12px;padding:14px 28px 0;flex-shrink:0}
.kb-stat-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 16px;flex:1;display:flex;align-items:center;gap:12px}
.kb-stat-ico{width:36px;height:36px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0}
.kb-stat-v{font-size:20px;font-weight:700;line-height:1}
.kb-stat-l{font-size:11px;color:var(--ts);margin-top:2px}
/* kb toolbar */
.kb-toolbar{display:flex;align-items:center;gap:10px;padding:12px 28px;flex-shrink:0}
.kb-search{flex:1;display:flex;align-items:center;gap:8px;background:var(--card);border:1.5px solid var(--border);border-radius:9px;padding:7px 12px;transition:border-color .15s}
.kb-search:focus-within{border-color:var(--accent)}
.kb-search input{flex:1;border:none;outline:none;font-size:13px;background:transparent;color:var(--tp)}
.kb-search input::placeholder{color:var(--tm)}
.kb-filter{display:flex;gap:6px}
.filter-btn{padding:6px 12px;border-radius:7px;font-size:12px;font-weight:500;cursor:pointer;border:1px solid var(--border);background:var(--card);color:var(--ts);transition:all .12s;white-space:nowrap}
.filter-btn:hover{border-color:var(--accent);color:var(--accent)}
.filter-btn.active{background:var(--accent);color:#fff;border-color:var(--accent)}
/* doc table */
.kb-body{flex:1;overflow-y:auto;padding:0 28px 24px}
.doc-table{width:100%;border-collapse:collapse;margin-top:2px}
.doc-table th{font-size:11px;font-weight:700;color:var(--tm);text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left;border-bottom:1px solid var(--border);white-space:nowrap}
.doc-table td{padding:11px 12px;border-bottom:1px solid var(--border);font-size:12.5px;vertical-align:middle}
.doc-table tr:hover td{background:rgba(37,99,235,.02)}
.doc-table tbody tr:last-child td{border-bottom:none}
.doc-ico-cell{display:flex;align-items:center;gap:10px}
.doc-ico-wrap{width:34px;height:34px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0}
.doc-name-cell{font-weight:600;color:var(--tp);max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.doc-preview-cell{font-size:11.5px;color:var(--ts);max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cat-badge{padding:2px 9px;border-radius:20px;font-size:11px;font-weight:500;background:var(--al);color:var(--accent)}
.cat-badge.产品文档{background:#dbeafe;color:#1d4ed8}
.cat-badge.技术规范{background:var(--pl);color:var(--purple)}
.cat-badge.销售资料{background:var(--gl);color:var(--green)}
.cat-badge.客服知识{background:#fef9c3;color:#a16207}
.cat-badge.培训材料{background:var(--ol);color:var(--orange)}
.cat-badge.法律合规{background:var(--rl);color:var(--red)}
.cat-badge.图片资料{background:var(--pl);color:var(--purple)}
.cat-badge.数据表格{background:var(--gl);color:var(--green)}
.row-actions{display:flex;gap:4px;align-items:center}
.row-btn{width:26px;height:26px;border:none;background:transparent;cursor:pointer;border-radius:6px;display:flex;align-items:center;justify-content:center;color:var(--tm);font-size:12px;transition:all .12s}
.row-btn:hover{background:var(--bg)}
.row-btn.preview:hover{background:var(--al);color:var(--accent)}
.row-btn.del:hover{background:var(--rl);color:var(--red)}
.row-btn.ask:hover{background:var(--gl);color:var(--green)}
/* checkbox */
.doc-check{width:15px;height:15px;cursor:pointer;accent-color:var(--accent)}
.kb-bulk-bar{display:none;align-items:center;gap:10px;padding:8px 16px;background:var(--al);border-radius:8px;margin:0 28px 8px;font-size:13px;flex-shrink:0}
.kb-bulk-bar.show{display:flex}
/* doc detail panel */
.doc-detail-overlay{position:fixed;inset:0;background:rgba(0,0,0,.35);z-index:200;display:flex;align-items:flex-start;justify-content:flex-end;backdrop-filter:blur(2px)}
.doc-detail-overlay.hidden{display:none}
.doc-detail-panel{width:480px;height:100vh;background:#fff;box-shadow:-8px 0 30px rgba(0,0,0,.12);display:flex;flex-direction:column;overflow:hidden;animation:slideIn .2s ease}
@keyframes slideIn{from{transform:translateX(100%)}to{transform:translateX(0)}}
.ddp-head{padding:18px 20px 14px;border-bottom:1px solid var(--border);display:flex;align-items:flex-start;justify-content:space-between;flex-shrink:0}
.ddp-title{font-size:15px;font-weight:700;line-height:1.3;margin-right:12px}
.ddp-close{width:28px;height:28px;border:none;background:var(--bg);border-radius:7px;cursor:pointer;display:flex;align-items:center;justify-content:center;color:var(--ts);font-size:12px;flex-shrink:0}
.ddp-meta{display:flex;flex-wrap:wrap;gap:8px;padding:12px 20px;border-bottom:1px solid var(--border);flex-shrink:0}
.ddp-meta-item{display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--ts)}
.ddp-meta-item i{color:var(--tm);font-size:11px}
.ddp-body{flex:1;overflow-y:auto;padding:16px 20px}
.ddp-content{font-size:12.5px;line-height:1.7;color:var(--ts);white-space:pre-wrap;word-break:break-all}
.ddp-footer{padding:12px 20px;border-top:1px solid var(--border);display:flex;gap:8px;flex-shrink:0}
/* kb empty */
.kb-empty{text-align:center;padding:60px 20px;color:var(--tm)}
.kb-empty-ico{font-size:48px;opacity:.2;margin-bottom:14px}
/* kb upload zone inline */
.kb-upload-zone{border:2px dashed var(--border);border-radius:12px;padding:28px;text-align:center;cursor:pointer;transition:all .15s;margin:14px 28px}
.kb-upload-zone:hover,.kb-upload-zone.drag{border-color:var(--accent);background:var(--al)}
.kbuz-ico{font-size:28px;color:var(--tm);margin-bottom:8px}

/* ── Buttons ── */
.btn-primary{background:var(--accent);color:#fff;border:none;border-radius:8px;padding:7px 15px;font-size:13px;font-weight:600;cursor:pointer;transition:background .12s;white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.btn-primary:hover{background:var(--ah)}
.btn-outline{background:#fff;color:var(--tp);border:1px solid var(--border);border-radius:8px;padding:6px 13px;font-size:13px;font-weight:500;cursor:pointer;transition:all .12s;display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.btn-outline:hover{border-color:var(--accent);color:var(--accent)}
.btn-danger{background:var(--red);color:#fff;border:none;border-radius:8px;padding:6px 13px;font-size:13px;font-weight:500;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.btn-cancel{background:var(--bg);color:var(--tp);border:1px solid var(--border);border-radius:8px;padding:6px 13px;font-size:13px;cursor:pointer}

/* ── Toast ── */
#toast{position:fixed;bottom:22px;right:22px;background:#1a1d23;color:#fff;padding:9px 16px;border-radius:10px;font-size:13px;z-index:9999;transform:translateY(60px);opacity:0;transition:all .3s;display:flex;align-items:center;gap:8px;pointer-events:none}
#toast.show{transform:translateY(0);opacity:1}
#toast.success i{color:var(--green)}
#toast.error i{color:var(--red)}
#toast.info i{color:var(--orange)}

/* ── Scrollbar ── */
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}

/* ── Misc ── */
.spinner{width:14px;height:14px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite;display:inline-block}
.sp-dark{border-color:rgba(37,99,235,.2);border-top-color:var(--accent)}
@keyframes spin{to{transform:rotate(360deg)}}
.badge-dot{width:7px;height:7px;background:var(--green);border-radius:50%;display:inline-block;margin-right:4px}
</style>
</head>
<body>

<!-- ════════════════════ SIDEBAR ════════════════════ -->
<div id="sidebar">
  <div class="sb-head">
    <div class="sb-logo">
      <div class="sb-logo-ico"><i class="fas fa-brain"></i></div>
      <span class="sb-logo-txt">RAG 知识库</span>
    </div>
    <div class="sb-logo-sub">智能问答 · 知识管理</div>
  </div>

  <!-- Stats -->
  <div class="sb-stats">
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-docs">0</div>
      <div class="sb-stat-l">文档数量</div>
      <div class="sb-stat-b" style="color:var(--green)">↑ 知识库</div>
    </div>
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-chunks">0</div>
      <div class="sb-stat-l">知识片段</div>
      <div class="sb-stat-b" style="color:var(--orange)">→ 向量化</div>
    </div>
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-chats">0</div>
      <div class="sb-stat-l">问答次数</div>
      <div class="sb-stat-b" style="color:var(--accent)">↑ 累计</div>
    </div>
    <div class="sb-stat">
      <div class="sb-stat-v" id="stat-cats">0</div>
      <div class="sb-stat-l">分类数量</div>
      <div class="sb-stat-b" style="color:var(--purple)">→ 分类</div>
    </div>
  </div>

  <div class="sb-nav" id="sb-nav">
    <div class="sb-sec">功能导航</div>

    <!-- 1. 新建对话 -->
    <div class="nav-item" id="nav-new" onclick="newChat()">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--accent);color:#fff"><i class="fas fa-plus"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">新建对话</div>
          <div class="nav-sub">开启全新问答会话</div>
        </div>
      </div>
      <div class="nav-bdg nb-new">新建</div>
    </div>

    <!-- 2. 知识库管理 -->
    <div class="nav-item" id="nav-kb" onclick="switchView('kb')">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--gl);color:var(--green)"><i class="fas fa-database"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">知识库管理</div>
          <div class="nav-sub">文档管理 · 搜索 · 统计</div>
        </div>
      </div>
      <div class="nav-bdg nb-green" id="nav-kb-bdg">0</div>
    </div>

    <!-- 3. 对话历史 (expandable in sidebar) -->
    <div class="nav-item" id="nav-hist-toggle" onclick="toggleHistory()">
      <div class="nav-l">
        <div class="nav-ico" style="background:var(--ol);color:var(--orange)"><i class="fas fa-history"></i></div>
        <div class="nav-txt">
          <div class="nav-lbl">对话历史</div>
          <div class="nav-sub">查看与恢复历史对话</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:6px">
        <div class="nav-bdg nb-orange" id="nav-hist-bdg">0</div>
        <i class="fas fa-chevron-down" id="hist-chevron" style="font-size:10px;color:var(--tm);transition:transform .2s"></i>
      </div>
    </div>

    <!-- History list (collapsible) -->
    <div id="hist-panel" style="margin:0 8px 6px;display:none">
      <div id="hist-list-inner"></div>
    </div>

  </div><!-- /sb-nav -->

  <div class="sb-bottom">
    <div style="font-size:11px;color:var(--tm);text-align:center;display:flex;align-items:center;justify-content:center;gap:6px">
      <span class="badge-dot"></span>RAG System · Powered by GPT
    </div>
  </div>
</div><!-- /sidebar -->


<!-- ════════════════════ MAIN ════════════════════ -->
<div id="main">

  <!-- ─── CHAT VIEW ─── -->
  <div class="view" id="view-chat">
    <div class="chat-topbar">
      <h1 id="chat-title">有什么想了解的？</h1>
      <p>我已接入您的知识库 —— 文档全文向量化，实时语义检索，用自然语言直接提问。</p>
    </div>

    <!-- Quick actions -->
    <div class="quick-zone" id="quick-zone">
      <div class="gen-banner">
        <div class="gen-banner-l">
          <div class="gen-ico"><i class="fas fa-chart-bar"></i></div>
          <div>
            <div class="gen-title">生成知识库摘要报告</div>
            <div class="gen-sub">一键汇总所有文档的核心要点与知识图谱</div>
          </div>
        </div>
        <button class="btn-primary" onclick="quickAsk('请为我生成一份完整的知识库内容摘要，包括各文档的主要内容和核心要点')">
          <i class="fas fa-bolt"></i>生成摘要
        </button>
      </div>
      <div class="qgrid">
        <div class="qcard" onclick="quickAsk('知识库中有哪些文档？请列出所有文档名称和简要介绍')">
          <div class="qcard-ico">📚</div><div class="qcard-t">知识库概览</div><div class="qcard-s">查看已收录的文档列表</div>
        </div>
        <div class="qcard" onclick="quickAsk('请分析知识库中最重要的知识点，并按主题分类整理')">
          <div class="qcard-ico">🔍</div><div class="qcard-t">核心知识点</div><div class="qcard-s">提取并整理关键知识</div>
        </div>
        <div class="qcard" onclick="quickAsk('知识库中有没有互相矛盾或重复的内容？请指出')">
          <div class="qcard-ico">⚡</div><div class="qcard-t">内容分析</div><div class="qcard-s">检测重复与矛盾内容</div>
        </div>
        <div class="qcard" onclick="quickAsk('根据知识库内容，你能提出哪些改进或补充建议？')">
          <div class="qcard-ico">💡</div><div class="qcard-t">优化建议</div><div class="qcard-s">获取知识库改进建议</div>
        </div>
      </div>
    </div>

    <!-- Messages -->
    <div class="msgs" id="msgs"></div>

    <!-- Report panel -->
    <div class="report-panel" id="report-panel">
      <div class="rcards">
        <div class="rcard sel" id="rc-summary" onclick="selReport('summary')">
          <div class="rcard-ico">📋</div><div class="rcard-t">综合摘要</div><div class="rcard-s">全库概述与要点</div>
        </div>
        <div class="rcard" id="rc-analysis" onclick="selReport('analysis')">
          <div class="rcard-ico">📊</div><div class="rcard-t">深度分析</div><div class="rcard-s">覆盖度与关联分析</div>
        </div>
        <div class="rcard" id="rc-extract" onclick="selReport('extract')">
          <div class="rcard-ico">🔑</div><div class="rcard-t">关键信息</div><div class="rcard-s">关键词·数据·行动项</div>
        </div>
      </div>
      <div class="report-acts">
        <button class="btn-cancel" onclick="closeReportPanel()">取消</button>
        <button class="btn-primary" onclick="generateReport()"><i class="fas fa-file-alt"></i>生成报告</button>
      </div>
    </div>

    <!-- Upload progress -->
    <div class="upl-prog hidden" id="upl-prog">
      <div class="spinner sp-dark"></div>
      <span id="upl-prog-txt">处理文件中...</span>
    </div>

    <!-- Input -->
    <div class="input-area">
      <div class="chip-bar">
        <div class="chip" onclick="quickAsk('帮我总结一下知识库的主要内容')"><i class="fas fa-chart-pie" style="color:var(--accent)"></i>内容总结</div>
        <div class="chip" onclick="quickAsk('知识库里有什么关于技术的内容？')"><i class="fas fa-microchip" style="color:var(--orange)"></i>技术检索</div>
        <div class="chip" onclick="quickAsk('请找出知识库中最常被提及的关键词')"><i class="fas fa-tags" style="color:var(--purple)"></i>高频关键词</div>
        <div class="chip" onclick="quickAsk('知识库覆盖了哪些主题领域？')"><i class="fas fa-map" style="color:var(--green)"></i>主题领域</div>
        <div class="chip" onclick="quickAsk('请对比分析知识库中不同文档的异同点')"><i class="fas fa-balance-scale" style="color:var(--red)"></i>对比分析</div>
      </div>
      <div class="input-wrap">
        <div class="file-prev-bar" id="file-prev-bar"></div>
        <div class="input-row">
          <textarea id="chat-input" placeholder="向知识库提问，或上传文件扩充知识库..." rows="1"
            onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
          <div class="act-btns">
            <div class="ico-btn" title="上传文件（PDF/Word/Excel/图片/TXT等）">
              <i class="fas fa-paperclip"></i>
              <input type="file" id="file-upload" multiple
                accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md,.png,.jpg,.jpeg,.gif,.webp,.bmp"
                onchange="handleFilesSelected(event)"/>
            </div>
            <div class="ico-btn" title="生成报告" id="rpt-btn" onclick="toggleReportPanel()">
              <i class="fas fa-file-chart-line"></i>
            </div>
            <button class="send-btn" id="send-btn" onclick="sendMessage()">
              <i class="fas fa-arrow-up" style="font-size:13px"></i>
            </button>
          </div>
        </div>
      </div>
    </div>
  </div><!-- /view-chat -->


  <!-- ─── KB VIEW ─── -->
  <div class="view hidden" id="view-kb">
    <!-- Top bar -->
    <div class="kb-topbar">
      <div class="kb-topbar-inner">
        <div>
          <div style="display:flex;align-items:center;gap:10px">
            <button class="btn-outline" onclick="switchView('chat')" style="padding:5px 10px;font-size:12px">
              <i class="fas fa-arrow-left"></i>返回问答
            </button>
            <div>
              <div class="kb-title">知识库管理</div>
              <div class="kb-subtitle">管理文档资料，系统自动向量化，支持语义检索</div>
            </div>
          </div>
        </div>
        <div class="kb-actions">
          <button class="btn-outline" onclick="loadKbData()"><i class="fas fa-sync-alt"></i>刷新</button>
          <button class="btn-primary" onclick="openKbUpload()"><i class="fas fa-upload"></i>上传文档</button>
        </div>
      </div>
    </div>

    <!-- Stats row -->
    <div class="kb-stats-row" id="kb-stats-row">
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--al);color:var(--accent)"><i class="fas fa-file-alt"></i></div>
        <div><div class="kb-stat-v" id="kb-st-docs">0</div><div class="kb-stat-l">文档总数</div></div>
      </div>
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--gl);color:var(--green)"><i class="fas fa-puzzle-piece"></i></div>
        <div><div class="kb-stat-v" id="kb-st-chunks">0</div><div class="kb-stat-l">知识片段</div></div>
      </div>
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--pl);color:var(--purple)"><i class="fas fa-tags"></i></div>
        <div><div class="kb-stat-v" id="kb-st-cats">0</div><div class="kb-stat-l">分类数量</div></div>
      </div>
      <div class="kb-stat-card">
        <div class="kb-stat-ico" style="background:var(--ol);color:var(--orange)"><i class="fas fa-hdd"></i></div>
        <div><div class="kb-stat-v" id="kb-st-size">0</div><div class="kb-stat-l">总大小</div></div>
      </div>
    </div>

    <!-- Toolbar: search + filter -->
    <div class="kb-toolbar">
      <div class="kb-search">
        <i class="fas fa-search" style="color:var(--tm);font-size:13px"></i>
        <input id="kb-search-input" placeholder="搜索文档名称、分类或内容预览..." oninput="filterDocs()"/>
        <span id="kb-search-clear" style="cursor:pointer;color:var(--tm);font-size:12px;display:none" onclick="clearSearch()">
          <i class="fas fa-times-circle"></i>
        </span>
      </div>
      <div class="kb-filter" id="kb-filter-bar">
        <div class="filter-btn active" data-cat="全部" onclick="setCatFilter(this,'全部')">全部</div>
      </div>
    </div>

    <!-- Bulk action bar -->
    <div class="kb-bulk-bar" id="kb-bulk-bar">
      <i class="fas fa-check-square" style="color:var(--accent)"></i>
      <span id="kb-sel-count">已选 0 项</span>
      <button class="btn-danger" onclick="bulkDelete()" style="padding:4px 12px;font-size:12px">
        <i class="fas fa-trash"></i>批量删除
      </button>
      <button class="btn-cancel" onclick="clearSelection()" style="padding:4px 12px;font-size:12px">取消</button>
    </div>

    <!-- Upload zone (inline, shown when empty) -->
    <div class="kb-upload-zone hidden" id="kb-empty-zone"
      onclick="document.getElementById('kb-file-input').click()"
      ondragover="kbDragOver(event)" ondragleave="kbDragLeave(event)" ondrop="kbDrop(event)">
      <div class="kbuz-ico"><i class="fas fa-cloud-upload-alt"></i></div>
      <p style="font-size:14px;font-weight:600;margin-bottom:6px">拖拽文件到此或点击上传</p>
      <p style="font-size:12px;color:var(--tm)">支持 PDF · Word · Excel · 图片 · TXT · Markdown · CSV</p>
      <input type="file" id="kb-file-input" multiple
        accept=".pdf,.doc,.docx,.xls,.xlsx,.csv,.txt,.md,.png,.jpg,.jpeg,.gif,.webp,.bmp"
        style="display:none" onchange="handleKbFiles(event)"/>
    </div>

    <!-- Doc table -->
    <div class="kb-body" id="kb-body">
      <table class="doc-table" id="doc-table">
        <thead>
          <tr>
            <th style="width:32px"><input type="checkbox" id="check-all" class="doc-check" onchange="toggleAllCheck(this)"/></th>
            <th>文档名称</th>
            <th>分类</th>
            <th>片段数</th>
            <th>大小</th>
            <th>上传时间</th>
            <th style="width:90px">操作</th>
          </tr>
        </thead>
        <tbody id="doc-tbody"></tbody>
      </table>
    </div>
  </div><!-- /view-kb -->

</div><!-- /main -->


<!-- ─── DOC DETAIL PANEL ─── -->
<div class="doc-detail-overlay hidden" id="doc-detail-overlay" onclick="closeDetail(event)">
  <div class="doc-detail-panel">
    <div class="ddp-head">
      <div class="ddp-title" id="ddp-title">文档详情</div>
      <button class="ddp-close" onclick="closeDetailPanel()"><i class="fas fa-times"></i></button>
    </div>
    <div class="ddp-meta" id="ddp-meta"></div>
    <div class="ddp-body">
      <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--tm);margin-bottom:8px">内容预览（前 3000 字）</div>
      <div class="ddp-content" id="ddp-content"></div>
    </div>
    <div class="ddp-footer">
      <button class="btn-primary" id="ddp-ask-btn" onclick="askAboutDoc()">
        <i class="fas fa-comments"></i>就此文档提问
      </button>
      <button class="btn-danger" id="ddp-del-btn" onclick="deleteCurrentDoc()">
        <i class="fas fa-trash"></i>删除
      </button>
    </div>
  </div>
</div>

<!-- ─── TOAST ─── -->
<div id="toast"><i class="fas fa-check-circle"></i><span id="toast-msg"></span></div>


<script>
// ══════════════════════════════════════════════════════════════════
// STATE
// ══════════════════════════════════════════════════════════════════
let isStreaming = false
let pendingFiles = []
let selReport = 'summary'
let currentView = 'chat'
let histOpen = false
let allDocs = []
let catFilter = '全部'
let searchQ = ''
let selectedDocIds = new Set()
let detailDocId = null
// session-based history: each "new chat" is a session
let sessions = []   // [{id, title, msgs:[], timestamp}]
let currentSessionId = null

// ══════════════════════════════════════════════════════════════════
// VIEW SWITCHING
// ══════════════════════════════════════════════════════════════════
function switchView(v) {
  currentView = v
  document.getElementById('view-chat').classList.toggle('hidden', v !== 'chat')
  document.getElementById('view-kb').classList.toggle('hidden', v !== 'kb')
  document.getElementById('nav-kb').classList.toggle('active', v === 'kb')
  if (v === 'kb') loadKbData()
}

// ══════════════════════════════════════════════════════════════════
// NEW CHAT
// ══════════════════════════════════════════════════════════════════
function newChat(restoreSession) {
  switchView('chat')
  // Save current session if has messages
  const msgs = document.getElementById('msgs')
  if (msgs.children.length > 0 && currentSessionId) {
    const sess = sessions.find(s => s.id === currentSessionId)
    if (sess) {
      sess.msgs = Array.from(msgs.querySelectorAll('.msg')).map(el => ({
        role: el.classList.contains('user') ? 'user' : 'assistant',
        html: el.querySelector('.msg-cnt')?.innerHTML || '',
        time: el.querySelector('.msg-time')?.textContent || '',
        sources: Array.from(el.querySelectorAll('.src-tag')).map(t => t.textContent.trim()),
        isReport: !!el.querySelector('.report-badge'),
        reportBadgeHtml: el.querySelector('.report-badge')?.outerHTML || '',
      }))
    }
  }

  if (restoreSession) {
    // Load that session
    const sess = sessions.find(s => s.id === restoreSession)
    if (!sess) return
    currentSessionId = restoreSession
    msgs.innerHTML = ''
    document.getElementById('quick-zone').style.display = 'none'
    document.getElementById('chat-title').textContent = sess.title || '对话记录'
    sess.msgs.forEach(m => {
      const div = document.createElement('div')
      div.className = 'msg ' + m.role
      const avIco = m.role === 'user' ? 'fa-user' : 'fa-robot'
      let inner = ''
      if (m.isReport && m.reportBadgeHtml) {
        inner = \`\${m.reportBadgeHtml}<div class="msg-cnt">\${m.html}</div>\`
      } else {
        inner = \`<div class="msg-cnt">\${m.html}</div>\`
      }
      if (m.sources?.length) {
        inner += '<div class="msg-srcs">' + m.sources.map(s => \`<span class="src-tag">\${s}</span>\`).join('') + '</div>'
      }
      inner += \`<div class="msg-time">\${m.time}</div>\`
      div.innerHTML = \`<div class="msg-av"><i class="fas \${avIco}"></i></div><div class="msg-bbl">\${inner}</div>\`
      msgs.appendChild(div)
    })
    msgs.scrollTop = msgs.scrollHeight
    renderHistList()
    return
  }

  // Brand new session
  const id = 'sess-' + Date.now()
  currentSessionId = id
  sessions.unshift({ id, title: '新对话', msgs: [], timestamp: new Date().toISOString() })
  // Keep max 50 sessions
  if (sessions.length > 50) sessions.pop()

  msgs.innerHTML = ''
  document.getElementById('quick-zone').style.display = ''
  document.getElementById('chat-title').textContent = '有什么想了解的？'
  const input = document.getElementById('chat-input')
  input.value = ''; input.style.height = 'auto'
  pendingFiles = []; renderFilePreviews()
  closeReportPanel()
  renderHistList()
  showToast('已开启新对话', 'success')
}

// ══════════════════════════════════════════════════════════════════
// HISTORY PANEL (inline in sidebar)
// ══════════════════════════════════════════════════════════════════
function toggleHistory() {
  histOpen = !histOpen
  const panel = document.getElementById('hist-panel')
  const chev = document.getElementById('hist-chevron')
  panel.style.display = histOpen ? 'block' : 'none'
  chev.style.transform = histOpen ? 'rotate(180deg)' : ''
  document.getElementById('nav-hist-toggle').classList.toggle('active', histOpen)
  if (histOpen) renderHistList()
}

function renderHistList() {
  const container = document.getElementById('hist-list-inner')
  const serverSessions = sessions.filter(s => s.msgs.length > 0 || s.id === currentSessionId)
  if (!serverSessions.length) {
    container.innerHTML = '<div class="hist-empty"><i class="fas fa-comment-slash" style="font-size:20px;opacity:.2;display:block;margin-bottom:6px"></i>暂无对话记录</div>'
    return
  }
  container.innerHTML = ''

  // Show max 8, then "more" button
  const show = serverSessions.slice(0, 8)
  show.forEach(sess => {
    const isActive = sess.id === currentSessionId
    const d = document.createElement('div')
    d.className = 'hist-item' + (isActive ? ' active-sess' : '')
    const time = new Date(sess.timestamp).toLocaleDateString('zh-CN',{month:'2-digit',day:'2-digit'})
    const msgCount = sess.msgs.length
    d.innerHTML = \`
      <div class="hist-item-q">\${sess.title || '新对话'}</div>
      <div class="hist-item-meta">
        <span>\${time}</span>
        <span>\${msgCount} 条消息</span>
        \${isActive ? '<span style="color:var(--accent)">● 当前</span>' : ''}
      </div>
      <button class="hist-item-del" onclick="deleteSession('\${sess.id}',event)" title="删除">
        <i class="fas fa-times"></i>
      </button>
    \`
    d.addEventListener('click', (e) => {
      if (e.target.closest('.hist-item-del')) return
      newChat(sess.id)
      if (window.innerWidth < 768) toggleHistory()
    })
    container.appendChild(d)
  })

  if (serverSessions.length > 8) {
    const more = document.createElement('div')
    more.className = 'hist-expand'
    more.innerHTML = \`<i class="fas fa-ellipsis-h"></i>还有 \${serverSessions.length - 8} 条记录\`
    more.onclick = () => showAllHistory()
    container.appendChild(more)
  }

  // update badge
  document.getElementById('nav-hist-bdg').textContent = serverSessions.length
}

function deleteSession(id, e) {
  e.stopPropagation()
  sessions = sessions.filter(s => s.id !== id)
  if (currentSessionId === id) {
    newChat()
  }
  renderHistList()
  showToast('已删除对话', 'info')
}

function showAllHistory() {
  // Switch to a full history list overlay (simple full-screen)
  // For now, just expand the list
  const container = document.getElementById('hist-list-inner')
  const serverSessions = sessions.filter(s => s.msgs.length > 0 || s.id === currentSessionId)
  container.innerHTML = ''
  serverSessions.forEach(sess => {
    const isActive = sess.id === currentSessionId
    const d = document.createElement('div')
    d.className = 'hist-item' + (isActive ? ' active-sess' : '')
    const time = new Date(sess.timestamp).toLocaleDateString('zh-CN',{month:'2-digit',day:'2-digit'})
    d.innerHTML = \`
      <div class="hist-item-q">\${sess.title || '新对话'}</div>
      <div class="hist-item-meta"><span>\${time}</span><span>\${sess.msgs.length} 条</span>\${isActive ? '<span style="color:var(--accent)">● 当前</span>' : ''}</div>
      <button class="hist-item-del" onclick="deleteSession('\${sess.id}',event)"><i class="fas fa-times"></i></button>
    \`
    d.addEventListener('click', (e) => {
      if (e.target.closest('.hist-item-del')) return
      newChat(sess.id)
    })
    container.appendChild(d)
  })
}

// ══════════════════════════════════════════════════════════════════
// KB DATA
// ══════════════════════════════════════════════════════════════════
const FILE_ICONS = {
  pdf:{ico:'fa-file-pdf',col:'#ef4444',bg:'#fef2f2'},
  doc:{ico:'fa-file-word',col:'#2563eb',bg:'#dbeafe'},
  docx:{ico:'fa-file-word',col:'#2563eb',bg:'#dbeafe'},
  xls:{ico:'fa-file-excel',col:'#10b981',bg:'#d1fae5'},
  xlsx:{ico:'fa-file-excel',col:'#10b981',bg:'#d1fae5'},
  csv:{ico:'fa-file-csv',col:'#10b981',bg:'#d1fae5'},
  txt:{ico:'fa-file-alt',col:'#6b7280',bg:'#f3f4f6'},
  md:{ico:'fa-file-code',col:'#6b7280',bg:'#f3f4f6'},
  png:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  jpg:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  jpeg:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  gif:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  webp:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
  bmp:{ico:'fa-file-image',col:'#8b5cf6',bg:'#f5f3ff'},
}
function getFI(name) {
  const ext = (name.split('.').pop()||'').toLowerCase()
  return FILE_ICONS[ext] || {ico:'fa-file',col:'#9ca3af',bg:'#f3f4f6'}
}
function fmtSize(b) {
  if (b < 1024) return b+'B'
  if (b < 1048576) return (b/1024).toFixed(1)+'KB'
  return (b/1048576).toFixed(1)+'MB'
}
function fmtTotalSize(bytes) {
  if (bytes < 1024) return bytes+'B'
  if (bytes < 1048576) return (bytes/1024).toFixed(0)+'KB'
  return (bytes/1048576).toFixed(1)+'MB'
}
function getCategory(name) {
  const ext = (name.split('.').pop()||'').toLowerCase()
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) return '图片资料'
  if (['xls','xlsx','csv'].includes(ext)) return '数据表格'
  if (['doc','docx'].includes(ext)) return '产品文档'
  if (ext === 'pdf') return '通用'
  return '通用'
}

async function loadKbData() {
  try {
    const r = await fetch('/api/documents')
    allDocs = await r.json()
    renderKbStats()
    renderCatFilters()
    renderDocTable()
  } catch(e) { showToast('加载失败: '+e.message,'error') }
}

function renderKbStats() {
  const totalSize = allDocs.reduce((s,d) => s+d.size, 0)
  const cats = new Set(allDocs.map(d=>d.category)).size
  const chunks = allDocs.reduce((s,d) => s+d.chunkCount, 0)
  document.getElementById('kb-st-docs').textContent = allDocs.length
  document.getElementById('kb-st-chunks').textContent = chunks
  document.getElementById('kb-st-cats').textContent = cats
  document.getElementById('kb-st-size').textContent = fmtTotalSize(totalSize)
}

function renderCatFilters() {
  const cats = [...new Set(allDocs.map(d => d.category))]
  const bar = document.getElementById('kb-filter-bar')
  bar.innerHTML = '<div class="filter-btn active" data-cat="全部" onclick="setCatFilter(this,\'全部\')">全部</div>'
  cats.forEach(c => {
    const b = document.createElement('div')
    b.className = 'filter-btn'
    b.dataset.cat = c
    b.textContent = c
    b.onclick = function(){ setCatFilter(this, c) }
    bar.appendChild(b)
  })
}
function setCatFilter(el, cat) {
  catFilter = cat
  document.querySelectorAll('#kb-filter-bar .filter-btn').forEach(b => b.classList.toggle('active', b.dataset.cat === cat))
  renderDocTable()
}
function filterDocs() {
  searchQ = document.getElementById('kb-search-input').value.trim().toLowerCase()
  document.getElementById('kb-search-clear').style.display = searchQ ? 'inline' : 'none'
  renderDocTable()
}
function clearSearch() {
  document.getElementById('kb-search-input').value = ''
  searchQ = ''
  document.getElementById('kb-search-clear').style.display = 'none'
  renderDocTable()
}

function renderDocTable() {
  const tbody = document.getElementById('doc-tbody')
  const emptyZone = document.getElementById('kb-empty-zone')
  if (!allDocs.length) {
    tbody.innerHTML = ''
    emptyZone.classList.remove('hidden')
    document.getElementById('doc-table').style.display = 'none'
    return
  }
  emptyZone.classList.add('hidden')
  document.getElementById('doc-table').style.display = ''

  let filtered = allDocs
  if (catFilter !== '全部') filtered = filtered.filter(d => d.category === catFilter)
  if (searchQ) filtered = filtered.filter(d =>
    d.name.toLowerCase().includes(searchQ) ||
    d.category.toLowerCase().includes(searchQ) ||
    d.preview.toLowerCase().includes(searchQ)
  )

  if (!filtered.length) {
    tbody.innerHTML = \`<tr><td colspan="7" style="text-align:center;padding:40px;color:var(--tm)">
      <i class="fas fa-search" style="font-size:24px;opacity:.2;display:block;margin-bottom:8px"></i>
      未找到匹配的文档
    </td></tr>\`
    return
  }

  tbody.innerHTML = filtered.map(d => {
    const fi = getFI(d.name)
    const date = new Date(d.createdAt).toLocaleDateString('zh-CN',{month:'2-digit',day:'2-digit',year:'2-digit'})
    const checked = selectedDocIds.has(d.id)
    return \`<tr>
      <td><input type="checkbox" class="doc-check" \${checked?'checked':''} onchange="toggleCheck('\${d.id}',this)"/></td>
      <td>
        <div class="doc-ico-cell">
          <div class="doc-ico-wrap" style="background:\${fi.bg}"><i class="fas \${fi.ico}" style="color:\${fi.col}"></i></div>
          <div>
            <div class="doc-name-cell" title="\${d.name}">\${d.name}</div>
            <div class="doc-preview-cell">\${d.preview}</div>
          </div>
        </div>
      </td>
      <td><span class="cat-badge \${d.category}">\${d.category}</span></td>
      <td style="color:var(--ts)">\${d.chunkCount}</td>
      <td style="color:var(--ts)">\${fmtSize(d.size)}</td>
      <td style="color:var(--ts)">\${date}</td>
      <td>
        <div class="row-actions">
          <button class="row-btn preview" title="预览详情" onclick="openDetail('\${d.id}')"><i class="fas fa-eye"></i></button>
          <button class="row-btn ask" title="就此文档提问" onclick="askDoc('\${d.name}')"><i class="fas fa-comments"></i></button>
          <button class="row-btn del" title="删除" onclick="deleteDocById('\${d.id}','\${d.name}')"><i class="fas fa-trash"></i></button>
        </div>
      </td>
    </tr>\`
  }).join('')
}

// Checkbox selection
function toggleCheck(id, el) {
  if (el.checked) selectedDocIds.add(id)
  else selectedDocIds.delete(id)
  updateBulkBar()
}
function toggleAllCheck(el) {
  const checkboxes = document.querySelectorAll('#doc-tbody .doc-check')
  checkboxes.forEach(cb => {
    cb.checked = el.checked
    const row = cb.closest('tr')
    const btn = row.querySelector('.row-btn.del')
    // find doc id from delete button onclick
    const onclick = btn?.getAttribute('onclick') || ''
    const match = onclick.match(/'([^']+)'/)
    if (match) {
      if (el.checked) selectedDocIds.add(match[1])
      else selectedDocIds.delete(match[1])
    }
  })
  updateBulkBar()
}
function clearSelection() {
  selectedDocIds.clear()
  document.querySelectorAll('#doc-tbody .doc-check').forEach(cb => cb.checked = false)
  const all = document.getElementById('check-all')
  if (all) all.checked = false
  updateBulkBar()
}
function updateBulkBar() {
  const bar = document.getElementById('kb-bulk-bar')
  if (selectedDocIds.size > 0) {
    bar.classList.add('show')
    document.getElementById('kb-sel-count').textContent = \`已选 \${selectedDocIds.size} 项\`
  } else {
    bar.classList.remove('show')
  }
}
async function bulkDelete() {
  if (!confirm(\`确定删除选中的 \${selectedDocIds.size} 个文档？此操作不可撤销。\`)) return
  for (const id of selectedDocIds) {
    await fetch('/api/documents/'+id, { method:'DELETE' })
  }
  selectedDocIds.clear()
  updateBulkBar()
  showToast('批量删除完成', 'success')
  loadKbData()
  loadStats()
}
async function deleteDocById(id, name) {
  if (!confirm(\`确定删除「\${name}」？\`)) return
  await fetch('/api/documents/'+id, { method:'DELETE' })
  showToast('已删除「'+name+'」','success')
  loadKbData(); loadStats()
}
function askDoc(name) {
  switchView('chat')
  const q = \`请针对文档「\${name}」中的内容，详细介绍其主要知识点和核心内容。\`
  document.getElementById('chat-input').value = q
  autoResize(document.getElementById('chat-input'))
  sendMessage()
}

// ── Doc detail panel ──
async function openDetail(id) {
  detailDocId = id
  document.getElementById('doc-detail-overlay').classList.remove('hidden')
  document.getElementById('ddp-title').textContent = '加载中...'
  document.getElementById('ddp-meta').innerHTML = ''
  document.getElementById('ddp-content').textContent = ''
  try {
    const r = await fetch('/api/documents/'+id)
    const d = await r.json()
    const fi = getFI(d.name)
    document.getElementById('ddp-title').textContent = d.name
    document.getElementById('ddp-meta').innerHTML = \`
      <div class="ddp-meta-item"><i class="fas fa-tag"></i>\${d.category}</div>
      <div class="ddp-meta-item"><i class="fas fa-puzzle-piece"></i>\${d.chunkCount} 个知识片段</div>
      <div class="ddp-meta-item"><i class="fas fa-hdd"></i>\${fmtSize(d.size)}</div>
      <div class="ddp-meta-item"><i class="fas fa-clock"></i>\${new Date(d.createdAt).toLocaleString('zh-CN')}</div>
      <div class="ddp-meta-item"><i class="fas \${fi.ico}" style="color:\${fi.col}"></i>\${(d.fileType||'').toUpperCase()}</div>
    \`
    document.getElementById('ddp-content').textContent = d.content
  } catch(e) {
    document.getElementById('ddp-title').textContent = '加载失败'
    document.getElementById('ddp-content').textContent = e.message
  }
}
function closeDetailPanel() {
  document.getElementById('doc-detail-overlay').classList.add('hidden')
  detailDocId = null
}
function closeDetail(e) {
  if (e.target.id === 'doc-detail-overlay') closeDetailPanel()
}
function askAboutDoc() {
  const name = document.getElementById('ddp-title').textContent
  closeDetailPanel()
  askDoc(name)
}
async function deleteCurrentDoc() {
  if (!detailDocId) return
  const name = document.getElementById('ddp-title').textContent
  if (!confirm(\`确定删除「\${name}」？\`)) return
  await fetch('/api/documents/'+detailDocId, { method:'DELETE' })
  closeDetailPanel()
  showToast('已删除「'+name+'」','success')
  loadKbData(); loadStats()
}

// ── KB Upload ──
function openKbUpload() {
  document.getElementById('kb-file-input').click()
}
async function handleKbFiles(e) {
  const files = Array.from(e.target.files)
  e.target.value = ''
  if (!files.length) return
  const prog = document.getElementById('upl-prog')
  const progTxt = document.getElementById('upl-prog-txt')
  // Switch back to chat to show progress? No, stay in KB view - show a local indicator
  let done = 0
  for (const f of files) {
    progTxt.textContent = \`正在处理 \${f.name} (\${done+1}/\${files.length})...\`
    prog.classList.remove('hidden')
    try {
      const text = await extractTextFromFile(f)
      const resp = await fetch('/api/documents', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({ name:f.name, content:text, category:getCategory(f.name), fileType:(f.name.split('.').pop()||'').toLowerCase() })
      })
      const d = await resp.json()
      if (d.error) throw new Error(d.error)
      done++
    } catch(err) { showToast('处理失败: '+f.name,'error') }
  }
  prog.classList.add('hidden')
  if (done > 0) showToast(\`已添加 \${done} 个文档\`,'success')
  loadKbData(); loadStats()
}
function kbDragOver(e) { e.preventDefault(); e.currentTarget.classList.add('drag') }
function kbDragLeave(e) { e.currentTarget.classList.remove('drag') }
async function kbDrop(e) {
  e.preventDefault(); e.currentTarget.classList.remove('drag')
  const files = Array.from(e.dataTransfer.files)
  const fakeEvt = { target: { files }, }
  await handleKbFiles({ target: { files }, })
}

// ══════════════════════════════════════════════════════════════════
// FILE PARSING
// ══════════════════════════════════════════════════════════════════
async function extractTextFromFile(file) {
  const ext = (file.name.split('.').pop()||'').toLowerCase()
  if (['txt','md','csv'].includes(ext)) {
    return new Promise((res,rej) => {
      const r = new FileReader(); r.onload = e => res(e.target.result); r.onerror = rej; r.readAsText(file)
    })
  }
  if (['png','jpg','jpeg','gif','webp','bmp'].includes(ext)) {
    return new Promise((res,rej) => {
      const r = new FileReader()
      r.onload = async e => {
        try {
          const resp = await fetch('/api/vision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:e.target.result,fileName:file.name})})
          const d = await resp.json(); res(d.text || \`[图片: \${file.name}]\`)
        } catch(e2) { res(\`[图片: \${file.name}]\`) }
      }; r.onerror = rej; r.readAsDataURL(file)
    })
  }
  return new Promise((res,rej) => {
    const r = new FileReader()
    r.onload = async e => {
      try {
        const b64 = btoa(String.fromCharCode(...new Uint8Array(e.target.result)))
        const resp = await fetch('/api/parse-file',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({fileName:file.name,fileType:ext,data:b64})})
        const d = await resp.json(); res(d.text || \`[\${ext.toUpperCase()}: \${file.name}]\`)
      } catch(e2) { res(\`[\${ext.toUpperCase()}: \${file.name}]\`) }
    }; r.onerror = rej; r.readAsArrayBuffer(file)
  })
}

// ══════════════════════════════════════════════════════════════════
// FILE PREVIEW (in chat input)
// ══════════════════════════════════════════════════════════════════
function handleFilesSelected(e) {
  Array.from(e.target.files).forEach(f => {
    const id = 'f'+Date.now()+Math.random().toString(36).slice(2)
    pendingFiles.push({file:f,name:f.name,size:f.size,status:'pending',id})
  })
  e.target.value = ''
  renderFilePreviews()
}
function renderFilePreviews() {
  const bar = document.getElementById('file-prev-bar')
  if (!pendingFiles.length) { bar.innerHTML = ''; return }
  bar.innerHTML = pendingFiles.map(f => {
    const fi = getFI(f.name)
    const statusIco = f.status==='processing' ? '<span class="spinner sp-dark" style="width:11px;height:11px"></span>'
      : f.status==='done' ? '<i class="fas fa-check" style="color:var(--green);font-size:10px"></i>'
      : f.status==='error' ? '<i class="fas fa-exclamation-circle" style="color:var(--red);font-size:10px"></i>'
      : ''
    return \`<div class="f-chip \${f.status}" id="fchip-\${f.id}">
      <i class="fas \${fi.ico} f-chip-ico" style="color:\${fi.col}"></i>
      <span class="f-chip-nm" title="\${f.name}">\${f.name}</span>
      <span class="f-chip-sz">\${fmtSize(f.size)}</span>
      \${statusIco}
      \${f.status!=='processing' ? \`<button class="f-chip-del" onclick="removeFile('\${f.id}')"><i class="fas fa-times"></i></button>\` : ''}
    </div>\`
  }).join('')
}
function removeFile(id) { pendingFiles = pendingFiles.filter(f=>f.id!==id); renderFilePreviews() }

async function processPendingFiles() {
  const toProcess = pendingFiles.filter(f=>f.status==='pending')
  if (!toProcess.length) return
  const prog = document.getElementById('upl-prog')
  const progTxt = document.getElementById('upl-prog-txt')
  prog.classList.remove('hidden')
  let done = 0
  for (const pf of toProcess) {
    pf.status = 'processing'; renderFilePreviews()
    progTxt.textContent = \`处理 \${pf.name} (\${done+1}/\${toProcess.length})...\`
    try {
      const text = await extractTextFromFile(pf.file)
      const resp = await fetch('/api/documents',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:pf.name,content:text,category:getCategory(pf.name),fileType:(pf.name.split('.').pop()||'').toLowerCase()})})
      const d = await resp.json()
      if (d.error) throw new Error(d.error)
      pf.status = 'done'; done++
    } catch(e) { pf.status = 'error'; showToast('处理失败: '+pf.name,'error') }
    renderFilePreviews()
  }
  prog.classList.add('hidden')
  loadStats()
  if (done > 0) showToast(\`已添加 \${done} 个文档到知识库\`,'success')
  setTimeout(() => { pendingFiles = pendingFiles.filter(f=>f.status!=='done'); renderFilePreviews() }, 3000)
}

// ══════════════════════════════════════════════════════════════════
// REPORT PANEL
// ══════════════════════════════════════════════════════════════════
function toggleReportPanel() {
  const p = document.getElementById('report-panel')
  const b = document.getElementById('rpt-btn')
  const show = !p.classList.contains('show')
  p.classList.toggle('show', show)
  b.classList.toggle('active-rpt', show)
  if (show) selReport = 'summary'
}
function closeReportPanel() {
  document.getElementById('report-panel').classList.remove('show')
  document.getElementById('rpt-btn').classList.remove('active-rpt')
}
function selReportFn(type) {
  selReport = type
  document.querySelectorAll('.rcard').forEach(el=>el.classList.remove('sel'))
  document.getElementById('rc-'+type).classList.add('sel')
}
// alias to match onclick
function selReport(type) { selReportFn(type) }

async function generateReport() {
  closeReportPanel()
  document.getElementById('quick-zone').style.display = 'none'
  isStreaming = true
  document.getElementById('send-btn').disabled = true
  const rNames = {summary:'综合摘要报告',analysis:'深度分析报告',extract:'关键信息提取报告'}
  appendMsg('user', '📊 生成'+rNames[selReport])
  addTyping('正在生成报告，请稍候...')
  try {
    const res = await fetch('/api/report',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reportType:selReport})})
    if (!res.ok) { const e=await res.json(); throw new Error(e.error) }
    const reader = res.body.getReader(); const dec = new TextDecoder()
    let answer = '', contentEl = null; const msgId = 'msg-'+Date.now()
    while(true) {
      const {done,value} = await reader.read(); if (done) break
      for (const line of dec.decode(value).split('\\n').filter(l=>l.startsWith('data:'))) {
        const payload = line.slice(5).trim(); if (!payload) continue
        try {
          const data = JSON.parse(payload)
          if (data.type==='start') {
            document.getElementById('typing-ind')?.remove()
            const div = document.createElement('div'); div.className = 'msg assistant'
            div.innerHTML = \`<div class="msg-av"><i class="fas fa-robot"></i></div>
              <div class="msg-bbl">
                <div class="report-badge"><i class="fas fa-file-alt"></i>\${rNames[data.reportType]}</div>
                <div class="msg-cnt" id="cnt-\${msgId}"></div>
                <div class="msg-time" id="t-\${msgId}"></div>
              </div>\`
            document.getElementById('msgs').appendChild(div)
            contentEl = document.getElementById('cnt-'+msgId)
          } else if (data.type==='token' && contentEl) {
            answer += data.token
            contentEl.innerHTML = marked.parse ? marked.parse(answer) : answer
            document.getElementById('msgs').scrollTop = 99999
          } else if (data.type==='done') {
            const t = document.getElementById('t-'+msgId)
            if (t) t.textContent = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
            loadStats(); saveCurrentSession()
          }
        } catch(e){}
      }
    }
  } catch(e) {
    document.getElementById('typing-ind')?.remove()
    appendMsg('assistant','❌ 报告生成失败: '+e.message)
  }
  isStreaming = false; document.getElementById('send-btn').disabled = false
}

// ══════════════════════════════════════════════════════════════════
// CHAT
// ══════════════════════════════════════════════════════════════════
function handleKey(e) { if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMessage()} }
function autoResize(el) { el.style.height='auto'; el.style.height=Math.min(el.scrollHeight,96)+'px' }
function quickAsk(q) { document.getElementById('chat-input').value=q; autoResize(document.getElementById('chat-input')); sendMessage() }

async function sendMessage() {
  if (isStreaming) return
  const hasPending = pendingFiles.some(f=>f.status==='pending')
  if (hasPending) { await processPendingFiles(); if (!document.getElementById('chat-input').value.trim()) return }
  const input = document.getElementById('chat-input'); const q = input.value.trim(); if (!q) return
  isStreaming = true; document.getElementById('send-btn').disabled = true
  input.value = ''; input.style.height = 'auto'
  document.getElementById('quick-zone').style.display = 'none'
  // Ensure session exists
  if (!currentSessionId) newChat()

  appendMsg('user', q)
  addTyping()

  try {
    const res = await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})})
    if (!res.ok) { const e=await res.json(); throw new Error(e.error) }
    const reader = res.body.getReader(); const dec = new TextDecoder()
    let answer='', contentEl=null; const msgId='msg-'+Date.now()
    while(true) {
      const {done,value} = await reader.read(); if(done) break
      for (const line of dec.decode(value).split('\\n').filter(l=>l.startsWith('data:'))) {
        const payload=line.slice(5).trim(); if(!payload) continue
        try {
          const data = JSON.parse(payload)
          if (data.type==='sources') {
            document.getElementById('typing-ind')?.remove()
            const div = document.createElement('div'); div.className = 'msg assistant'
            const srcs = data.sources?.length ? '<div class="msg-srcs">'+data.sources.map(s=>\`<span class="src-tag"><i class="fas fa-link" style="margin-right:3px;font-size:10px"></i>\${s}</span>\`).join('')+'</div>' : ''
            div.innerHTML = \`<div class="msg-av"><i class="fas fa-robot"></i></div>
              <div class="msg-bbl">
                <div class="msg-cnt" id="cnt-\${msgId}"></div>
                \${srcs}
                <div class="msg-time" id="t-\${msgId}"></div>
              </div>\`
            document.getElementById('msgs').appendChild(div)
            contentEl = document.getElementById('cnt-'+msgId)
          } else if (data.type==='token' && contentEl) {
            answer += data.token
            contentEl.innerHTML = marked.parse ? marked.parse(answer) : answer
            document.getElementById('msgs').scrollTop = 99999
          } else if (data.type==='done') {
            const t = document.getElementById('t-'+msgId)
            if(t) t.textContent = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
            loadStats(); saveCurrentSession()
          }
        } catch(e){}
      }
    }
  } catch(e) {
    document.getElementById('typing-ind')?.remove()
    appendMsg('assistant','❌ 请求失败: '+e.message)
  }
  isStreaming = false; document.getElementById('send-btn').disabled = false; input.focus()
}

function appendMsg(role, text) {
  const el = document.getElementById('msgs')
  const div = document.createElement('div'); div.className = 'msg '+role
  const avIco = role==='user' ? 'fa-user' : 'fa-robot'
  const cnt = role==='user' ? text.replace(/</g,'&lt;') : (marked.parse ? marked.parse(text) : text)
  const time = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
  div.innerHTML = \`<div class="msg-av"><i class="fas \${avIco}"></i></div>
    <div class="msg-bbl"><div class="msg-cnt">\${cnt}</div><div class="msg-time">\${time}</div></div>\`
  el.appendChild(div); el.scrollTop = el.scrollHeight
}

function addTyping(txt='正在检索知识库...') {
  const el = document.getElementById('msgs')
  const div = document.createElement('div'); div.className='msg assistant'; div.id='typing-ind'
  div.innerHTML=\`<div class="msg-av"><i class="fas fa-robot"></i></div>
    <div class="msg-bbl"><div class="msg-cnt">
      <div class="thinking"><div class="typing-dots"><span></span><span></span><span></span></div>\${txt}</div>
    </div></div>\`
  el.appendChild(div); el.scrollTop = el.scrollHeight
}

function saveCurrentSession() {
  if (!currentSessionId) return
  const sess = sessions.find(s => s.id === currentSessionId)
  if (!sess) return
  const msgs = document.getElementById('msgs')
  // Update title from first user message
  const firstUser = msgs.querySelector('.msg.user .msg-cnt')
  if (firstUser) {
    sess.title = firstUser.textContent.trim().slice(0, 28) + (firstUser.textContent.length > 28 ? '...' : '')
  }
  sess.timestamp = new Date().toISOString()
  if (histOpen) renderHistList()
  document.getElementById('nav-hist-bdg').textContent = sessions.filter(s=>s.msgs.length>0||s.id===currentSessionId).length
}

// ══════════════════════════════════════════════════════════════════
// STATS
// ══════════════════════════════════════════════════════════════════
async function loadStats() {
  try {
    const r = await fetch('/api/stats'); const d = await r.json()
    document.getElementById('stat-docs').textContent = d.totalDocs
    document.getElementById('stat-chunks').textContent = d.totalChunks
    document.getElementById('stat-chats').textContent = d.chatCount
    document.getElementById('stat-cats').textContent = d.categories
    document.getElementById('nav-kb-bdg').textContent = d.totalDocs
  } catch(e){}
}

// ══════════════════════════════════════════════════════════════════
// TOAST
// ══════════════════════════════════════════════════════════════════
function showToast(msg, type='success') {
  const t = document.getElementById('toast')
  const iconMap = {success:'fa-check-circle',error:'fa-exclamation-circle',info:'fa-info-circle'}
  t.querySelector('i').className = 'fas '+(iconMap[type]||'fa-info-circle')
  t.className = 'show '+type
  document.getElementById('toast-msg').textContent = msg
  clearTimeout(t._timer)
  t._timer = setTimeout(()=>t.classList.remove('show'), 3200)
}

// ══════════════════════════════════════════════════════════════════
// INIT
// ══════════════════════════════════════════════════════════════════
loadStats()
newChat()
</script>
</body>
</html>`)

})

export default app
